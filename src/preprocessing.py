from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.config import (
    CLASS_LABELS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TARGET_ROWS,
)
from src.logger import logger
from src.utils import ensure_directory


class DataPreprocessor:
    def __init__(self) -> None:
        self.raw_dir = RAW_DATA_DIR
        self.output_dir = PROCESSED_DATA_DIR
        self.output_file = self.output_dir / "cyber_dataset.csv"
        self.target_column = TARGET_COLUMN
        self.target_labels = CLASS_LABELS
        self.random_state = RANDOM_STATE
        self.target_rows = TARGET_ROWS

    def get_csv_files(self) -> list[Path]:
        files = sorted(self.raw_dir.glob("*.csv"))
        logger.info("Found %s CSV files in raw directory.", len(files))
        return files

    @staticmethod
    def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = df.columns.str.strip()
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        return df

    def read_csv_chunks(self, file_path: Path) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for chunk in pd.read_csv(file_path, low_memory=False, chunksize=100_000):
            chunk = chunk.astype(str)
            cleaned_chunk = self.clean_dataframe(chunk)
            if not cleaned_chunk.empty:
                frames.append(cleaned_chunk)
        if not frames:
            return pd.DataFrame()
        concatenated = pd.concat(frames, ignore_index=True)
        return concatenated.drop_duplicates(ignore_index=True)

    @staticmethod
    def optimize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for column in df.select_dtypes(include=["string", "object"]):
            converted = pd.to_numeric(df[column], errors="coerce")
            if converted.notna().sum() / len(df) >= 0.90:
                df[column] = converted

        for column in df.select_dtypes(include=["int64", "float64"]):
            if pd.api.types.is_integer_dtype(df[column]):
                df[column] = pd.to_numeric(df[column], downcast="signed")
            else:
                df[column] = pd.to_numeric(df[column], downcast="float")

        for column in df.select_dtypes(include=["object"]):
            if df[column].nunique() / len(df) < 0.5:
                df[column] = df[column].astype("category")
        return df

    def filter_target_classes(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[self.target_column] = df[self.target_column].astype(str).str.strip()
        return df[df[self.target_column].isin(self.target_labels)].reset_index(drop=True)

    def balance_classes(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        if len(df) <= self.target_rows:
            return df

        from sklearn.model_selection import train_test_split

        try:
            _, sampled_df = train_test_split(
                df,
                test_size=self.target_rows / len(df),
                random_state=self.random_state,
                stratify=df[self.target_column],
            )
            return sampled_df.reset_index(drop=True)
        except Exception:
            logger.warning("Stratified sampling failed; falling back to random sampling.")
            return df.sample(n=self.target_rows, random_state=self.random_state).reset_index(drop=True)

    def process(self) -> pd.DataFrame:
        files = self.get_csv_files()
        if not files:
            logger.error("No CSV files found in %s", self.raw_dir)
            return pd.DataFrame()

        frames: list[pd.DataFrame] = []
        for file_path in files:
            try:
                logger.info("Loading %s", file_path.name)
                df = self.read_csv_chunks(file_path)
                if df.empty:
                    continue
                df = self.optimize_dataframe(df)
                df = self.filter_target_classes(df)
                if not df.empty:
                    frames.append(df)
            except Exception as error:
                logger.exception("Failed to process %s: %s", file_path.name, error)

        if not frames:
            logger.error("No valid data frames were produced.")
            return pd.DataFrame()

        full_df = pd.concat(frames, ignore_index=True)
        full_df = full_df.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)
        balanced_df = self.balance_classes(full_df)

        ensure_directory(self.output_dir)
        balanced_df.to_csv(self.output_file, index=False)
        logger.info("Saved processed dataset to %s", self.output_file)
        logger.info("Processed dataset shape %s", balanced_df.shape)
        return balanced_df


def main() -> None:
    logger.info("Starting preprocessing.")
    processor = DataPreprocessor()
    processor.process()


if __name__ == "__main__":
    main()
