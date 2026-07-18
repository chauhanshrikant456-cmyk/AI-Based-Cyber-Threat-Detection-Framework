from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.logger import logger


class DatasetLoader:
    def __init__(self, processed_path: Optional[Path] = None) -> None:
        self.processed_path = processed_path or PROCESSED_DATA_DIR / "cyber_dataset.csv"

    def load_processed_data(self) -> pd.DataFrame:
        if not self.processed_path.exists():
            logger.error("Processed dataset not found at %s", self.processed_path)
            return pd.DataFrame()

        df = pd.read_csv(self.processed_path)
        df.columns = df.columns.str.strip()
        logger.info("Loaded processed dataset with shape %s", df.shape)
        return df

    def split_features_target(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        df = df.copy()
        df.columns = df.columns.str.strip()
        y = df[TARGET_COLUMN].astype(str)
        X = df.drop(columns=[TARGET_COLUMN], errors="ignore")
        return X, y

    def train_validation_test_split(
        self, X: pd.DataFrame, y: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        x_train, x_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        validation_size = VALIDATION_SIZE / (1.0 - TEST_SIZE)
        x_valid, x_test, y_valid, y_test = train_test_split(
            x_temp,
            y_temp,
            test_size=validation_size,
            random_state=RANDOM_STATE,
            stratify=y_temp,
        )
        return x_train, x_valid, x_test, y_train, y_valid, y_test
