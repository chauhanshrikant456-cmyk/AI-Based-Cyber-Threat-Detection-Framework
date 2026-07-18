from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ENCODER_FILE, FEATURE_COLUMNS_FILE, MODEL_FILE, SCALER_FILE, TARGET_COLUMN
from src.logger import logger
from src.utils import load_pickle


class Predictor:
    def __init__(self) -> None:
        self.model = None
        self.scaler = None
        self.encoder = None
        self.feature_columns: list[str] = []
        self.target_column = TARGET_COLUMN

    def load_artifacts(self) -> None:
        self.model = load_pickle(MODEL_FILE)
        self.scaler = load_pickle(SCALER_FILE)
        self.encoder = load_pickle(ENCODER_FILE)
        self.feature_columns = load_pickle(FEATURE_COLUMNS_FILE)
        logger.info("Loaded prediction artifacts.")

    def _prepare_input(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = df.columns.str.strip()
        if self.target_column in df.columns:
            df = df.drop(columns=[self.target_column], errors="ignore")
        for feature in self.feature_columns:
            if feature not in df.columns:
                df[feature] = 0
        return df[self.feature_columns]

    def _decode_labels(self, predictions: np.ndarray) -> np.ndarray:
        if hasattr(self.encoder, "inverse_transform"):
            return self.encoder.inverse_transform(predictions)
        return self.encoder[predictions]

    def predict_single(self, df: pd.DataFrame) -> tuple[str, float]:
        prepared = self._prepare_input(df)
        scaled = self.scaler.transform(prepared)
        prediction = self.model.predict(scaled)
        probability = max(self.model.predict_proba(scaled)[0])
        label = self._decode_labels(prediction)[0]
        return label, float(probability)

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = self._prepare_input(df)
        scaled = self.scaler.transform(prepared)
        predictions = self.model.predict(scaled)
        probabilities = self.model.predict_proba(scaled).max(axis=1)
        output_df = df.copy()
        output_df["Predicted Label"] = self._decode_labels(predictions)
        output_df["Confidence"] = probabilities
        return output_df
