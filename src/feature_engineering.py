from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, VarianceThreshold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import (
    ENCODER_FILE,
    FEATURE_COLUMNS_FILE,
    MODEL_DIR,
    RANDOM_STATE,
    SCALER_FILE,
)
from src.logger import logger
from src.utils import ensure_directory, save_pickle


class FeatureEngineer:
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.encoder = LabelEncoder()
        self.feature_columns: list[str] = []
        self.selector: RFE | None = None

    @staticmethod
    def remove_constant_features(df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[:, df.nunique() > 1]

    @staticmethod
    def remove_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[:, ~df.columns.duplicated()]

    @staticmethod
    def handle_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
        object_columns = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if not object_columns:
            return df
        return pd.get_dummies(df, columns=object_columns, drop_first=True)

    def encode_target(self, target: pd.Series) -> pd.Series:
        return self.encoder.fit_transform(target.astype(str))

    def save_artifacts(self) -> None:
        ensure_directory(MODEL_DIR)
        save_pickle(self.scaler, SCALER_FILE)
        save_pickle(self.encoder, ENCODER_FILE)
        save_pickle(self.feature_columns, FEATURE_COLUMNS_FILE)
        logger.info("Saved feature engineering artifacts.")

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        X = X.copy()
        X = self.handle_categorical_features(X)
        X = self.remove_constant_features(X)
        X = self.remove_duplicate_columns(X)
        X = X.fillna(0)

        selector = VarianceThreshold(threshold=0.0)
        X = pd.DataFrame(selector.fit_transform(X), columns=X.columns[selector.get_support()])

        estimator = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
        n_features = min(50, max(1, X.shape[1] // 2))
        self.selector = RFE(estimator=estimator, n_features_to_select=n_features, step=0.2)
        X = pd.DataFrame(self.selector.fit_transform(X, y), columns=X.columns[self.selector.support_])

        self.feature_columns = X.columns.tolist()
        X_scaled = pd.DataFrame(self.scaler.fit_transform(X), columns=self.feature_columns)
        y_encoded = self.encode_target(y)
        self.save_artifacts()
        return X_scaled, y_encoded

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X = self.handle_categorical_features(X)
        X = self.remove_constant_features(X)
        X = self.remove_duplicate_columns(X)
        X = X.fillna(0)
        if self.feature_columns:
            for feature in self.feature_columns:
                if feature not in X.columns:
                    X[feature] = 0
            X = X.reindex(columns=self.feature_columns, fill_value=0)
        return pd.DataFrame(self.scaler.transform(X), columns=self.feature_columns)
