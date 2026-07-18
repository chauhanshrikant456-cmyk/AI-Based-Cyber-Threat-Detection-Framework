from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from src.logger import logger

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None


class ModelSelector:
    def __init__(self, cv: int = 5) -> None:
        self.cv = cv
        self.models = self._build_models()

    def _build_models(self) -> dict[str, Any]:
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        }
        if XGBClassifier is not None:
            models["XGBoost"] = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
        if LGBMClassifier is not None:
            models["LightGBM"] = LGBMClassifier(random_state=42)
        return models

    def cross_validate(self, X: Any, y: Any) -> list[dict[str, Any]]:
        scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
        results: list[dict[str, Any]] = []
        for name, model in self.models.items():
            logger.info("Evaluating model: %s", name)
            folds = min(self.cv, 3) if X.shape[0] > 10000 else self.cv
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
            scores = cross_validate(
                model,
                X,
                y,
                cv=cv,
                scoring=scoring,
                return_train_score=False,
                n_jobs=1,
            )
            results.append(
                {
                    "model": name,
                    "accuracy": float(scores["test_accuracy"].mean()),
                    "precision": float(scores["test_precision_macro"].mean()),
                    "recall": float(scores["test_recall_macro"].mean()),
                    "f1_score": float(scores["test_f1_macro"].mean()),
                }
            )
        return results
