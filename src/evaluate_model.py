from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelBinarizer

from src.config import METRICS_FILE, MODEL_COMPARISON_FILE, TARGET_COLUMN
from src.logger import logger
from src.utils import save_json


class ModelEvaluator:
    @staticmethod
    def _safe_probability(model: Any, X: Any) -> np.ndarray:
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        if hasattr(model, "decision_function"):
            decision = model.decision_function(X)
            if decision.ndim == 1:
                decision = np.vstack([1 - decision, decision]).T
            from scipy.special import softmax

            return softmax(decision, axis=1)
        raise AttributeError("Model does not support probability estimates.")

    def evaluate(
        self,
        model: Any,
        X: Any,
        y_true: Any,
        label_encoder: Any,
        feature_names: list[str],
    ) -> dict[str, Any]:
        y_pred = model.predict(X)
        y_proba = self._safe_probability(model, X)
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }
        try:
            y_binarized = LabelBinarizer().fit_transform(y_true)
            metrics["roc_auc"] = float(roc_auc_score(y_binarized, y_proba, average="macro", multi_class="ovr"))
        except Exception:
            metrics["roc_auc"] = None

        metrics["classification_report"] = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
        self._save_metrics(metrics)
        self._save_plots(y_true, y_pred, y_proba, label_encoder.classes_)
        return metrics

    def _save_metrics(self, metrics: dict[str, Any]) -> None:
        save_json(metrics, METRICS_FILE)
        logger.info("Saved evaluation metrics to %s", METRICS_FILE)

    def _save_plots(self, y_true: Any, y_pred: Any, y_proba: np.ndarray, labels: list[str]) -> None:
        confusion = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(Path("outputs") / "confusion_matrix.png")
        plt.close()

        if y_proba.shape[1] > 1:
            try:
                from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay

                plt.figure(figsize=(8, 6))
                for idx, label in enumerate(labels):
                    RocCurveDisplay.from_predictions((y_true == idx).astype(int), y_proba[:, idx], name=str(label))
                plt.title("ROC Curves")
                plt.savefig(Path("outputs") / "roc_curve.png")
                plt.close()

                PrecisionRecallDisplay.from_predictions((y_true == 1).astype(int), y_proba[:, 1])
                plt.title("Precision-Recall Curve")
                plt.savefig(Path("outputs") / "precision_recall_curve.png")
                plt.close()
            except Exception:
                logger.warning("Could not generate ROC or precision-recall plots.")


def read_evaluation_metrics() -> dict[str, Any]:
    if not METRICS_FILE.exists():
        return {}
    with METRICS_FILE.open("r", encoding="utf-8") as opener:
        return json.load(opener)


def read_model_comparison_metrics() -> list[dict[str, Any]]:
    if not MODEL_COMPARISON_FILE.exists():
        return []
    with MODEL_COMPARISON_FILE.open("r", encoding="utf-8") as opener:
        data = json.load(opener)
        return data.get("model_comparison", [])
