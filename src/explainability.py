from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.base import BaseEstimator


class ModelExplainer:
    def __init__(self, model: BaseEstimator, background_data: pd.DataFrame) -> None:
        numeric_data = background_data.select_dtypes(include=["number"]).sample(n=min(100, len(background_data)), random_state=42)
        self.model = model
        self.background_data = numeric_data
        self.explainer = self._build_explainer()

    def _build_explainer(self) -> shap.Explainer:
        try:
            return shap.Explainer(self.model, self.background_data)
        except Exception:
            return shap.KernelExplainer(self.model.predict_proba, self.background_data)

    def explain(self, data: pd.DataFrame):
        return self.explainer(data.select_dtypes(include=["number"]))

    def plot_summary(self, data: pd.DataFrame):
        plt.clf()
        shap_values = self.explain(data)
        shap.plots.beeswarm(shap_values, show=False)
        fig = plt.gcf()
        return fig
