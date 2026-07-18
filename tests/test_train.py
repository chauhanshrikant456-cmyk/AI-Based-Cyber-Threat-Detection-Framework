import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.model_selection import ModelSelector


def test_model_selector_builds_models() -> None:
    selector = ModelSelector(cv=2)
    assert "Random Forest" in selector.models
    assert isinstance(selector.models["Random Forest"], RandomForestClassifier)


def test_cross_validate_runs() -> None:
    X = pd.DataFrame({"a": [0, 1, 0, 1], "b": [1, 0, 1, 0]})
    y = np.array([0, 1, 0, 1])
    selector = ModelSelector(cv=2)
    results = selector.cross_validate(X, y)
    assert isinstance(results, list)
    assert all("f1_score" in result for result in results)
