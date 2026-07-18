import pandas as pd

from src.preprocessing import DataPreprocessor


def test_clean_dataframe() -> None:
    df = pd.DataFrame({"Label": ["Benign", "Benign", None, "DDoS"], "feature1": [1.0, 1.0, 2.0, float('inf')]})
    cleaned = DataPreprocessor.clean_dataframe(df)
    assert cleaned.shape[0] == 2
    assert cleaned["feature1"].isin([1.0]).all()


def test_balance_classes() -> None:
    data = pd.DataFrame({"Label": ["Benign"] * 5 + ["DDoS"] * 3, "feature1": list(range(8))})
    preprocessor = DataPreprocessor()
    balanced = preprocessor.balance_classes(data)
    assert set(balanced["Label"]) <= set(preprocessor.target_labels)
    assert balanced.shape[0] <= preprocessor.target_rows
