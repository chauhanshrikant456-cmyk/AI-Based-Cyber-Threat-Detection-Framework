from pathlib import Path

import pandas as pd

from src.data_loader import DatasetLoader


def test_load_processed_data(tmp_path: Path) -> None:
    sample = pd.DataFrame({"Label": ["Benign", "DDoS"], "feature1": [1.0, 2.0]})
    processed_path = tmp_path / "cyber_dataset.csv"
    sample.to_csv(processed_path, index=False)
    loader = DatasetLoader(processed_path=processed_path)
    df = loader.load_processed_data()
    assert not df.empty
    assert df.shape == (2, 2)


def test_split_features_target(tmp_path: Path) -> None:
    sample = pd.DataFrame({"Label": ["Benign", "DDoS"], "feature1": [1.0, 2.0]})
    loader = DatasetLoader(processed_path=tmp_path / "cyber_dataset.csv")
    sample.to_csv(loader.processed_path, index=False)
    df = loader.load_processed_data()
    X, y = loader.split_features_target(df)
    assert "Label" not in X.columns
    assert len(y) == 2
