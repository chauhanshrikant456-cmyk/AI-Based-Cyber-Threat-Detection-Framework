import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler

from src.predict import Predictor
from src.utils import save_pickle


def test_predict_single(tmp_path) -> None:
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[0], [1], [1]], [0, 1, 1])
    scaler = StandardScaler()
    scaler.fit([[0], [1]])
    encoder = np.array(["Benign", "DDoS"])
    feature_columns = ["feature1"]

    save_pickle(model, tmp_path / "best_model.pkl")
    save_pickle(scaler, tmp_path / "scaler.pkl")
    save_pickle(encoder, tmp_path / "label_encoder.pkl")
    save_pickle(feature_columns, tmp_path / "feature_columns.pkl")

    predictor = Predictor()
    predictor.model = model
    predictor.scaler = scaler
    predictor.encoder = encoder
    predictor.feature_columns = feature_columns

    df = pd.DataFrame({"feature1": [0.5]})
    label, probability = predictor.predict_single(df)

    assert label in encoder
    assert 0.0 <= probability <= 1.0
