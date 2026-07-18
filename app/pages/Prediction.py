from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import TARGET_COLUMN
from src.data_loader import DatasetLoader
from src.predict import Predictor


@st.cache_data
def load_dataset():
    loader = DatasetLoader()
    return loader.load_processed_data()


def render_manual_input(df: pd.DataFrame) -> pd.DataFrame:
    numeric_features = df.select_dtypes(include="number").columns.tolist()
    sample_features = numeric_features[:10]
    input_data = {}

    with st.form("manual_input"):
        for feature in sample_features:
            default_value = float(df[feature].median()) if feature in df.columns else 0.0
            input_data[feature] = st.number_input(feature, value=default_value, format="%.6f")
        submitted = st.form_submit_button("Predict")

    if submitted:
        return pd.DataFrame([input_data])
    return pd.DataFrame()


def main() -> None:
    st.title("Prediction")
    st.markdown("Upload a CSV file or manually enter feature values for cyber threat prediction.")

    df = load_dataset()
    predictor = Predictor()
    try:
        predictor.load_artifacts()
    except FileNotFoundError:
        st.warning("Model artifacts are not available. Train the model first.")
        return

    uploaded_file = st.file_uploader("Upload a CSV file for batch prediction", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        results_df = predictor.predict_batch(batch_df)
        st.success("Batch predictions generated.")
        st.dataframe(results_df.head(10))
    else:
        input_df = render_manual_input(df)
        if not input_df.empty:
            label, confidence = predictor.predict_single(input_df)
            st.metric("Prediction", label)
            st.metric("Confidence", f"{confidence:.2%}")
            st.subheader("Input Features")
            st.dataframe(input_df)


if __name__ == "__main__":
    main()
