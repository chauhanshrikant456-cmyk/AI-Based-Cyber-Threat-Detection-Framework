from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.data_loader import DatasetLoader
from src.explainability import ModelExplainer
from src.predict import Predictor


@st.cache_data
def load_dataset():
    loader = DatasetLoader()
    return loader.load_processed_data()


def main() -> None:
    st.title("Feature Importance")
    st.markdown("Understand which features the model relies on most with SHAP explanation.")

    df = load_dataset()
    predictor = Predictor()
    try:
        predictor.load_artifacts()
    except FileNotFoundError:
        st.warning("Model artifacts are not available. Train the model first.")
        return

    if df.empty:
        st.warning("Processed dataset is not available. Run preprocessing first.")
        return

    st.subheader("SHAP Feature Importance")
    explainer = ModelExplainer(predictor.model, df.drop(columns=[predictor.target_column], errors="ignore"))
    shap_fig = explainer.plot_summary(df.drop(columns=[predictor.target_column], errors="ignore"))
    st.pyplot(shap_fig)


if __name__ == "__main__":
    main()
