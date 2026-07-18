from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import TARGET_COLUMN
from src.data_loader import DatasetLoader
from src.utils import get_class_balance


@st.cache_data
def load_dataset():
    loader = DatasetLoader()
    return loader.load_processed_data()


def main() -> None:
    st.title("Home")
    st.markdown(
        "Welcome to the AI-Based Cyber Threat Detection Framework. "
        "This production-ready application is built to support CICIDS2017-based threat detection, model evaluation, and explainable predictions."
    )

    df = load_dataset()

    if df.empty:
        st.warning("The processed dataset is not available. Run preprocessing in src.preprocessing first.")
        return

    st.subheader("Dataset Snapshot")
    st.dataframe(df.head(10))

    st.metric("Total Records", df.shape[0])
    st.metric("Total Features", max(df.shape[1] - 1, 0))
    st.metric("Unique Attack Types", int(df[TARGET_COLUMN].nunique()))

    st.subheader("Class Distribution")
    distribution = get_class_balance(df, TARGET_COLUMN)
    st.bar_chart(distribution)

    st.subheader("Project Summary")
    st.markdown(
        "- Balanced dataset preparation from CICIDS2017 CSV files.\n"
        "- Automated feature engineering and selection.\n"
        "- Multi-model comparison with interpretable explainability.\n"
        "- Interactive prediction interface."
    )


if __name__ == "__main__":
    main()
