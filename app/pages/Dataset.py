from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.data_loader import DatasetLoader
from src.visualization import plot_attack_distribution, plot_correlation_heatmap, plot_missing_values


@st.cache_data
def load_dataset():
    loader = DatasetLoader()
    return loader.load_processed_data()


def main() -> None:
    st.title("Dataset")
    st.markdown("Explore the processed CICIDS2017 dataset and inspect the cleaned feature set.")

    df = load_dataset()

    if df.empty:
        st.warning("The processed dataset is missing. Use the preprocessing pipeline to generate data first.")
        return

    st.subheader("Preview")
    st.dataframe(df.head(15))

    st.subheader("Class Imbalance")
    st.pyplot(plot_attack_distribution(df))

    st.subheader("Missing Values")
    st.pyplot(plot_missing_values(df))

    st.subheader("Correlation Heatmap")
    st.pyplot(plot_correlation_heatmap(df))


if __name__ == "__main__":
    main()
