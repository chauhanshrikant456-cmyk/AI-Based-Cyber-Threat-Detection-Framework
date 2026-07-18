from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.data_loader import DatasetLoader
from src.visualization import (
    plot_attack_distribution,
    plot_correlation_heatmap,
    plot_boxplot_features,
    plot_histogram_features,
)


@st.cache_data
def load_dataset():
    loader = DatasetLoader()
    return loader.load_processed_data()


def main() -> None:
    st.title("Exploratory Data Analysis")
    st.markdown("Visualize attack distributions, feature correlations, and feature value distributions.")

    df = load_dataset()

    if df.empty:
        st.warning("Processed dataset not available. Run preprocessing first.")
        return

    st.subheader("Attack Distribution")
    st.pyplot(plot_attack_distribution(df))

    st.subheader("Correlation Heatmap")
    st.pyplot(plot_correlation_heatmap(df))

    st.subheader("Feature Boxplots")
    st.pyplot(plot_boxplot_features(df))

    st.subheader("Feature Histograms")
    st.pyplot(plot_histogram_features(df))


if __name__ == "__main__":
    main()
