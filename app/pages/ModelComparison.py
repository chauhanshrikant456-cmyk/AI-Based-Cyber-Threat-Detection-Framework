import streamlit as st

from src.evaluate_model import read_evaluation_metrics, read_model_comparison_metrics
from src.visualization import plot_model_comparison


def main() -> None:
    st.title("Model Comparison")
    st.markdown("Compare training and validation performance for candidate machine learning models.")

    model_comparison = read_model_comparison_metrics()
    if not model_comparison:
        st.warning("Model comparison metrics are unavailable. Train the model and generate outputs first.")
        return

    comparison_df = plot_model_comparison(model_comparison)
    st.dataframe(comparison_df)
    st.subheader("Model Metrics")
    if "model" in comparison_df.columns:
        st.bar_chart(comparison_df.set_index("model")["f1_score"])
    else:
        st.write(comparison_df)


if __name__ == "__main__":
    main()
