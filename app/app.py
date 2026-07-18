from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

st.set_page_config(
    page_title="AI Cyber Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("AI-Based Cyber Threat Detection Framework")
st.markdown(
    "This dashboard supports dataset exploration, model comparison, explainability, and cyber threat prediction. "
    "Use the sidebar pages to navigate through the application."
)

st.write("---")

st.header("Welcome")
st.markdown(
    "The AI-Based Cyber Threat Detection Framework provides a production-style pipeline for processing CICIDS2017 data, training and comparing multiple models, and making explainable predictions."
)

st.subheader("Quick Links")
col1, col2 = st.columns(2)
col1.markdown("- Home")
col1.markdown("- Dataset")
col1.markdown("- EDA")
col2.markdown("- Feature Importance")
col2.markdown("- Model Comparison")
col2.markdown("- Prediction")

st.markdown("---")

st.subheader("How to Use")
st.markdown(
    "1. Place CICIDS2017 CSV files into `data/raw/`.\n"
    "2. Run preprocessing with `python -m src.preprocessing`.\n"
    "3. Train the model with `python -m src.train_model`.\n"
    "4. Open the Streamlit dashboard with `streamlit run app/app.py`."
)
