import streamlit as st


def main() -> None:
    st.title("About")
    st.markdown(
        "This project implements an end-to-end cybersecurity ML framework using the CICIDS2017 dataset. "
        "It is developed as an IBM SkillsBuild AI internship project."
    )

    st.subheader("Developer")
    st.write("Shrikant Chauhan")

    st.subheader("Technologies")
    st.write("Python 3.13, Streamlit, scikit-learn, XGBoost, LightGBM, SHAP, pandas, numpy, matplotlib, seaborn")

    st.subheader("Project Goals")
    st.write(
        "- Detect malicious traffic using machine learning.\n"
        "- Provide explainable AI evidence using SHAP.\n"
        "- Present an interactive dashboard for non-technical stakeholders."
    )


if __name__ == "__main__":
    main()
