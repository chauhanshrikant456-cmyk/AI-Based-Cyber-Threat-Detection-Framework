# AI-Based Cyber Threat Detection Framework

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/downloads/release/python-3130/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-orange)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Project Overview

A production-quality end-to-end cybersecurity solution that detects malicious network traffic using machine learning models trained on the CICIDS2017 dataset.

## Key Features

- Memory-efficient dataset preprocessing across multiple CICIDS2017 CSV files.
- Balanced multiclass detection for realistic attack categories.
- Automated feature engineering, encoding, scaling, and recursive feature selection.
- Model training and comparison across Random Forest, Decision Tree, XGBoost, LightGBM, Logistic Regression, SVM, and KNN.
- Model evaluation with accuracy, precision, recall, F1-score, ROC AUC, confusion matrix, and learning curves.
- SHAP explainability for feature importance and prediction interpretation.
- Interactive Streamlit dashboard with pages for dataset, EDA, feature importance, model comparison, prediction, and about.

## Repository Structure

```text
AI-Based-Cyber-Threat-Detection-Framework/
├── app/
│   ├── app.py
│   ├── pages/
│   │   ├── About.py
│   │   ├── Dataset.py
│   │   ├── EDA.py
│   │   ├── FeatureImportance.py
│   │   ├── Home.py
│   │   ├── ModelComparison.py
│   │   └── Prediction.py
│   └── assets/
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
├── models/
├── notebooks/
├── outputs/
├── reports/
├── screenshots/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate_model.py
│   ├── explainability.py
│   ├── feature_engineering.py
│   ├── logger.py
│   ├── model_selection.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── utils.py
│   └── visualization.py
├── tests/
├── .github/
│   └── workflows/
├── .env.example
├── dataset_link.txt
├── LICENSE
├── README.md
├── requirements.txt
