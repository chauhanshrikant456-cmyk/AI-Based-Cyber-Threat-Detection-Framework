# IBM Internship Report: AI-Based Cyber Threat Detection Framework

## Abstract

This report presents the design, implementation, and evaluation of an AI-based Cyber Threat Detection Framework using the CICIDS2017 dataset. The system performs data preprocessing, feature engineering, model training, evaluation, explainability, and visualization through an interactive dashboard.

## Introduction

Cybersecurity is a critical domain where machine learning can help detect anomalies and malicious traffic patterns. This project provides a production-quality framework for threat detection, explainable AI, and dashboard-driven insights.

## Literature Survey

Existing research highlights ensemble classifiers, feature selection, and SHAP explainability in cybersecurity. The CICIDS2017 dataset is widely used for network intrusion detection research.

## Problem Statement

Classify network traffic into benign and multiple attack categories while using balanced samples and explainable model predictions.

## Objectives

- Build a modular Python pipeline.
- Preprocess and sample CICIDS2017 CSV files.
- Train and compare multiple machine learning models.
- Save the best model and artifacts.
- Provide an interactive Streamlit dashboard.

## Methodology

The system separates data ingestion, preprocessing, feature engineering, training, evaluation, and explanation into reusable modules.

## Architecture

- `src/config.py`
- `src/preprocessing.py`
- `src/feature_engineering.py`
- `src/model_selection.py`
- `src/train_model.py`
- `src/evaluate_model.py`
- `src/explainability.py`
- `app/` dashboard pages

## Dataset

The CICIDS2017 Machine Learning CSV dataset is processed and balanced into a 100,000-row dataset stored in `data/processed/cyber_dataset.csv`.

## Algorithms

- Logistic Regression
- Decision Tree
- Random Forest
- KNN
- SVM
- XGBoost
- LightGBM

## Results

The framework saves the best model to `models/best_model.pkl`, evaluation metrics to `outputs/evaluation_metrics.json`, and charts to `outputs/`.

## Conclusion

This project demonstrates a complete production-like AI workflow for cyber threat detection with explainability and an interactive dashboard.

## Future Work

- Add real-time intrusion detection.
- Deploy in the cloud.
- Add drift monitoring.

## References

- CICIDS2017 dataset
- scikit-learn documentation
- SHAP documentation
- Streamlit documentation
