from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_attack_distribution(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = df["Label"].value_counts().sort_values(ascending=False)
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette="Spectral")
    ax.set_xticklabels(counts.index, rotation=45, ha="right")
    ax.set_title("Attack Distribution")
    ax.set_ylabel("Count")
    ax.set_xlabel("Attack Type")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    numeric_df = df.select_dtypes(include=["number"]).copy()
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    return fig


def plot_missing_values(df: pd.DataFrame) -> plt.Figure:
    missing = df.isna().sum()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=missing.index, y=missing.values, ax=ax, palette="viridis")
    ax.set_xticklabels(missing.index, rotation=45, ha="right")
    ax.set_title("Missing Value Count by Feature")
    ax.set_ylabel("Missing Count")
    fig.tight_layout()
    return fig


def plot_boxplot_features(df: pd.DataFrame) -> plt.Figure:
    numeric_columns = df.select_dtypes(include=["number"]).columns[:8].tolist()
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.boxplot(data=df[numeric_columns], ax=ax)
    ax.set_title("Boxplot for Sample Numeric Features")
    ax.set_xticklabels(numeric_columns, rotation=45, ha="right")
    fig.tight_layout()
    return fig


def plot_histogram_features(df: pd.DataFrame) -> plt.Figure:
    numeric_columns = df.select_dtypes(include=["number"]).columns[:6].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, column in zip(axes.flatten(), numeric_columns):
        sns.histplot(df[column], kde=True, ax=axis, color="teal")
        axis.set_title(column)
    fig.tight_layout()
    return fig


def plot_model_comparison(metrics: Any) -> pd.DataFrame:
    if isinstance(metrics, dict):
        if "model" in metrics:
            return pd.DataFrame([metrics])
        return pd.DataFrame(metrics)
    return pd.DataFrame(metrics)
