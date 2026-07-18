from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_pickle(data: Any, output_path: Path) -> None:
    ensure_directory(output_path.parent)
    with output_path.open("wb") as opener:
        pickle.dump(data, opener)


def load_pickle(input_path: Path) -> Any:
    with input_path.open("rb") as opener:
        return pickle.load(opener)


def save_json(data: dict[str, Any], output_path: Path) -> None:
    ensure_directory(output_path.parent)
    with output_path.open("w", encoding="utf-8") as opener:
        json.dump(data, opener, indent=2)


def load_json(input_path: Path) -> dict[str, Any]:
    with input_path.open("r", encoding="utf-8") as opener:
        return json.load(opener)


def get_class_balance(df: pd.DataFrame, target: str) -> dict[str, int]:
    return df[target].value_counts().sort_values(ascending=False).to_dict()
