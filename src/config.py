from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = PROJECT_ROOT / "logs"
REPORT_DIR = PROJECT_ROOT / "reports"
SCREENSHOT_DIR = PROJECT_ROOT / "screenshots"

TARGET_ROWS = int(os.getenv("TARGET_ROWS", 100000))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.20))
VALIDATION_SIZE = float(os.getenv("VALIDATION_SIZE", 0.10))
TARGET_COLUMN = "Label"

CLASS_LABELS = [
    "Benign",
    "DDoS",
    "PortScan",
    "DoS Hulk",
    "DoS GoldenEye",
    "FTP-Patator",
    "SSH-Patator",
    "Bot",
    "Web Attack",
    "Heartbleed",
    "Brute Force",
]

MODEL_FILE = MODEL_DIR / "best_model.pkl"
SCALER_FILE = MODEL_DIR / "scaler.pkl"
ENCODER_FILE = MODEL_DIR / "label_encoder.pkl"
FEATURE_COLUMNS_FILE = MODEL_DIR / "feature_columns.pkl"
METRICS_FILE = OUTPUT_DIR / "evaluation_metrics.json"
MODEL_COMPARISON_FILE = OUTPUT_DIR / "model_comparison.json"

for folder in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    LOG_DIR,
    REPORT_DIR,
    SCREENSHOT_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)
