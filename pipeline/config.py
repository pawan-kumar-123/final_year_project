"""Shared paths, labels, and split configuration for StreamMood Milestone 1."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_PARQUET = RAW_DIR / "artemis_ii_chat_raw.parquet"
LABELED_CSV = PROCESSED_DIR / "labeled_training_data.csv"
REPLAY_CSV = PROCESSED_DIR / "replay_stream.csv"

BASELINE_MODEL_PATH = MODELS_DIR / "baseline_tfidf_logreg.joblib"
BASELINE_METRICS_PATH = REPORTS_DIR / "baseline_metrics.json"

DISTILBERT_DIR = MODELS_DIR / "distilbert_sentiment"
DISTILBERT_METRICS_PATH = REPORTS_DIR / "distilbert_metrics.json"
COMPARISON_REPORT_PATH = REPORTS_DIR / "model_comparison.md"

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_NAMES = ["negative", "neutral", "positive"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
