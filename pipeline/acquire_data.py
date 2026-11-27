"""Phase 1: Acquire and inspect the NASA Artemis II Live Chat Dataset."""

from pathlib import Path
import urllib.request
import pandas as pd

DATASET_URL = (
    "https://huggingface.co/datasets/JosJenn/"
    "nasa-artemis-ii-live-chat-comments/resolve/main/data/train-00000-of-00001.parquet"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_PARQUET = RAW_DIR / "artemis_ii_chat_raw.parquet"


def download_dataset(force: bool = False) -> Path:
    """Download the raw NASA Artemis II replay parquet file if not already cached."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_PARQUET.exists() and not force:
        print(f"[Phase 1] Raw dataset already exists at: {RAW_PARQUET}")
        return RAW_PARQUET

    print(f"[Phase 1] Downloading dataset from {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, RAW_PARQUET)
    size_mb = RAW_PARQUET.stat().st_size / (1024 * 1024)
    print(f"[Phase 1] Saved {RAW_PARQUET} ({size_mb:.2f} MB)")
    return RAW_PARQUET


def inspect_dataset(parquet_path: Path) -> None:
    """Load the raw dataset and print schema, counts, and sample records."""
    df = pd.read_parquet(parquet_path)
    print(f"[Phase 1] Loaded shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("[Phase 1] Columns & dtypes:")
    for col, dtype in df.dtypes.items():
        nulls = int(df[col].isna().sum())
        print(f"  - {col}: {dtype} (nulls={nulls:,})")

    if "platform" in df.columns:
        print("\n[Phase 1] Platform counts:")
        print(df["platform"].value_counts(dropna=False).to_string())

    if "sentiment" in df.columns:
        print("\n[Phase 1] Sentiment value counts:")
        print(df["sentiment"].value_counts(dropna=False).to_string())

    if "msg_type" in df.columns:
        print("\n[Phase 1] msg_type value counts:")
        print(df["msg_type"].value_counts(dropna=False).to_string())

    print("\n[Phase 1] Sample rows:")
    cols = [c for c in ["published_at", "platform", "msg_type", "sentiment", "message"] if c in df.columns]
    print(df[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    path = download_dataset()
    inspect_dataset(path)
