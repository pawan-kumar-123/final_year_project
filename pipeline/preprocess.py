"""Phase 2: Text cleaning, timestamp parsing, and replay CSV formatting."""

from pathlib import Path
import re
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PARQUET = PROJECT_ROOT / "data" / "raw" / "artemis_ii_chat_raw.parquet"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LABELED_CSV = PROCESSED_DIR / "labeled_training_data.csv"
REPLAY_CSV = PROCESSED_DIR / "replay_stream.csv"

LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[\w.-]+")
EMOJI_SHORTCODE_RE = re.compile(r":([a-zA-Z0-9_+-]+):")
MULTISPACE_RE = re.compile(r"\s+")
HAS_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9\u00C0-\u024F\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF]")


def clean_chat_text(text: object) -> str:
    """Clean chat message by removing URLs, @mentions, and normalizing whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = URL_RE.sub(" ", text)
    cleaned = MENTION_RE.sub(" ", cleaned)
    # Convert :emoji-name: tokens into plain space-separated words
    cleaned = EMOJI_SHORTCODE_RE.sub(lambda m: f" {m.group(1).replace('-', ' ').replace('_', ' ')} ", cleaned)
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def preprocess_dataset() -> tuple[Path, Path]:
    """Load raw parquet, clean text, parse & sort timestamps, and export CSVs."""
    if not RAW_PARQUET.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_PARQUET}. Run pipeline/acquire_data.py first.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(RAW_PARQUET)
    initial_count = len(df)

    # Parse timestamps and sort chronologically
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["published_at"]).sort_values("published_at").reset_index(drop=True)

    # Clean message text
    df["message"] = df["message"].fillna("").astype(str)
    df["clean_text"] = df["message"].map(clean_chat_text)

    # Keep messages that retain at least one alphanumeric/script character after cleaning
    valid_mask = df["clean_text"].str.len().gt(0) & df["clean_text"].str.contains(HAS_WORD_CHAR_RE, regex=True)
    df_clean = df.loc[valid_mask].copy().reset_index(drop=True)

    # Compute inter-message time gaps for Phase 6 replay simulation
    df_clean["time_delta_sec"] = (
        df_clean["published_at"].diff().dt.total_seconds().fillna(0.0).clip(lower=0.0).round(4)
    )

    # Export replay_stream.csv (all chronologically ordered cleaned chat messages)
    replay_cols = ["id", "published_at", "time_delta_sec", "platform", "message", "clean_text", "sentiment"]
    df_clean[replay_cols].to_csv(REPLAY_CSV, index=False)

    # Export labeled_training_data.csv (rows with valid sentiment labels)
    df_labeled = df_clean[df_clean["sentiment"].isin(LABEL_MAP)].copy()
    df_labeled["label_id"] = df_labeled["sentiment"].map(LABEL_MAP)
    labeled_cols = ["id", "published_at", "platform", "clean_text", "sentiment", "label_id"]
    df_labeled[labeled_cols].to_csv(LABELED_CSV, index=False)

    print(f"[Phase 2] Raw rows: {initial_count:,}")
    print(f"[Phase 2] Cleaned replay rows exported to {REPLAY_CSV}: {len(df_clean):,}")
    print(f"[Phase 2] Labeled rows exported to {LABELED_CSV}: {len(df_labeled):,}")
    print("[Phase 2] Labeled sentiment distribution:")
    print(df_labeled["sentiment"].value_counts().to_string())
    return LABELED_CSV, REPLAY_CSV


if __name__ == "__main__":
    preprocess_dataset()
