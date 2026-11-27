"""Phase 3: Train and evaluate the baseline TF-IDF + Logistic Regression model."""

import json
import time
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import (
    BASELINE_METRICS_PATH,
    BASELINE_MODEL_PATH,
    LABEL_NAMES,
    LABELED_CSV,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
)


def train_baseline() -> dict:
    """Train TF-IDF + Logistic Regression baseline and save model + metrics."""
    if not LABELED_CSV.exists():
        raise FileNotFoundError(f"Labeled CSV not found at {LABELED_CSV}. Run pipeline/preprocess.py first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(LABELED_CSV)
    df = df.dropna(subset=["clean_text", "label_id"]).copy()
    df["clean_text"] = df["clean_text"].astype(str)
    df["label_id"] = df["label_id"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label_id"],
        test_size=TEST_SIZE,
        stratify=df["label_id"],
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=30000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    print(f"[Phase 3] Training TF-IDF + Logistic Regression on {len(X_train):,} samples...")
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    infer_seconds = time.perf_counter() - t1

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    cls_report = classification_report(y_test, y_pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).tolist()

    joblib.dump(pipeline, BASELINE_MODEL_PATH)

    metrics = {
        "model_name": "TF-IDF + Logistic Regression (class_weight=balanced)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "train_seconds": round(train_seconds, 2),
        "test_inference_seconds": round(infer_seconds, 4),
        "per_class": {
            lbl: {
                "precision": round(cls_report[lbl]["precision"], 4),
                "recall": round(cls_report[lbl]["recall"], 4),
                "f1": round(cls_report[lbl]["f1-score"], 4),
                "support": int(cls_report[lbl]["support"]),
            }
            for lbl in LABEL_NAMES
        },
        "confusion_matrix": cm,
        "model_path": str(BASELINE_MODEL_PATH),
    }

    BASELINE_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"[Phase 3] Saved baseline model -> {BASELINE_MODEL_PATH}")
    print(f"[Phase 3] Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES, digits=4, zero_division=0))
    return metrics


if __name__ == "__main__":
    train_baseline()
