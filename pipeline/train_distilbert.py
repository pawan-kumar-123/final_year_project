"""Phase 4: Fine-tune DistilBERT with class imbalance handling and compare against baseline."""

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from config import (
    BASELINE_METRICS_PATH,
    COMPARISON_REPORT_PATH,
    DISTILBERT_DIR,
    DISTILBERT_METRICS_PATH,
    ID2LABEL,
    LABEL2ID,
    LABEL_NAMES,
    LABELED_CSV,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
)

MODEL_CKPT = "distilbert-base-uncased"


class WeightedTrainer(Trainer):
    """Hugging Face Trainer with class-weighted CrossEntropyLoss for imbalanced classes."""

    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred) -> dict[str, float]:
    """Compute accuracy, macro F1, and weighted F1 for Trainer evaluation."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "weighted_f1": float(f1_score(labels, preds, average="weighted")),
    }


def undersample_majority(
    df_train: pd.DataFrame,
    max_neutral: int,
    max_positive: int | None = None,
) -> pd.DataFrame:
    """Undersample over-represented classes while retaining all minority 'negative' samples."""
    parts = [df_train[df_train["label_id"] == LABEL2ID["negative"]]]

    neutral_df = df_train[df_train["label_id"] == LABEL2ID["neutral"]]
    if len(neutral_df) > max_neutral:
        neutral_df = neutral_df.sample(n=max_neutral, random_state=RANDOM_STATE)
    parts.append(neutral_df)

    pos_df = df_train[df_train["label_id"] == LABEL2ID["positive"]]
    if max_positive is not None and len(pos_df) > max_positive:
        pos_df = pos_df.sample(n=max_positive, random_state=RANDOM_STATE)
    parts.append(pos_df)

    combined = pd.concat(parts, ignore_index=True)
    return combined.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def write_comparison_report(distilbert_metrics: dict) -> None:
    """Generate a Markdown comparative report (Baseline vs. DistilBERT)."""
    baseline = {}
    if BASELINE_METRICS_PATH.exists():
        baseline = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))

    lines = [
        "# StreamMood Milestone 1: Model Comparison Report",
        "",
        "Comparison between the **Phase 3 Baseline (TF-IDF + Logistic Regression)** and **Phase 4 Transformer (DistilBERT)** evaluated on the exact same held-out 20% stratified test set.",
        "",
        "## 1. Overall Metrics",
        "",
        "| Metric | TF-IDF + Logistic Regression | DistilBERT (Fine-Tuned) |",
        "| :--- | :---: | :---: |",
    ]

    if baseline:
        lines.extend(
            [
                f"| Test Samples | {baseline['test_samples']:,} | {distilbert_metrics['test_samples']:,} |",
                f"| Accuracy | {baseline['accuracy']:.4f} | {distilbert_metrics['accuracy']:.4f} |",
                f"| Macro F1 | {baseline['macro_f1']:.4f} | {distilbert_metrics['macro_f1']:.4f} |",
                f"| Weighted F1 | {baseline['weighted_f1']:.4f} | {distilbert_metrics['weighted_f1']:.4f} |",
                f"| Train Time (s) | {baseline['train_seconds']:.2f} | {distilbert_metrics['train_seconds']:.2f} |",
                f"| Test Inference Time (s) | {baseline['test_inference_seconds']:.4f} | {distilbert_metrics['test_inference_seconds']:.4f} |",
            ]
        )
    else:
        lines.append(
            f"| Macro F1 | N/A | {distilbert_metrics['macro_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Class Test Performance",
            "",
            "| Sentiment | Support | Baseline F1 | DistilBERT Precision | DistilBERT Recall | DistilBERT F1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for lbl in LABEL_NAMES:
        d_cls = distilbert_metrics["per_class"][lbl]
        b_f1 = f"{baseline['per_class'][lbl]['f1']:.4f}" if baseline else "N/A"
        lines.append(
            f"| `{lbl}` | {d_cls['support']:,} | {b_f1} | "
            f"{d_cls['precision']:.4f} | {d_cls['recall']:.4f} | {d_cls['f1']:.4f} |"
        )

    pos_cap_note = (
        f" and `positive` to {distilbert_metrics['positive_cap']:,} rows"
        if distilbert_metrics.get("positive_cap")
        else ""
    )
    lines.extend(
        [
            "",
            "## 3. Imbalance Handling & Saved Artifacts",
            "",
            f"- **Class Imbalance Strategy:** Undersampled `neutral` in the training split to {distilbert_metrics['neutral_cap']:,} rows{pos_cap_note} while keeping all `negative` training rows, combined with inverse-frequency `CrossEntropyLoss` class weights `{distilbert_metrics['class_weights']}`.",
            f"- **Baseline Artifact:** `{baseline.get('model_path', 'models/baseline_tfidf_logreg.joblib')}`",
            f"- **DistilBERT Artifact:** `{distilbert_metrics['model_path']}`",
        ]
    )

    COMPARISON_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Phase 4] Wrote comparison report -> {COMPARISON_REPORT_PATH}")


def train_distilbert() -> dict:
    """Fine-tune DistilBERT, evaluate on test set, save model/tokenizer and report."""
    if not LABELED_CSV.exists():
        raise FileNotFoundError(f"Labeled CSV not found at {LABELED_CSV}. Run pipeline/preprocess.py first.")

    set_seed(RANDOM_STATE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DISTILBERT_DIR.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if use_cuda else "cpu"
    print(f"[Phase 4] Using device: {device_name} (cuda={use_cuda})")

    df = pd.read_csv(LABELED_CSV).dropna(subset=["clean_text", "label_id"]).copy()
    df["clean_text"] = df["clean_text"].astype(str)
    df["label_id"] = df["label_id"].astype(int)

    # Identical 80/20 test split as Phase 3 baseline
    train_full_df, test_df = train_test_split(
        df[["clean_text", "label_id"]],
        test_size=TEST_SIZE,
        stratify=df["label_id"],
        random_state=RANDOM_STATE,
    )

    # Carve out a 10% validation split from training data
    train_df, val_df = train_test_split(
        train_full_df,
        test_size=0.1,
        stratify=train_full_df["label_id"],
        random_state=RANDOM_STATE,
    )

    # Cap majority classes in training set for tractable runtime + combine with class weights
    neutral_cap = 15000 if use_cuda else 2500
    positive_cap = None if use_cuda else 2500
    max_length = 96 if use_cuda else 64
    num_epochs = 3 if use_cuda else 2

    train_bal_df = undersample_majority(train_df, max_neutral=neutral_cap, max_positive=positive_cap)
    print(
        f"[Phase 4] Balanced train split ({len(train_bal_df):,} rows): "
        + str(train_bal_df["label_id"].value_counts().sort_index().to_dict())
    )

    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2]),
        y=train_bal_df["label_id"].to_numpy(),
    )
    class_weights = torch.tensor(raw_weights, dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CKPT)

    def to_hf_dataset(frame: pd.DataFrame) -> Dataset:
        ds = Dataset.from_pandas(
            frame.rename(columns={"clean_text": "text", "label_id": "labels"})[["text", "labels"]],
            preserve_index=False,
        )
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
            batched=True,
            remove_columns=["text"],
        )

    train_ds = to_hf_dataset(train_bal_df)
    val_ds = to_hf_dataset(val_df)
    test_ds = to_hf_dataset(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_CKPT,
        num_labels=len(LABEL_NAMES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    ckpt_dir = DISTILBERT_DIR / "_checkpoints"
    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=num_epochs,
        learning_rate=3e-5,
        weight_decay=0.01,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=128,
        fp16=use_cuda,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
        seed=RANDOM_STATE,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("[Phase 4] Fine-tuning DistilBERT...")
    t0 = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - t0

    # Evaluate on held-out test set
    t1 = time.perf_counter()
    pred_out = trainer.predict(test_ds)
    infer_seconds = time.perf_counter() - t1

    y_pred = np.argmax(pred_out.predictions, axis=-1)
    y_test = test_df["label_id"].to_numpy()

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    cls_report = classification_report(y_test, y_pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).tolist()

    # Save final fine-tuned model and tokenizer cleanly to models/distilbert_sentiment/
    trainer.save_model(str(DISTILBERT_DIR))
    tokenizer.save_pretrained(str(DISTILBERT_DIR))

    # Remove intermediate trainer checkpoints folder to keep models/ clean
    if ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    metrics = {
        "model_name": f"{MODEL_CKPT} (fine-tuned, undersampled + class weights)",
        "device": device_name,
        "neutral_cap": neutral_cap,
        "positive_cap": positive_cap,
        "class_weights": [round(float(w), 4) for w in raw_weights],
        "train_samples": int(len(train_bal_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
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
        "model_path": str(DISTILBERT_DIR),
    }

    DISTILBERT_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_comparison_report(metrics)

    print(f"[Phase 4] Saved DistilBERT model & tokenizer -> {DISTILBERT_DIR}")
    print(f"[Phase 4] Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES, digits=4, zero_division=0))
    return metrics


if __name__ == "__main__":
    train_distilbert()
