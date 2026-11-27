# StreamMood Milestone 1: Model Comparison Report

Comparison between the **Phase 3 Baseline (TF-IDF + Logistic Regression)** and **Phase 4 Transformer (DistilBERT)** evaluated on the exact same held-out 20% stratified test set.

## 1. Overall Metrics

| Metric | TF-IDF + Logistic Regression | DistilBERT (Fine-Tuned) |
| :--- | :---: | :---: |
| Test Samples | 21,327 | 21,327 |
| Accuracy | 0.9976 | 0.9861 |
| Macro F1 | 0.9884 | 0.9210 |
| Weighted F1 | 0.9976 | 0.9864 |
| Train Time (s) | 1.83 | 1277.56 |
| Test Inference Time (s) | 0.1582 | 250.5419 |

## 2. Per-Class Test Performance

| Sentiment | Support | Baseline F1 | DistilBERT Precision | DistilBERT Recall | DistilBERT F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `negative` | 123 | 0.9793 | 0.7405 | 0.9512 | 0.8327 |
| `neutral` | 19,258 | 0.9987 | 0.9982 | 0.9866 | 0.9923 |
| `positive` | 1,946 | 0.9872 | 0.8965 | 0.9836 | 0.9380 |

## 3. Imbalance Handling & Saved Artifacts

- **Class Imbalance Strategy:** Undersampled `neutral` in the training split to 2,500 rows and `positive` to 2,500 rows while keeping all `negative` training rows (443 rows), combined with inverse-frequency `CrossEntropyLoss` class weights `[4.0956, 0.7257, 0.7257]`.
- **Baseline Artifact:** `F:\sem 7\final project\models\baseline_tfidf_logreg.joblib`
- **DistilBERT Artifact:** `F:\sem 7\final project\models\distilbert_sentiment`
