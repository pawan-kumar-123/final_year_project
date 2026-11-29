# StreamMood — Milestone 1 (30%: Phases 1–4)

Real-time chat sentiment analysis on the **NASA Artemis II Live Chat Dataset** (`JosJenn/nasa-artemis-ii-live-chat-comments`).

## Folder Structure

```text
.
├── api/                         # Reserved for FastAPI backend (Milestone 2)
├── app/                         # Reserved for Streamlit dashboard (Milestone 3)
├── data/
│   ├── raw/                     # Raw NASA Artemis II Parquet dataset
│   └── processed/               # labeled_training_data.csv & replay_stream.csv
├── models/
│   ├── baseline_tfidf_logreg.joblib
│   └── distilbert_sentiment/    # Fine-tuned DistilBERT model & tokenizer
├── pipeline/
│   ├── config.py
│   ├── acquire_data.py          # Phase 1: Download & inspect dataset
│   ├── preprocess.py            # Phase 2: Clean text, sort timestamps, export CSVs
│   ├── train_baseline.py        # Phase 3: TF-IDF + Logistic Regression
│   ├── train_distilbert.py      # Phase 4: Fine-tuned DistilBERT + comparison report
│   └── run_milestone1.py        # Runs Phases 1–4 sequentially
├── reports/
│   ├── baseline_metrics.json
│   ├── distilbert_metrics.json
│   └── model_comparison.md
└── requirements.txt
```

## Running Milestone 1

```powershell
.\venv\Scripts\python.exe pipeline\acquire_data.py
.\venv\Scripts\python.exe pipeline\preprocess.py
.\venv\Scripts\python.exe pipeline\train_baseline.py
.\venv\Scripts\python.exe pipeline\train_distilbert.py
```

Or run the full Milestone 1 pipeline at once:

```powershell
.\venv\Scripts\python.exe pipeline\run_milestone1.py
.\venv\Scripts\streamlit.exe run app\streamlit_app.py
```
