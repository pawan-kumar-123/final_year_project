"""Run all Milestone 1 phases (Phases 1-4) end-to-end."""

from acquire_data import download_dataset, inspect_dataset
from preprocess import preprocess_dataset
from train_baseline import train_baseline
from train_distilbert import train_distilbert


def main() -> None:
    print("=== Milestone 1 (30%): Phase 1 - Dataset Acquisition ===")
    raw_path = download_dataset()
    inspect_dataset(raw_path)

    print("\n=== Milestone 1 (30%): Phase 2 - Preprocessing & Replay Formatting ===")
    preprocess_dataset()

    print("\n=== Milestone 1 (30%): Phase 3 - Baseline TF-IDF + Logistic Regression ===")
    train_baseline()

    print("\n=== Milestone 1 (30%): Phase 4 - DistilBERT Fine-Tuning & Comparison ===")
    train_distilbert()


if __name__ == "__main__":
    main()
