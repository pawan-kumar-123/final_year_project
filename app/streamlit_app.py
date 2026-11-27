"""Interactive Streamlit proof-of-concept dashboard for StreamMood."""

from pathlib import Path
import pandas as pd
import streamlit as st
from transformers import pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DISTILBERT_DIR = PROJECT_ROOT / "models" / "distilbert_sentiment"
COMPARISON_REPORT_PATH = PROJECT_ROOT / "reports" / "model_comparison.md"

st.set_page_config(
    page_title="🎭 StreamMood - Sentiment Analysis",
    page_icon="🎭",
    layout="centered",
)


@st.cache_resource
def load_sentiment_pipeline():
    """Load the fine-tuned DistilBERT model and tokenizer once across reruns."""
    return pipeline(
        task="text-classification",
        model=str(DISTILBERT_DIR),
        tokenizer=str(DISTILBERT_DIR),
        top_k=None,
    )


def render_sidebar() -> None:
    """Display baseline vs. DistilBERT comparison metrics from the report."""
    with st.sidebar:
        st.header("📊 Model Comparison")
        if COMPARISON_REPORT_PATH.exists():
            st.markdown(COMPARISON_REPORT_PATH.read_text(encoding="utf-8"))
        else:
            st.info(
                "Comparison report not found at `reports/model_comparison.md`. "
                "Run `pipeline/train_distilbert.py` to generate it."
            )


def main() -> None:
    render_sidebar()

    st.title("🎭 StreamMood - Sentiment Analysis")
    st.write(
        "Live demo of our NLP models trained on the NASA Artemis II live chat dataset. "
        "Enter a chat message below to classify its sentiment using our fine-tuned DistilBERT model."
    )

    if not DISTILBERT_DIR.exists():
        st.error(
            f"Saved DistilBERT model not found at `{DISTILBERT_DIR}`. "
            "Run `pipeline/train_distilbert.py` first."
        )
        return

    classifier = load_sentiment_pipeline()

    user_text = st.text_area(
        "Chat Message",
        placeholder="e.g., This launch is amazing! Go Artemis!",
        height=110,
    )

    if st.button("Analyze Sentiment", type="primary"):
        cleaned = user_text.strip()
        if not cleaned:
            st.warning("Please enter a chat message before analyzing.")
            return

        results = classifier(cleaned)[0]
        scores_by_label = {item["label"].lower(): float(item["score"]) for item in results}

        top_item = max(results, key=lambda item: item["score"])
        top_label = top_item["label"].lower()
        confidence_pct = float(top_item["score"]) * 100.0

        display_msg = f"**Predicted Sentiment:** {top_label.capitalize()} ({confidence_pct:.2f}% confidence)"
        if top_label == "positive":
            st.success(display_msg)
        elif top_label == "neutral":
            st.warning(display_msg)
        else:
            st.error(display_msg)

        st.subheader("Class Probability Scores")
        chart_df = pd.DataFrame(
            {
                "Probability": [
                    scores_by_label.get("positive", 0.0),
                    scores_by_label.get("neutral", 0.0),
                    scores_by_label.get("negative", 0.0),
                ]
            },
            index=["Positive", "Neutral", "Negative"],
        )
        st.bar_chart(chart_df)


if __name__ == "__main__":
    main()
