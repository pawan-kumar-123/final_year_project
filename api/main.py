"""Phase 5: FastAPI backend serving DistilBERT batch sentiment inference."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DISTILBERT_DIR = PROJECT_ROOT / "models" / "distilbert_sentiment"
INFERENCE_BATCH_SIZE = 16

_classifier = None


def get_classifier():
    """Lazily load and cache the fine-tuned DistilBERT text-classification pipeline."""
    global _classifier
    if _classifier is None:
        if not DISTILBERT_DIR.exists():
            raise RuntimeError(
                f"Model directory not found at '{DISTILBERT_DIR}'. "
                "Run Phase 4 (pipeline/train_distilbert.py) first."
            )
        _classifier = pipeline(
            task="text-classification",
            model=str(DISTILBERT_DIR),
            tokenizer=str(DISTILBERT_DIR),
            truncation=True,
            max_length=96,
        )
    return _classifier


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload the DistilBERT model when the FastAPI server starts."""
    get_classifier()
    yield


app = FastAPI(
    title="StreamMood Sentiment API",
    description="Batch sentiment analysis API powered by fine-tuned DistilBERT.",
    version="1.0.0",
    lifespan=lifespan,
)


class BatchRequest(BaseModel):
    """Request schema containing a batch of chat messages to analyze."""

    messages: List[str] = Field(..., min_length=1, description="List of chat messages to classify.")


class MessagePrediction(BaseModel):
    """Prediction result for a single chat message."""

    text: str
    label: str
    score: float


class BatchResponse(BaseModel):
    """Response schema returning predictions for every message in the batch."""

    count: int
    results: List[MessagePrediction]


@app.get("/health")
def health_check() -> dict[str, str]:
    """Verify that the API server is running."""
    return {"status": "ok"}


@app.post("/analyze", response_model=BatchResponse)
def analyze_batch(request: BatchRequest) -> BatchResponse:
    """Run batched DistilBERT sentiment inference on incoming chat messages."""
    classifier = get_classifier()

    # Keep track of non-empty messages so blank strings don't fail tokenization
    non_empty_indices = [i for i, msg in enumerate(request.messages) if msg.strip()]
    non_empty_texts = [request.messages[i] for i in non_empty_indices]

    predictions_by_idx: dict[int, MessagePrediction] = {}
    if non_empty_texts:
        try:
            raw_outputs = classifier(non_empty_texts, batch_size=INFERENCE_BATCH_SIZE)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc

        for idx, out in zip(non_empty_indices, raw_outputs):
            predictions_by_idx[idx] = MessagePrediction(
                text=request.messages[idx],
                label=str(out["label"]).lower(),
                score=round(float(out["score"]), 4),
            )

    results = [
        predictions_by_idx.get(
            i,
            MessagePrediction(text=msg, label="neutral", score=1.0),
        )
        for i, msg in enumerate(request.messages)
    ]
    return BatchResponse(count=len(results), results=results)
