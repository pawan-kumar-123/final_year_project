"""Phase 6: Real-time Producer-Consumer chat replay and batching pipeline."""

import argparse
from datetime import datetime
from pathlib import Path
import queue
import threading
import time

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPLAY_CSV = PROJECT_ROOT / "data" / "processed" / "replay_stream.csv"
DEFAULT_API_URL = "http://127.0.0.1:8001/analyze"

BATCH_INTERVAL_SECONDS = 5.0
MAX_BATCH_SIZE = 50


def producer(
    msg_queue: queue.Queue,
    csv_path: Path,
    stop_event: threading.Event,
    speed: float = 1.0,
    limit: int | None = None,
) -> None:
    """Read replay CSV, simulate live arrival using timestamp gaps, and enqueue messages."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Replay CSV not found at {csv_path}. Run pipeline/preprocess.py first.")

    df = pd.read_csv(csv_path)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["published_at"]).sort_values("published_at").reset_index(drop=True)

    text_col = "clean_text" if "clean_text" in df.columns else "message"
    df[text_col] = df[text_col].fillna("").astype(str)
    df = df[df[text_col].str.strip().str.len() > 0].reset_index(drop=True)

    if limit is not None and limit > 0:
        df = df.head(limit)

    print(f"[Producer] Starting replay of {len(df):,} messages (speed={speed}x)...")
    prev_ts: datetime | None = None

    for row in df.itertuples(index=False):
        if stop_event.is_set():
            break

        current_ts: datetime = getattr(row, "published_at").to_pydatetime()
        if prev_ts is not None:
            gap_seconds = max(0.0, (current_ts - prev_ts).total_seconds())
            if speed > 0 and gap_seconds > 0:
                time.sleep(gap_seconds / speed)
        prev_ts = current_ts

        msg_text = getattr(row, text_col)
        msg_queue.put(msg_text)

    # Send poison pill to signal the consumer that the stream has ended
    msg_queue.put(None)
    print("[Producer] Finished streaming all messages.")


def send_batch(buffer: list[str], api_url: str) -> None:
    """POST a batch of messages to the FastAPI /analyze endpoint and print results."""
    if not buffer:
        return

    try:
        response = requests.post(
            api_url,
            json={"messages": buffer},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        print(f"\n[Consumer] Sent batch of {len(buffer)} messages -> API status {response.status_code}")
        for item in payload.get("results", []):
            print(f"  [{item['label'].upper():<8} | {item['score']:.2%}] {item['text']}")
    except requests.RequestException as exc:
        print(f"[Consumer] Error calling {api_url}: {exc}")


def consumer(
    msg_queue: queue.Queue,
    api_url: str,
    stop_event: threading.Event,
    batch_interval: float = BATCH_INTERVAL_SECONDS,
    max_batch_size: int = MAX_BATCH_SIZE,
) -> None:
    """Pull messages from the queue, batch every 5s or 50 messages, and send to API."""
    buffer: list[str] = []
    last_flush_time = time.time()

    print(f"[Consumer] Listening for messages (flush every {batch_interval}s or {max_batch_size} msgs)...")

    while not stop_event.is_set():
        try:
            item = msg_queue.get(timeout=0.5)
            if item is None:
                # Poison pill received: flush remaining buffered messages and exit
                msg_queue.task_done()
                send_batch(buffer, api_url)
                buffer.clear()
                break

            buffer.append(item)
            msg_queue.task_done()
        except queue.Empty:
            pass

        elapsed = time.time() - last_flush_time
        if buffer and (elapsed >= batch_interval or len(buffer) >= max_batch_size):
            send_batch(buffer, api_url)
            buffer.clear()
            last_flush_time = time.time()

    print("[Consumer] Stopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="StreamMood Real-Time Producer-Consumer Pipeline")
    parser.add_argument("--csv", type=Path, default=DEFAULT_REPLAY_CSV, help="Path to replay_stream.csv")
    parser.add_argument("--api-url", type=str, default=DEFAULT_API_URL, help="FastAPI /analyze endpoint URL")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (e.g. 10.0 for 10x)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max messages to stream")
    args = parser.parse_args()

    msg_queue: queue.Queue = queue.Queue()
    stop_event = threading.Event()

    prod_thread = threading.Thread(
        target=producer,
        args=(msg_queue, args.csv, stop_event, args.speed, args.limit),
        name="ProducerThread",
    )
    cons_thread = threading.Thread(
        target=consumer,
        args=(msg_queue, args.api_url, stop_event),
        name="ConsumerThread",
    )

    prod_thread.start()
    cons_thread.start()

    try:
        prod_thread.join()
        cons_thread.join()
    except KeyboardInterrupt:
        print("\n[Main] Interrupted by user. Stopping pipeline...")
        stop_event.set()
        msg_queue.put(None)
        prod_thread.join(timeout=5)
        cons_thread.join(timeout=5)


if __name__ == "__main__":
    main()
