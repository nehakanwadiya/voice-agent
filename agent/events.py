"""One JSON line per event in logs/events.jsonl, stamped with a monotonic clock."""
import json
import threading
import time

from .config import LOG_DIR

LOG_DIR.mkdir(exist_ok=True)
EVENT_LOG = LOG_DIR / "events.jsonl"
MAX_LOG_BYTES = 5 * 1024 * 1024   # then start a fresh log; the previous one is kept as events.1.jsonl
_lock = threading.Lock()


def _rotate():
    if EVENT_LOG.exists() and EVENT_LOG.stat().st_size > MAX_LOG_BYTES:
        EVENT_LOG.replace(LOG_DIR / "events.1.jsonl")


_rotate()   # checked once at start-up


def log_event(event: str, **fields):
    record = {"t": round(time.monotonic(), 4), "event": event, **fields}
    print(record, flush=True)
    with _lock, EVENT_LOG.open("a") as f:
        f.write(json.dumps(record) + "\n")
