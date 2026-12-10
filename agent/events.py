"""One JSON line per event in logs/events.jsonl, stamped with a monotonic clock."""
import json
import threading
import time

from .config import LOG_DIR

LOG_DIR.mkdir(exist_ok=True)
EVENT_LOG = LOG_DIR / "events.jsonl"
_lock = threading.Lock()


def log_event(event: str, **fields):
    record = {"t": round(time.monotonic(), 4), "event": event, **fields}
    print(record, flush=True)
    with _lock, EVENT_LOG.open("a") as f:
        f.write(json.dumps(record) + "\n")
