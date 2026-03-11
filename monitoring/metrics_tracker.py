import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import threading
from datetime import datetime, timezone

import config

_lock = threading.Lock()


def _load():
    if not os.path.exists(config.METRICS_LOG_PATH):
        return []
    try:
        with open(config.METRICS_LOG_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            return []
        return json.loads(content)
    except Exception:
        print("metrics_log.json corrupted - resetting.")
        _write([])
        return []


def _write(records):
    os.makedirs(os.path.dirname(config.METRICS_LOG_PATH), exist_ok=True)
    tmp = config.METRICS_LOG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    os.replace(tmp, config.METRICS_LOG_PATH)


def append_record(record):
    with _lock:
        records = _load()
        record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        records.append(record)
        _write(records)


def get_all():
    with _lock:
        return _load()


def get_latest(n=20):
    with _lock:
        return _load()[-n:]


def clear():
    with _lock:
        _write([])
