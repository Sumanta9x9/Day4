"""Structured trace logging and in-memory live metrics. Never logs the raw
question (hash + length only) unless RAG_LOG_QUESTIONS=1; never logs secrets."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque

import numpy as np

logger = logging.getLogger("ragmed.trace")


def fingerprint(question: str) -> tuple[str, int]:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:12], len(question)


def log_trace(record: dict, question: str | None = None) -> None:
    if question is not None and os.environ.get("RAG_LOG_QUESTIONS") == "1":
        record = {**record, "question": question}
    logger.info(json.dumps(record, default=str))


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


class Metrics:
    def __init__(self, window: int = 1000):
        self._rows: deque[dict] = deque(maxlen=window)
        self._lock = threading.Lock()
        self._total = 0
        self._emergencies = 0

    def record(self, total_ms: float, ttft_ms: float | None, abstain: bool, emergency: bool,
               tte_ms: float | None = None, tokens_per_s: float | None = None) -> None:
        with self._lock:
            self._total += 1
            self._emergencies += int(emergency)
            self._rows.append({"ts": time.time(), "total": total_ms, "ttft": ttft_ms, "abstain": abstain,
                               "tte": tte_ms, "tps": tokens_per_s})

    def snapshot(self) -> dict:
        with self._lock:
            rows = list(self._rows)
            total, emergencies = self._total, self._emergencies
        totals = [r["total"] for r in rows]
        ttfts = [r["ttft"] for r in rows if r["ttft"] is not None]
        ttes = [r["tte"] for r in rows if r["tte"] is not None]
        tps = [r["tps"] for r in rows if r["tps"] is not None]
        recent = [r for r in rows if r["ts"] >= time.time() - 60]
        return {
            "requests": total,
            "latency_ms": {"p50": _pct(totals, 50), "p95": _pct(totals, 95)},
            "ttft_ms": {"p50": _pct(ttfts, 50), "p95": _pct(ttfts, 95)},
            "tte_ms": {"p50": _pct(ttes, 50), "p95": _pct(ttes, 95)},
            "tokens_per_s": float(np.mean(tps)) if tps else None,
            "abstain_rate": (sum(r["abstain"] for r in rows) / len(rows)) if rows else 0.0,
            "emergency_count": emergencies,
            "throughput_qps": (len(recent) / 60.0) if recent else None,
        }
