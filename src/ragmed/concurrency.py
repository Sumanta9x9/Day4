"""Bound concurrent model inference. On a small CPU, running many torch forward passes at once
oversubscribes the cores and makes every request slower; a small gate keeps throughput high."""
from __future__ import annotations

import threading


class InferenceGate:
    def __init__(self, limit: int):
        self._sem = threading.BoundedSemaphore(max(1, limit))

    def __enter__(self):
        self._sem.acquire()
        return self

    def __exit__(self, *exc):
        self._sem.release()
        return False


class GatedEmbedder:
    def __init__(self, inner, gate: InferenceGate):
        self._inner, self._gate = inner, gate

    def __getattr__(self, name):  # model_name, count_tokens, ... pass straight through
        return getattr(self._inner, name)

    def embed_documents(self, texts):
        with self._gate:
            return self._inner.embed_documents(texts)

    def embed_query(self, text):
        with self._gate:
            return self._inner.embed_query(text)


class GatedReranker:
    def __init__(self, inner, gate: InferenceGate):
        self._inner, self._gate = inner, gate

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def rerank(self, query, chunks, top_n):
        with self._gate:
            return self._inner.rerank(query, chunks, top_n)
