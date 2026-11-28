"""Stage 1: independent BM25 + dense retrieval fused with RRF."""
from __future__ import annotations

import time

from ..config import Settings
from ..schemas import Chunk, RetrievalHit
from .fusion import rrf
from .planner import QueryPlan


class HybridRetriever:
    def __init__(self, settings: Settings, chunks: dict[str, Chunk], store, bm25, embedder):
        self.settings, self.chunks = settings, chunks
        self.store, self.bm25, self.embedder = store, bm25, embedder

    def retrieve(self, plan: QueryPlan, mode: str = "hybrid", where: dict | None = None):
        r = self.settings.retrieval
        timings = {"dense_ms": 0.0, "bm25_ms": 0.0, "fusion_ms": 0.0}
        if not plan.normalized:
            return [], timings
        dense_lists: list[list[str]] = []
        bm25_lists: list[list[str]] = []

        if mode in ("hybrid", "dense"):
            t = time.perf_counter()
            for text in [plan.dense_text, *plan.sub_queries]:
                hits = self.store.search(self.embedder.embed_query(text), r.top_k_dense, where)
                dense_lists.append([i for i, _ in hits])
            timings["dense_ms"] = (time.perf_counter() - t) * 1000
        if mode in ("hybrid", "bm25"):
            t = time.perf_counter()
            for text in [plan.bm25_text, *plan.sub_queries]:
                hits = self.bm25.search(text, r.top_k_bm25, where)
                bm25_lists.append([i for i, _ in hits])
            timings["bm25_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        fused = rrf(dense_lists + bm25_lists,
                    [r.weight_dense] * len(dense_lists) + [r.weight_bm25] * len(bm25_lists), r.rrf_k)
        timings["fusion_ms"] = (time.perf_counter() - t) * 1000

        d_rank = {i: n for n, i in enumerate(dense_lists[0], 1)} if dense_lists else {}
        b_rank = {i: n for n, i in enumerate(bm25_lists[0], 1)} if bm25_lists else {}
        out = [RetrievalHit(chunk_id=i, dense_rank=d_rank.get(i), bm25_rank=b_rank.get(i), fused_score=s)
               for i, s in fused[: self.settings.rerank.candidates]]
        return out, timings
