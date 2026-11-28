"""Reciprocal Rank Fusion: scale-free fusion of ranked id lists."""
from __future__ import annotations


def rrf(ranked: list[list[str]], weights: list[float], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    order: dict[str, int] = {}
    for lst, w in zip(ranked, weights):
        for rank, cid in enumerate(lst, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            order.setdefault(cid, len(order))
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))
