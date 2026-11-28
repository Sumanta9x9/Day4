"""Duplicate / near-duplicate removal with per-parent cap. Prefers newer versions."""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..schemas import Chunk


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def _is_dup(a: Chunk, b: Chunk, jaccard: float, vectors, cosine: float) -> bool:
    if a.content_hash and a.content_hash == b.content_hash:
        return True
    if _jaccard(a.text, b.text) >= jaccard:
        return True
    if vectors and a.chunk_id in vectors and b.chunk_id in vectors:
        va, vb = vectors[a.chunk_id], vectors[b.chunk_id]
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        return denom > 0 and float(va @ vb) / denom >= cosine
    return False


def _newer(a: Chunk, b: Chunk) -> bool:
    return bool(a.publication_date and b.publication_date and a.publication_date > b.publication_date)


def dedupe(items: list[tuple[Chunk, float]], max_per_parent: int = 2, jaccard: float = 0.9,
           vectors: dict[str, np.ndarray] | None = None, cosine: float = 0.95) -> list[tuple[Chunk, float]]:
    kept: list[tuple[Chunk, float]] = []
    per_parent: Counter = Counter()
    for chunk, score in items:
        dup = next((i for i, (k, _) in enumerate(kept) if _is_dup(chunk, k, jaccard, vectors, cosine)), None)
        if dup is not None:
            old = kept[dup][0]
            if _newer(chunk, old):
                per_parent[old.parent_id] -= 1
                kept[dup] = (chunk, score)
                per_parent[chunk.parent_id] += 1
            continue
        if chunk.parent_id and per_parent[chunk.parent_id] >= max_per_parent:
            continue
        kept.append((chunk, score))
        per_parent[chunk.parent_id] += 1
    return kept
