"""Retrieval and text metrics. Items are section anchors ('file#section')."""
from __future__ import annotations

import math
import re

import jiwer

from ragmed.schemas import Chunk


def unique_anchors(chunks: list[Chunk]) -> list[str]:
    seen, out = set(), []
    for c in chunks:
        a = f"{c.source_file}#{c.section_path}"
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / k


def mrr(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    if not relevant:
        return None
    for i, a in enumerate(ranked[:k], start=1):
        if a in relevant:
            return 1.0 / i
    return 0.0


def hit_rate(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    dcg = sum(1 / math.log2(i + 1) for i, a in enumerate(ranked[:k], start=1) if a in relevant)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = _norm(reference), _norm(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(min(1.0, jiwer.wer(ref, hyp))) if hyp else 1.0
