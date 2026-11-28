"""In-memory BM25 (rank_bm25.BM25Okapi) rebuilt from chunks; never pickled."""
from __future__ import annotations

from rank_bm25 import BM25Okapi

from ..config import BM25
from ..schemas import Chunk
from .tokenize import tokenize


def _protected_terms(chunks: list[Chunk]) -> frozenset[str]:
    names: set[str] = set()
    for c in chunks:
        for n in [c.medicine_name, c.generic_name, *c.brand_names]:
            if n:
                names.update(tokenize(n, stem=False))
    return frozenset(names)


class BM25Index:
    def __init__(self, settings: BM25 | None = None, stem: bool = True):
        self.settings = settings or BM25()
        self.stem = stem
        self._ids: list[str] = []
        self._chunks: list[Chunk] = []
        self._protected: frozenset[str] = frozenset()
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        return len(self._ids)

    def _text(self, c: Chunk) -> str:
        extra = " ".join(n for n in [c.medicine_name, c.generic_name, *c.brand_names] if n)
        return f"{c.index_text}\n{extra}"

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._ids = [c.chunk_id for c in chunks]
        self._protected = _protected_terms(chunks)
        corpus = [tokenize(self._text(c), self._protected, self.stem) for c in chunks]
        self._bm25 = BM25Okapi(corpus, k1=self.settings.k1, b=self.settings.b) if corpus else None

    def search(self, query: str, k: int, where: dict | None = None) -> list[tuple[str, float]]:
        if not self._bm25 or k <= 0:
            return []
        q = tokenize(query, self._protected, self.stem)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[tuple[str, float]] = []
        for i in ranked:
            if scores[i] <= 0:
                break
            if where and any(getattr(self._chunks[i], key, None) != val for key, val in where.items()):
                continue
            out.append((self._ids[i], float(scores[i])))
            if len(out) >= k:
                break
        return out
