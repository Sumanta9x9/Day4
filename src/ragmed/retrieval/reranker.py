"""Stage 2: cross-encoder reranking and threshold calibration.

Scores are model-specific (sentence-transformers applies a sigmoid for
single-label cross-encoders, but that is NOT a calibrated probability), so a
cutoff must be calibrated on evaluation data, never assumed.
"""
from __future__ import annotations

from ..schemas import Chunk


class CrossEncoderReranker:
    def __init__(self, model_name: str, scorer=None, max_length: int = 512, batch_size: int = 16):
        self.model_name, self.max_length, self.batch_size = model_name, max_length, batch_size
        self._scorer = scorer

    @property
    def scorer(self):
        if self._scorer is None:
            from sentence_transformers import CrossEncoder

            self._scorer = CrossEncoder(self.model_name, device="cpu", max_length=self.max_length)
        return self._scorer

    def rerank(self, query: str, chunks: list[Chunk], top_n: int) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []
        scores = self.scorer.predict([(query, c.index_text) for c in chunks],
                                     batch_size=self.batch_size, show_progress_bar=False)
        scored = [(c, float(s)) for c, s in zip(chunks, scores)]
        return sorted(scored, key=lambda cs: -cs[1])[:top_n]  # sorted() is stable: ties keep input order


def calibrate_threshold(answerable_scores: list[float], no_answer_scores: list[float],
                        max_false_abstain: float = 0.05) -> float | None:
    """Pick a cutoff that rejects as many no-answer queries as possible while
    wrongly rejecting at most `max_false_abstain` of answerable ones.
    Returns None if no cutoff rejects any no-answer query within that budget."""
    if not answerable_scores or not no_answer_scores:
        return None
    pts = sorted(set(answerable_scores) | set(no_answer_scores))
    candidates = [(a + b) / 2 for a, b in zip(pts, pts[1:])]
    n_a, n_n = len(answerable_scores), len(no_answer_scores)
    feasible = []
    for t in candidates:
        false_abstain = sum(s < t for s in answerable_scores) / n_a
        if false_abstain <= max_false_abstain:
            feasible.append((sum(s < t for s in no_answer_scores) / n_n, t))
    if not feasible:
        return None
    best = max(r for r, _ in feasible)
    if best == 0:
        return None
    ties = [t for r, t in feasible if r == best]
    return ties[len(ties) // 2]
