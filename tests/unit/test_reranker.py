import pytest

from ragmed.retrieval.reranker import CrossEncoderReranker, calibrate_threshold
from ragmed.schemas import Chunk


def _c(cid, text):
    return Chunk(chunk_id=cid, doc_id="D", text=text, breadcrumb="Warfarin › X")


class StubScorer:
    def __init__(self, table):
        self.table = table
        self.seen = []

    def predict(self, pairs, **kw):
        self.seen.append(list(pairs))
        return [self.table[p[1].split("\n")[-1]] for p in pairs]


def test_sorted_descending_and_top_n_respected():
    chunks = [_c("a", "low"), _c("b", "high"), _c("c", "mid")]
    rr = CrossEncoderReranker("stub", scorer=StubScorer({"low": 0.1, "high": 0.9, "mid": 0.5}))
    out = rr.rerank("q", chunks, top_n=2)
    assert [c.chunk_id for c, _ in out] == ["b", "c"]
    assert out[0][1] == pytest.approx(0.9)


def test_ties_keep_input_order():
    chunks = [_c("a", "x"), _c("b", "y"), _c("c", "z")]
    rr = CrossEncoderReranker("stub", scorer=StubScorer({"x": 0.5, "y": 0.5, "z": 0.5}))
    assert [c.chunk_id for c, _ in rr.rerank("q", chunks, 3)] == ["a", "b", "c"]


def test_pairs_use_query_and_breadcrumbed_text_and_empty_input():
    scorer = StubScorer({"t": 1.0})
    rr = CrossEncoderReranker("stub", scorer=scorer)
    rr.rerank("my question", [_c("a", "t")], 1)
    assert scorer.seen[0][0][0] == "my question" and scorer.seen[0][0][1].startswith("Warfarin › X")
    assert rr.rerank("q", [], 5) == []


def test_calibrate_threshold_respects_false_abstain_budget():
    answerable = [0.9, 0.8, 0.85, 0.7, 0.95, 0.6, 0.75, 0.88, 0.92, 0.5, 0.65, 0.97, 0.55, 0.83, 0.78, 0.91, 0.68, 0.72, 0.81, 0.86]
    no_answer = [0.1, 0.2, 0.15, 0.3, 0.05, 0.25, 0.4]
    t = calibrate_threshold(answerable, no_answer, max_false_abstain=0.05)
    assert t is not None
    assert sum(1 for s in answerable if s < t) / len(answerable) <= 0.05
    assert all(s < t for s in no_answer)


def test_calibrate_threshold_none_when_distributions_overlap():
    assert calibrate_threshold([0.3, 0.4, 0.5, 0.6], [0.35, 0.45, 0.55, 0.65], max_false_abstain=0.05) is None


def test_calibrate_threshold_none_without_data():
    assert calibrate_threshold([], [0.1]) is None and calibrate_threshold([0.9], []) is None


@pytest.mark.slow
def test_real_model_ranks_contraindications_above_storage():
    rr = CrossEncoderReranker("BAAI/bge-reranker-base")
    chunks = [_c("store", "Warfarin tablets should be stored at controlled room temperature."),
              _c("contra", "Warfarin is contraindicated in patients with active bleeding or hypersensitivity.")]
    out = rr.rerank("When must warfarin not be used?", chunks, 2)
    assert out[0][0].chunk_id == "contra"
