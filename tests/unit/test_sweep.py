import numpy as np
import pytest

from eval.sweep import (CachedReranker, DiskCache, Lab, LabConfig, NumpyStore, first_relevant_rank, paired_bootstrap)
from eval.run_eval import load_dataset
from ragmed.schemas import Chunk


def test_first_relevant_rank():
    assert first_relevant_rank(["a", "b", "c"], {"c"}) == 3
    assert first_relevant_rank(["a", "b"], {"z"}) is None
    assert first_relevant_rank(["a"], set()) is None


def test_paired_bootstrap_detects_clear_difference_and_no_difference():
    clear = paired_bootstrap([1.0] * 20, [0.0] * 20, n=500, seed=1)
    assert clear["mean_diff"] == 1.0 and clear["ci_low"] == 1.0 and clear["significant"] is True
    same = paired_bootstrap([0.0, 1.0] * 10, [1.0, 0.0] * 10, n=500, seed=1)
    assert same["mean_diff"] == 0.0 and same["ci_low"] <= 0.0 <= same["ci_high"] and same["significant"] is False


def test_disk_cache_round_trip(tmp_path):
    c = DiskCache(tmp_path / "c.json")
    assert c.get("k") is None
    c.set("k", [1, 2])
    c.save()
    assert DiskCache(tmp_path / "c.json").get("k") == [1, 2]


def test_cached_reranker_scores_each_pair_once():
    class Scorer:
        calls = 0
        def predict(self, pairs, **kw):
            Scorer.calls += len(pairs)
            return [float(len(p[1])) for p in pairs]
    ch = [Chunk(chunk_id=str(i), doc_id="D", text="x" * (i + 1)) for i in range(3)]
    rr = CachedReranker("stub", DiskCache(None), scorer=Scorer())
    first = rr.rerank("q", ch, 3)
    second = rr.rerank("q", ch, 2)
    assert [c.chunk_id for c, _ in first] == ["2", "1", "0"] and len(second) == 2
    assert Scorer.calls == 3


def test_numpy_store_is_exact_cosine():
    chunks = [Chunk(chunk_id=c, doc_id="D", text=c) for c in "abc"]
    store = NumpyStore(chunks, np.eye(3, dtype="float32"))
    ids = [i for i, _ in store.search(np.array([0.1, 1.0, 0.0], dtype="float32"), 2)]
    assert ids == ["b", "a"] and store.count() == 3


@pytest.fixture
def lab(project_root, fake_embedder):
    return Lab(project_root / "data" / "raw", fake_embedder, count_tokens=lambda t: len(t.split()),
               cache_dir=None, root=project_root)


def test_lab_evaluates_systems_and_returns_per_question_ranks(lab):
    rows = [r for r in load_dataset() if r["category"] == "exact_keyword"]
    res = lab.evaluate(LabConfig(), rows)
    assert set(res["systems"]) == {"bm25", "dense", "hybrid"}
    q = res["questions"][0]
    assert {"id", "category"} <= set(q) and {"first_rank", "top_anchors", "mrr"} <= set(q["hybrid"])
    assert 0.0 <= res["systems"]["hybrid"]["recall@5"] <= 1.0


def test_lab_hybrid_with_zero_bm25_weight_matches_dense(lab):
    rows = [r for r in load_dataset() if r["answerable"] and r["relevant"]][:8]
    res = lab.evaluate(LabConfig(w_bm25=0.0), rows)
    for q in res["questions"]:
        assert q["hybrid"]["first_rank"] == q["dense"]["first_rank"]


def test_lab_chunk_size_changes_chunk_count(lab):
    small = lab.build(LabConfig(child_tokens=60)).n_chunks
    big = lab.build(LabConfig(child_tokens=400)).n_chunks
    assert small > big
