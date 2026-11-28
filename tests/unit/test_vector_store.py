import numpy as np

from ragmed.config import load_settings
from ragmed.indexing.vector_store import ChromaStore
from ragmed.schemas import Chunk


def _chunks():
    return [
        Chunk(chunk_id="a", doc_id="D1", text="alpha", medicine_name="Warfarin", source_file="a.md"),
        Chunk(chunk_id="b", doc_id="D2", text="beta", medicine_name=None, source_file="b.md"),
        Chunk(chunk_id="c", doc_id="D1", text="gamma", medicine_name="Warfarin", source_file="a.md"),
    ]


def _vecs():
    v = np.eye(3, dtype="float32")
    return v


def test_search_returns_nearest_first_with_similarity(tmp_path):
    store = ChromaStore(tmp_path / "chroma", load_settings().hnsw)
    store.add(_chunks(), _vecs())
    hits = store.search(np.array([0, 1, 0], dtype="float32"), 2)
    assert hits[0][0] == "b" and hits[0][1] > 0.99
    assert store.count() == 3


def test_where_filter_and_multi_key(tmp_path):
    store = ChromaStore(tmp_path / "chroma", load_settings().hnsw)
    store.add(_chunks(), _vecs())
    ids = [h[0] for h in store.search(np.array([1, 1, 1], dtype="float32"), 5, where={"doc_id": "D1"})]
    assert set(ids) == {"a", "c"}
    ids = [h[0] for h in store.search(np.array([1, 1, 1], dtype="float32"), 5,
                                      where={"doc_id": "D1", "medicine_name": "Warfarin"})]
    assert set(ids) == {"a", "c"}


def test_add_twice_is_idempotent_and_reset_empties(tmp_path):
    store = ChromaStore(tmp_path / "chroma", load_settings().hnsw)
    store.add(_chunks(), _vecs())
    store.add(_chunks(), _vecs())
    assert store.count() == 3
    store.reset()
    assert store.count() == 0


def test_replace_upserts_new_and_removes_stale_without_dropping_collection(tmp_path):
    store = ChromaStore(tmp_path / "chroma", load_settings().hnsw)
    store.add(_chunks(), _vecs())
    keep = _chunks()[:2]
    store.replace(keep, _vecs()[:2])
    assert store.count() == 2 and {h[0] for h in store.search(np.array([1, 1, 1], dtype="float32"), 5)} == {"a", "b"}
