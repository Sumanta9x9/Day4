from ragmed.retrieval.dedup import dedupe
from ragmed.schemas import Chunk


def _c(cid, text, parent="P1", date=None, h=None):
    return Chunk(chunk_id=cid, doc_id="D", text=text, parent_id=parent, publication_date=date,
                 content_hash=h or cid)


def test_exact_hash_duplicates_removed_keep_higher_ranked():
    items = [(_c("a", "alpha beta", h="H"), 0.9), (_c("b", "alpha beta", parent="P2", h="H"), 0.8)]
    assert [c.chunk_id for c, _ in dedupe(items)] == ["a"]


def test_caps_chunks_per_parent():
    items = [(_c(f"c{i}", f"distinct words number {i} unique{i}"), 1 - i / 10) for i in range(4)]
    assert [c.chunk_id for c, _ in dedupe(items, max_per_parent=2)] == ["c0", "c1"]


def test_near_duplicate_prefers_newer_version():
    base = "warfarin may increase bleeding risk with ibuprofen and aspirin use in patients today"
    old = (_c("old", base + " v1", parent="P1", date="2022-05-12"), 0.95)
    new = (_c("new", base + " v2", parent="P2", date="2024-09-16"), 0.90)
    out = dedupe([old, new], jaccard=0.8)
    assert [c.chunk_id for c, _ in out] == ["new"]


def test_distinct_chunks_preserved_in_order():
    items = [(_c("a", "storage room temperature", parent="P1"), 0.9), (_c("b", "pregnancy fetal harm", parent="P2"), 0.8)]
    assert [c.chunk_id for c, _ in dedupe(items)] == ["a", "b"]
