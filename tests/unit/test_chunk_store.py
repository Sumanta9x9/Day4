from ragmed.indexing.chunk_store import ChunkStore
from ragmed.schemas import Chunk


def test_round_trip_preserves_order_and_fields(tmp_path):
    chunks = [Chunk(chunk_id=f"c{i}", doc_id="D", text=f"t{i}", brand_names=["X"], flags=["f"]) for i in range(3)]
    store = ChunkStore(tmp_path / "p" / "chunks.jsonl")
    store.write(chunks)
    loaded = store.load()
    assert list(loaded) == ["c0", "c1", "c2"]
    assert loaded["c1"].brand_names == ["X"] and loaded["c2"].flags == ["f"]
