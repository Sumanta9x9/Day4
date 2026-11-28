import pytest

from ragmed.config import load_settings
from ragmed.indexing.chunk_store import ChunkStore
from ragmed.indexing.vector_store import ChromaStore
from ragmed.ingestion.pipeline import ingest, indexable
from ragmed.retrieval.bm25 import BM25Index
from ragmed.retrieval.hybrid import HybridRetriever
from ragmed.retrieval.planner import plan_query, known_drug_names, load_synonyms


@pytest.fixture
def retriever(project_root, fake_embedder):
    s = load_settings()
    ingest(project_root / "data" / "raw", s, fake_embedder, count_tokens=lambda t: len(t.split()), root=project_root)
    chunks = ChunkStore(project_root / s.paths.chunks_file).load()
    bm25 = BM25Index(s.bm25)
    bm25.build(indexable(list(chunks.values())))
    store = ChromaStore(project_root / s.paths.chroma_dir, s.hnsw)
    r = HybridRetriever(s, chunks, store, bm25, fake_embedder)
    r.known = known_drug_names(list(chunks.values()))
    return r


def _plan(r, q):
    return plan_query(q, r.known | {"ibuprofen"}, load_synonyms("config/synonyms.yaml"))


def test_misspelled_drug_still_retrieves_warfarin_chunk(retriever):
    hits, _ = retriever.retrieve(_plan(retriever, "warfrin bleeding"))
    top = [retriever.chunks[h.chunk_id] for h in hits[:10]]
    assert any("bleeding" in c.text.lower() and c.medicine_name == "Warfarin" for c in top)


def test_exact_code_found_via_bm25_path(retriever):
    hits, _ = retriever.retrieve(_plan(retriever, "CYP2C9"))
    assert "CYP2C9" in retriever.chunks[hits[0].chunk_id].text


def test_interaction_question_puts_table_in_candidate_pool_and_top_of_bm25(retriever):
    # Stage 1 guarantees recall into the rerank candidate pool; precision is the reranker's job.
    plan = _plan(retriever, "Can warfarin and ibuprofen be taken together?")
    pool, _ = retriever.retrieve(plan)
    is_table = lambda h: retriever.chunks[h.chunk_id].chunk_type == "table" and "Ibuprofen" in retriever.chunks[h.chunk_id].text
    assert any(is_table(h) for h in pool)
    bm, _ = retriever.retrieve(plan, mode="bm25")
    assert any(is_table(h) for h in bm[:3])


def test_modes_and_candidate_limit_and_timings(retriever):
    plan = _plan(retriever, "contraindications")
    bm, t1 = retriever.retrieve(plan, mode="bm25")
    de, _ = retriever.retrieve(plan, mode="dense")
    hy, t3 = retriever.retrieve(plan, mode="hybrid")
    assert all(h.dense_rank is None for h in bm) and all(h.bm25_rank is None for h in de)
    assert len(hy) <= load_settings().rerank.candidates
    assert {"dense_ms", "bm25_ms", "fusion_ms"} <= set(t3)
    assert hy[0].fused_score >= hy[-1].fused_score
