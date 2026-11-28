from ragmed.config import Settings, load_settings, get_api_key


def test_defaults_match_approved_plan():
    s = load_settings()
    assert s.chunking.child_tokens == 256
    assert s.chunking.parent_max_tokens == 1000
    assert s.chunking.overlap_tokens == 32
    assert s.chunking.min_chunk_tokens == 50
    assert s.retrieval.top_k_dense == 30 and s.retrieval.top_k_bm25 == 30
    assert s.retrieval.rrf_k == 60
    assert s.retrieval.weight_dense == 1.0 and s.retrieval.weight_bm25 == 1.0
    assert s.rerank.candidates == 30 and s.rerank.final_top_n == 5
    assert s.rerank.min_rerank_score is None
    assert s.context.max_evidence_tokens == 3000
    assert s.hnsw.M == 16 and s.hnsw.construction_ef == 128 and s.hnsw.search_ef == 64
    assert s.bm25.k1 == 1.5 and s.bm25.b == 0.75
    assert s.dense.model == "BAAI/bge-base-en-v1.5" and s.dense.batch_size == 32
    assert s.rerank.model == "BAAI/bge-reranker-base"
    assert s.llm.model == "anthropic/claude-sonnet-5.5"
    assert s.llm.temperature == 0.1 and s.llm.max_tokens == 600
    assert s.server.host == "127.0.0.1"


def test_config_hash_stable_and_sensitive():
    a, b = load_settings(), load_settings()
    assert a.config_hash() == b.config_hash()
    c = load_settings()
    c.retrieval.rrf_k = 61
    assert c.config_hash() != a.config_hash()


def test_api_key_prefers_openrouter_then_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    assert get_api_key(env_file=None) is None
    monkeypatch.setenv("API_KEY", "fallback-value")
    assert get_api_key(env_file=None) == "fallback-value"
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-value")
    assert get_api_key(env_file=None) == "primary-value"


def test_settings_repr_and_hash_never_contain_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "super-secret-key-123")
    s = load_settings()
    assert "super-secret-key-123" not in repr(s)
    assert "super-secret-key-123" not in s.config_hash()
    assert "super-secret-key-123" not in s.model_dump_json()


def test_model_env_override(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "anthropic/other-model")
    assert load_settings().llm.model == "anthropic/other-model"
