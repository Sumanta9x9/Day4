import json

import pytest
from fastapi.testclient import TestClient

from ragmed.api.app import create_app
from ragmed.config import load_settings

KEY = "sk-test-SECRET-KEY-98765"


def _tc(app, **kw):
    return TestClient(app, base_url="http://127.0.0.1:8000", **kw)


def _events(text: str):
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(l.split(": ", 1) for l in block.splitlines() if ": " in l)
        out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.fixture
def client(make_pipeline, project_root, monkeypatch):
    monkeypatch.delenv("RAG_DEBUG_UI", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    pipe = make_pipeline()
    app = create_app(pipeline=pipe, root=project_root, rate_limit_per_min=1000)
    with _tc(app) as c:
        c.pipe, c.root = pipe, project_root
        yield c


def test_ask_streams_evidence_tokens_final(client):
    r = client.post("/api/ask", json={"question": "What are the contraindications of warfarin?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = _events(r.text)
    names = [n for n, _ in ev]
    assert names[0] == "evidence" and names[-1] == "final" and "token" in names
    assert ev[-1][1]["trace_id"] and "type" not in ev[0][1]


def test_health_reports_index_and_llm_state(client):
    j = client.get("/api/health").json()
    assert j["status"] == "ok" and j["index_chunks"] > 0 and isinstance(j["llm_configured"], bool)


def test_config_never_exposes_secrets(client):
    r = client.get("/api/config")
    assert r.status_code == 200 and KEY not in r.text and "api_key" not in r.text.lower()
    j = r.json()
    assert j["debug_ui"] is False and j["settings"]["retrieval"]["rrf_k"] == 60 and j["config_hash"]


def test_settings_are_editable_by_default_without_debug_mode(client):
    assert client.get("/api/config").json()["locked"] is False
    r = client.put("/api/config", json={"retrieval": {"top_k_dense": 15}})
    assert r.status_code == 200 and r.json()["settings"]["retrieval"]["top_k_dense"] == 15


def test_settings_can_be_locked_for_shared_deployments(client, monkeypatch):
    monkeypatch.setenv("RAG_LOCK_SETTINGS", "1")
    assert client.get("/api/config").json()["locked"] is True
    assert client.put("/api/config", json={"retrieval": {"top_k_dense": 15}}).status_code == 403
    assert client.post("/api/config/reset").status_code == 403


def test_reset_restores_the_values_the_server_started_with(client):
    before = client.get("/api/config").json()
    client.put("/api/config", json={"retrieval": {"top_k_dense": 12}, "llm": {"temperature": 0.7}, "rerank": {"min_rerank_score": 0.4}})
    changed = client.get("/api/config").json()
    assert changed["config_hash"] != before["config_hash"]
    r = client.post("/api/config/reset")
    assert r.status_code == 200 and r.json()["config_hash"] == before["config_hash"]
    assert r.json()["settings"]["rerank"]["min_rerank_score"] is None and r.json()["settings"]["llm"]["temperature"] == before["settings"]["llm"]["temperature"]


def test_put_config_in_debug_applies_query_time_only(make_pipeline, project_root, monkeypatch):
    monkeypatch.setenv("RAG_DEBUG_UI", "1")
    pipe = make_pipeline()
    with _tc(create_app(pipeline=pipe, root=project_root, rate_limit_per_min=1000)) as c:
        before = c.get("/api/config").json()["config_hash"]
        r = c.put("/api/config", json={"retrieval": {"top_k_dense": 12}, "llm": {"temperature": 0.0}})
        assert r.status_code == 200 and r.json()["settings"]["retrieval"]["top_k_dense"] == 12
        assert r.json()["config_hash"] != before and pipe.settings.retrieval.top_k_dense == 12
        assert c.put("/api/config", json={"chunking": {"child_tokens": 99}}).status_code == 422
        assert c.put("/api/config", json={"llm": {"model": "x/y"}}).status_code == 422
        assert c.put("/api/config", json={"retrieval": {"top_k_dense": -5}}).status_code == 422
        assert pipe.settings.retrieval.top_k_dense == 12 and pipe.settings.chunking.child_tokens == 256


def test_oversized_body_rejected(client):
    r = client.post("/api/ask", content=b'{"question": "' + b"a" * 200_000 + b'"}', headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_overlong_question_is_sse_error(client):
    ev = _events(client.post("/api/ask", json={"question": "warfarin " * 1000}).text)
    assert ev[0][0] == "error" and ev[0][1]["code"] == "invalid_question"


def test_rate_limit_returns_429(make_pipeline, project_root):
    with _tc(create_app(pipeline=make_pipeline(), root=project_root, rate_limit_per_min=3)) as c:
        codes = [c.get("/api/health").status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and 429 in codes[3:]


def test_internal_errors_never_leak_details(project_root):
    class Boom:
        settings = load_settings()
        chunks = {}

        class metrics:
            @staticmethod
            def snapshot():
                return {}

        def answer_stream(self, q):
            raise RuntimeError(f"boom {KEY}")
            yield  # pragma: no cover

    with _tc(create_app(pipeline=Boom(), root=project_root, rate_limit_per_min=1000)) as c:
        r = c.post("/api/ask", json={"question": "hello"})
    assert KEY not in r.text and _events(r.text)[-1][0] == "error"


def test_feedback_persisted_with_pii_scrubbed_and_counted(client):
    r = client.post("/api/feedback", json={"trace_id": "abc123", "rating": "up", "comment": "call me 555-123-4567"})
    assert r.json() == {"ok": True}
    client.post("/api/feedback", json={"trace_id": "def456", "rating": "down", "comment": None})
    assert client.post("/api/feedback", json={"trace_id": "x", "rating": "meh"}).status_code == 422
    lines = (client.root / load_settings().paths.feedback_file).read_text().splitlines()
    assert len(lines) == 2 and "555-123-4567" not in lines[0]
    assert client.get("/api/kpis").json()["live"]["feedback"] == {"up": 1, "down": 1}


def test_kpis_eval_null_then_latest_report(client):
    j = client.get("/api/kpis").json()
    assert j["eval"] is None and {"requests", "latency_ms", "ttft_ms", "abstain_rate", "emergency_count", "feedback", "throughput_qps"} <= set(j["live"])
    d = client.root / load_settings().paths.eval_reports
    d.mkdir(parents=True, exist_ok=True)
    (d / "eval_20250101_000000.json").write_text(json.dumps({
        "ts": "2025-01-01T00:00:00", "systems": {"bm25": {"recall@5": 0.5, "precision@5": 0.2, "mrr": 0.4, "ndcg@5": 0.45, "hit_rate@5": 0.6, "n": 3, "by_category": {}}},
        "wer_by_category": {"exact_keyword": 0.3}}))
    e = client.get("/api/kpis").json()["eval"]
    assert e["ts"] == "2025-01-01T00:00:00" and e["systems"]["bm25"]["recall@5"] == 0.5 and e["wer_by_category"] == {"exact_keyword": 0.3}


def test_ingest_forbidden_unless_debug(client):
    assert client.post("/api/ingest").status_code == 403


def test_static_ui_served_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()
    assert r.headers["x-content-type-options"] == "nosniff" and "default-src 'self'" in r.headers["content-security-policy"]


def test_no_cors_headers_for_foreign_origin(client):
    r = client.options("/api/ask", headers={"origin": "http://evil.example", "access-control-request-method": "POST"})
    assert "access-control-allow-origin" not in r.headers


def test_server_binds_loopback_only():
    import server
    assert server.HOST == "127.0.0.1" and load_settings().server.host == "127.0.0.1"


def test_non_loopback_clients_are_refused(make_pipeline, project_root):
    app = create_app(pipeline=make_pipeline(), root=project_root, rate_limit_per_min=1000)
    with _tc(app, client=("10.0.0.5", 5555)) as c:
        assert c.get("/api/health").status_code == 403
    with _tc(app, client=("127.0.0.1", 5555)) as c:
        assert c.get("/api/health").status_code == 200


def test_foreign_host_header_is_refused_dns_rebinding(client):
    assert client.get("/api/config", headers={"host": "evil.example"}).status_code == 403
    assert client.get("/api/config", headers={"host": "localhost:8000"}).status_code == 200


def test_foreign_origin_refused_on_state_changing_routes(client):
    body = {"trace_id": "abc", "rating": "up"}
    assert client.post("/api/feedback", json=body, headers={"origin": "http://evil.example"}).status_code == 403
    assert client.post("/api/feedback", json=body, headers={"origin": "http://127.0.0.1:8000"}).status_code == 200
    assert client.post("/api/feedback", json=body).status_code == 200


def test_ipv4_mapped_loopback_client_allowed(make_pipeline, project_root):
    app = create_app(pipeline=make_pipeline(), root=project_root, rate_limit_per_min=1000)
    with _tc(app, client=("::ffff:127.0.0.1", 1)) as c:
        assert c.get("/api/health").status_code == 200


def test_malformed_content_length_is_400_and_chunked_is_411(client):
    assert client.post("/api/ask", content=b"{}", headers={"content-length": "abc", "content-type": "application/json"}).status_code == 400
    assert client.post("/api/ask", content=b"{}", headers={"content-length": "-5", "content-type": "application/json"}).status_code == 400
    def body():
        yield b'{"question": "hi"}'
    assert client.post("/api/ask", content=body(), headers={"content-type": "application/json"}).status_code == 411


def test_integer_settings_reject_fractions_and_store_ints(make_pipeline, project_root, monkeypatch):
    monkeypatch.setenv("RAG_DEBUG_UI", "1")
    pipe = make_pipeline()
    with _tc(create_app(pipeline=pipe, root=project_root, rate_limit_per_min=1000)) as c:
        assert c.put("/api/config", json={"rerank": {"candidates": 5.5}}).status_code == 422
        assert c.put("/api/config", json={"retrieval": {"top_k_bm25": 12.5}}).status_code == 422
        assert c.put("/api/config", json={"rerank": {"candidates": 7.0}}).status_code == 200
        assert pipe.settings.rerank.candidates == 7 and isinstance(pipe.settings.rerank.candidates, int)
        assert c.put("/api/config", json={"rerank": {"min_rerank_score": 0.4}}).status_code == 200
        assert c.put("/api/config", json={"rerank": {"min_rerank_score": None}}).status_code == 200
        assert pipe.settings.rerank.min_rerank_score is None


def test_config_exposes_server_defined_editable_fields(client):
    ed = client.get("/api/config").json()["editable"]
    assert ed["rerank.min_rerank_score"]["nullable"] is True and ed["rerank.min_rerank_score"]["type"] == "float"
    assert ed["retrieval.top_k_dense"]["type"] == "int" and ed["retrieval.top_k_dense"]["max"] == 200
    assert "rerank.model" not in ed and "chunking.child_tokens" not in ed


def test_every_editable_setting_explains_itself_with_impact_and_default(client):
    from ragmed.config import load_settings
    j = client.get("/api/config").json()
    start = load_settings()
    assert len(j["editable"]) >= 11
    for path, meta in j["editable"].items():
        group, key = path.split(".")
        assert len(meta["label"]) >= 3, path
        assert len(meta["description"]) >= 40, path          # what it is
        assert len(meta["impact"]) >= 40, path               # what raising / lowering it does
        assert meta["affects"] and set(meta["affects"]) <= {"quality", "speed", "cost", "safety"}, path
        assert meta["default"] == getattr(getattr(start, group), key), path


def test_kpis_include_latest_load_test(client):
    assert client.get("/api/kpis").json()["load_test"] is None
    d = client.root / load_settings().paths.eval_reports
    d.mkdir(parents=True, exist_ok=True)
    (d / "load_20250101_000000.json").write_text(json.dumps({"mode": "retrieval_only", "reranker": "r", "candidates": 15,
        "levels": {"1": {"queries_per_s": 5.0, "ttft_ms": {"p50": 100, "p95": 150}}}}))
    lt = client.get("/api/kpis").json()["load_test"]
    assert lt["mode"] == "retrieval_only" and lt["levels"]["1"]["queries_per_s"] == 5.0


def test_kpis_live_has_time_to_evidence_and_tokens_per_second(client):
    client.post("/api/ask", json={"question": "What are the contraindications of warfarin?"})
    live = client.get("/api/kpis").json()["live"]
    assert live["tte_ms"]["p50"] is not None and "tokens_per_s" in live


def test_server_warms_models_at_startup_and_survives_warmup_failure(make_pipeline, project_root):
    from tests.integration.test_pipeline import CountingReranker
    rr = CountingReranker()
    pipe = make_pipeline(reranker=rr)
    with _tc(create_app(pipeline=pipe, root=project_root, rate_limit_per_min=1000)):
        pass
    assert rr.calls >= 1

    class Broken:
        settings = load_settings(); chunks = {}
        def warm_up(self): raise RuntimeError("model download failed")
        class metrics:
            @staticmethod
            def snapshot(): return {}
    with _tc(create_app(pipeline=Broken(), root=project_root, rate_limit_per_min=1000)) as c:
        assert c.get("/api/health").status_code == 200
