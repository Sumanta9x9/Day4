"""Local FastAPI app: SSE answers, debug-gated config editing, KPIs, feedback.
Loopback-only (server binds 127.0.0.1 and non-loopback clients are refused)."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import ROOT, Settings, get_api_key, load_settings
from ..pipeline import IndexNotBuilt, Pipeline
from ..safety.pii import scrub_pii

log = logging.getLogger("ragmed.api")
MAX_BODY_BYTES = 32_768
LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost", "testclient"}
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}  # Host/Origin allowlist (blocks DNS rebinding)
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")

# Query-time settings editable in debug mode, with allowed ranges. Index-time params are never editable.
EDITABLE: dict[str, dict[str, tuple]] = {
    "retrieval": {"top_k_dense": (1, 200), "top_k_bm25": (1, 200), "rrf_k": (1, 1000), "weight_dense": (0, 10),
                  "weight_bm25": (0, 10), "max_per_parent": (1, 10), "near_dup_threshold": (0, 1)},
    "rerank": {"candidates": (1, 100), "final_top_n": (1, 20), "min_rerank_score": (0, 1)},
    "context": {"max_evidence_tokens": (200, 8000)},
    "llm": {"temperature": (0, 1), "max_tokens": (50, 2000)},
}


# Plain-language help shown next to each setting in the UI: (label, what it is, what changing it does, what it affects).
META: dict[str, tuple[str, str, str, list[str]]] = {
    "retrieval.top_k_dense": (
        "Meaning-search depth",
        "How many passages the meaning-based (embedding) search returns before the two searches are merged.",
        "Higher: more chances to find reworded matches, a little more noise and work. Lower: faster, but a relevant passage ranked low can be missed. Little effect while the knowledge base has only a few dozen passages.",
        ["quality", "speed"]),
    "retrieval.top_k_bm25": (
        "Keyword-search depth",
        "How many passages the exact-word (BM25) search returns before the two searches are merged.",
        "Higher: catches more exact drug names and codes, but adds loosely related passages. Lower: faster and cleaner, but rarer exact matches can be missed.",
        ["quality", "speed"]),
    "retrieval.rrf_k": (
        "Merge smoothing (RRF k)",
        "A constant in the formula that merges the rankings from the two searches.",
        "Lower: the top-ranked passages of each search dominate. Higher: a flatter, more even blend. Values from 10 to 100 made no reliable difference on the golden set, so leave this unless you are experimenting.",
        ["quality"]),
    "retrieval.weight_dense": (
        "Meaning-search weight",
        "How much the meaning-based search counts when the two searches are merged.",
        "Higher: favours reworded questions and synonyms (for example 'allergic' finding 'hypersensitivity'). Lower: leans on exact words, which suits drug names and codes but misses rephrased questions.",
        ["quality"]),
    "retrieval.weight_bm25": (
        "Keyword-search weight",
        "How much the exact-word search counts when the two searches are merged.",
        "Higher: favours exact names, codes and abbreviations, but common words add noise (on the one-document test set it scored below meaning-search alone). Lower: relies more on meaning, with a risk of confusing look-alike drug names.",
        ["quality", "safety"]),
    "retrieval.max_per_parent": (
        "Max passages per section",
        "How many passages from the same document section may reach the answer.",
        "Higher: more depth from one section, but less variety. Lower: spreads evidence across sections, but may cut a long list in half.",
        ["quality"]),
    "retrieval.near_dup_threshold": (
        "Near-duplicate cut-off",
        "Word overlap above which two passages count as copies, so only one is kept (the newer version is preferred).",
        "Lower: removes more near-copies, but can merge passages from different document versions that differ in one important detail. Higher: keeps more copies, which use up room in the answer.",
        ["quality", "safety"]),
    "rerank.candidates": (
        "Passages re-scored",
        "How many of the merged results the reranker re-scores one by one.",
        "Higher: better chance the best passage is found, but reranking time grows with the number of passages. In testing, 15 matched 30, 10 lost some recall, and 5 was clearly worse.",
        ["quality", "speed"]),
    "rerank.final_top_n": (
        "Passages sent to the model",
        "How many top passages are put in front of the language model.",
        "Higher: more context for multi-part answers, but a longer prompt (slower first token, higher cost) and more room for distraction. Lower: faster and more focused, but a second supporting section may be left out.",
        ["quality", "speed", "cost"]),
    "rerank.min_rerank_score": (
        "Refuse-below score (empty = off)",
        "If the best passage scores below this, the system answers 'insufficient evidence' without calling the model.",
        "Higher: more refusals, which guards against unsupported answers but also refuses answerable questions. Empty: no score-based refusal. Scores depend on the reranker model and are not calibrated yet, so a value like 0.5 has no portable meaning.",
        ["safety", "quality", "cost"]),
    "context.max_evidence_tokens": (
        "Evidence budget (tokens)",
        "The maximum size of the evidence text placed in the prompt.",
        "Higher: whole sections can pass through, but the prompt gets longer (slower first token, higher cost). Lower: shorter prompts, but long sections are replaced by smaller pieces or cut.",
        ["quality", "speed", "cost"]),
    "llm.temperature": (
        "Answer randomness",
        "How varied the model's wording is.",
        "Keep it low for grounded answers. Higher: more varied wording and a higher risk of straying from the evidence. 0 gives the most repeatable answers.",
        ["safety", "quality"]),
    "llm.max_tokens": (
        "Answer length limit (tokens)",
        "The maximum length of the generated answer.",
        "Lower: shorter and cheaper answers that may be cut off (the UI then shows 'Answer may be cut off'). Higher: room for long lists; cost rises only if the model actually writes more.",
        ["cost", "quality"]),
}

INT_FIELDS = {"top_k_dense", "top_k_bm25", "rrf_k", "max_per_parent", "candidates", "final_top_n",
              "max_evidence_tokens", "max_tokens"}
NULLABLE = {"min_rerank_score"}


def _hostname(value: str) -> str:
    """Hostname from a Host header value ('127.0.0.1:8000', '[::1]:8000', 'localhost')."""
    value = value.strip().lower()
    if value.startswith("["):
        return value[1:value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _locked() -> bool:
    return os.environ.get("RAG_LOCK_SETTINGS") == "1"


def _snapshot(settings: Settings) -> dict[str, object]:
    return {f"{g}.{k}": getattr(getattr(settings, g), k) for g, fields in EDITABLE.items() for k in fields}


def _editable_view(startup: dict) -> dict:
    out = {}
    for g, fields in EDITABLE.items():
        for k, (lo, hi) in fields.items():
            path = f"{g}.{k}"
            label, description, impact, affects = META[path]
            out[path] = {"type": "int" if k in INT_FIELDS else "float", "min": lo, "max": hi, "nullable": k in NULLABLE,
                         "label": label, "description": description, "impact": impact, "affects": affects,
                         "default": startup.get(path)}
    return out


class AskRequest(BaseModel):
    question: str


class FeedbackRequest(BaseModel):
    trace_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)


def _debug() -> bool:
    return os.environ.get("RAG_DEBUG_UI") == "1"


def _sse(event: dict) -> str:
    payload = {k: v for k, v in event.items() if k != "type"}
    return f"event: {event['type']}\ndata: {json.dumps(payload)}\n\n"


def _config_view(settings: Settings, startup: dict) -> dict:
    return {"debug_ui": _debug(), "locked": _locked(), "config_hash": settings.config_hash(),
            "settings": settings.model_dump(exclude={"paths"}), "editable": _editable_view(startup)}


def _validate_patch(patch: dict) -> dict[str, dict]:
    if not isinstance(patch, dict) or not patch:
        raise HTTPException(422, "Body must be a non-empty JSON object.")
    clean: dict[str, dict] = {}
    for group, vals in patch.items():
        if group not in EDITABLE or not isinstance(vals, dict):
            raise HTTPException(422, f"'{group}' is not an editable settings group.")
        for k, v in vals.items():
            if k not in EDITABLE[group]:
                raise HTTPException(422, f"{group}.{k} is not editable (index-time or protected).")
            lo, hi = EDITABLE[group][k]
            if v is None and k == "min_rerank_score":
                clean.setdefault(group, {})[k] = None
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise HTTPException(422, f"{group}.{k} must be a number between {lo} and {hi}.")
            if k in INT_FIELDS:
                if isinstance(v, float) and not v.is_integer():
                    raise HTTPException(422, f"{group}.{k} must be a whole number.")
                v = int(v)
            if not (lo <= v <= hi):
                raise HTTPException(422, f"{group}.{k} must be a number between {lo} and {hi}.")
            clean.setdefault(group, {})[k] = v
    return clean


def create_app(pipeline=None, settings: Settings | None = None, root: Path | None = None,
               rate_limit_per_min: int = 60, ingest_fn=None) -> FastAPI:
    root = Path(root) if root else ROOT
    base_settings = settings or (pipeline.settings if pipeline is not None else load_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            try:
                app.state.pipeline = Pipeline.from_settings(base_settings, root=root)
            except IndexNotBuilt:
                log.warning("index not built; /api/ask returns 503 until ingest is run")
        warm = getattr(app.state.pipeline, "warm_up", None)
        if warm:
            try:
                warm()  # first user must not pay model load / cold caches
            except Exception as exc:
                log.warning("warm-up failed: %s", type(exc).__name__)
        yield

    startup_values = _snapshot(base_settings)  # what "Reset to defaults" restores

    app = FastAPI(title="ragmed", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.pipeline = pipeline
    hits: dict[str, deque] = defaultdict(deque)
    lock = threading.Lock()

    def current_settings() -> Settings:
        p = app.state.pipeline
        return p.settings if p is not None else base_settings

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.client.host if request.client else ""
        if host not in LOOPBACK:
            return JSONResponse({"detail": "loopback only"}, status_code=403)
        if _hostname(request.headers.get("host", "")) not in ALLOWED_HOSTS:
            return JSONResponse({"detail": "host not allowed"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and request.method not in ("GET", "HEAD", "OPTIONS") \
                and (urlsplit(origin).hostname or "").lower() not in ALLOWED_HOSTS:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        if request.url.path.startswith("/api/"):
            declared = request.headers.get("content-length")
            if declared is not None:
                try:
                    size = int(declared)
                except ValueError:
                    size = -1
                if size < 0:
                    return JSONResponse({"detail": "invalid content-length"}, status_code=400)
                if size > MAX_BODY_BYTES:
                    return JSONResponse({"detail": "request too large"}, status_code=413)
            elif request.method in ("POST", "PUT", "PATCH") and "chunked" in request.headers.get("transfer-encoding", "").lower():
                return JSONResponse({"detail": "content-length required"}, status_code=411)
            now = time.time()
            with lock:
                q = hits[host]
                while q and q[0] < now - 60:
                    q.popleft()
                if len(q) >= rate_limit_per_min:
                    return JSONResponse({"detail": "rate_limited"}, status_code=429)
                q.append(now)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = CSP
        response.headers["Cache-Control"] = response.headers.get("Cache-Control", "no-store")
        return response

    @app.get("/api/health")
    def health():
        p = app.state.pipeline
        return {"status": "ok" if p is not None else "no_index", "index_chunks": len(p.chunks) if p is not None else 0,
                "llm_configured": bool(get_api_key())}

    @app.post("/api/ask")
    def ask(req: AskRequest):
        p = app.state.pipeline
        if p is None:
            raise HTTPException(503, "Index not built. Run: python -m ragmed.cli ingest")

        def gen():
            try:
                for event in p.answer_stream(req.question):
                    yield _sse(event)
            except Exception as exc:  # never forward exception text (could contain secrets)
                log.warning("ask failed: %s", type(exc).__name__)
                yield _sse({"type": "error", "code": "llm_error",
                            "message": "Internal error while answering. Please try again."})
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/config")
    def get_config():
        return _config_view(current_settings(), startup_values)

    @app.put("/api/config")
    def put_config(patch: dict = Body(...)):
        if _locked():
            raise HTTPException(403, "Settings are locked on this server (RAG_LOCK_SETTINGS=1).")
        clean = _validate_patch(patch)
        s = current_settings()
        for group, vals in clean.items():
            for k, v in vals.items():
                setattr(getattr(s, group), k, v)
        return _config_view(s, startup_values)

    @app.post("/api/config/reset")
    def reset_config():
        if _locked():
            raise HTTPException(403, "Settings are locked on this server (RAG_LOCK_SETTINGS=1).")
        s = current_settings()
        for path, value in startup_values.items():
            group, key = path.split(".")
            setattr(getattr(s, group), key, value)
        return _config_view(s, startup_values)

    @app.post("/api/ingest")
    def reingest():
        if not _debug():
            raise HTTPException(403, "Re-ingest from the UI is disabled. Use the CLI or set RAG_DEBUG_UI=1.")
        if ingest_fn is not None:
            return ingest_fn(current_settings())
        from ..ingestion.pipeline import ingest
        from ..safety.injection import scan_injection

        old = app.state.pipeline
        s = current_settings()
        emb = old.retriever.embedder if old is not None else None
        if emb is None:
            from ..indexing.embedder import STEmbedder
            emb = STEmbedder(s.dense.model, s.dense.batch_size, s.dense.query_instruction)
        rep = ingest(root / s.paths.raw_dir, s, emb, root=root, scan=scan_injection)
        app.state.pipeline = Pipeline.from_settings(
            s, embedder=emb, reranker=getattr(old, "reranker", None), llm=getattr(old, "llm", None), root=root)
        return {"documents": rep.documents, "chunks": rep.chunks, "indexed": rep.indexed, "warnings": rep.warnings}

    def feedback_path() -> Path:
        return root / current_settings().paths.feedback_file

    def feedback_counts() -> dict:
        counts = {"up": 0, "down": 0}
        fp = feedback_path()
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                try:
                    counts[json.loads(line)["rating"]] += 1
                except (ValueError, KeyError):
                    continue
        return counts

    @app.post("/api/feedback")
    def feedback(fb: FeedbackRequest):
        comment = scrub_pii(fb.comment)[0] if fb.comment else None
        fp = feedback_path()
        fp.parent.mkdir(parents=True, exist_ok=True)
        with lock, fp.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "trace_id": fb.trace_id,
                                "rating": fb.rating, "comment": comment}) + "\n")
        return {"ok": True}

    @app.get("/api/kpis")
    def kpis():
        reports = sorted((root / current_settings().paths.eval_reports).glob("eval_*.json"))
        ev = None
        if reports:
            r = json.loads(reports[-1].read_text(encoding="utf-8"))
            keep = ("recall@1", "recall@5", "recall@30", "precision@5", "mrr", "ndcg@5", "hit_rate@5", "n")
            ev = {"ts": r.get("ts"), "reranker": r.get("reranker"), "rerank_candidates": r.get("rerank_candidates"),
                  "systems": {n: {k: m.get(k) for k in keep} for n, m in r.get("systems", {}).items()},
                  "wer_by_category": r.get("wer_by_category") or (r.get("generation") or {}).get("wer_by_category") or {}}
        loads = sorted((root / current_settings().paths.eval_reports).glob("load_*.json"))
        load_test = json.loads(loads[-1].read_text(encoding="utf-8")) if loads else None
        p = app.state.pipeline
        snap = p.metrics.snapshot() if p is not None else {}
        live = {"requests": snap.get("requests", 0), "latency_ms": snap.get("latency_ms", {"p50": None, "p95": None}),
                "ttft_ms": snap.get("ttft_ms", {"p50": None, "p95": None}),
                "tte_ms": snap.get("tte_ms", {"p50": None, "p95": None}), "tokens_per_s": snap.get("tokens_per_s"),
                "abstain_rate": snap.get("abstain_rate", 0.0),
                "emergency_count": snap.get("emergency_count", 0), "feedback": feedback_counts(),
                "throughput_qps": snap.get("throughput_qps")}
        return {"eval": ev, "live": live, "load_test": load_test}

    ui = ROOT / "ui"
    if ui.exists():
        app.mount("/", StaticFiles(directory=ui, html=True), name="ui")
    return app
