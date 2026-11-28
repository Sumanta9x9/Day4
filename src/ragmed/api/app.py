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


INT_FIELDS = {"top_k_dense", "top_k_bm25", "rrf_k", "max_per_parent", "candidates", "final_top_n",
              "max_evidence_tokens", "max_tokens"}
NULLABLE = {"min_rerank_score"}


def _hostname(value: str) -> str:
    """Hostname from a Host header value ('127.0.0.1:8000', '[::1]:8000', 'localhost')."""
    value = value.strip().lower()
    if value.startswith("["):
        return value[1:value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _editable_view() -> dict:
    return {f"{g}.{k}": {"type": "int" if k in INT_FIELDS else "float", "min": lo, "max": hi, "nullable": k in NULLABLE}
            for g, fields in EDITABLE.items() for k, (lo, hi) in fields.items()}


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


def _config_view(settings: Settings) -> dict:
    return {"debug_ui": _debug(), "config_hash": settings.config_hash(),
            "settings": settings.model_dump(exclude={"paths"}), "editable": _editable_view()}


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
        yield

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
        return _config_view(current_settings())

    @app.put("/api/config")
    def put_config(patch: dict = Body(...)):
        if not _debug():
            raise HTTPException(403, "Config editing is disabled. Start with RAG_DEBUG_UI=1 to enable it.")
        clean = _validate_patch(patch)
        s = current_settings()
        for group, vals in clean.items():
            for k, v in vals.items():
                setattr(getattr(s, group), k, v)
        return _config_view(s)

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
        p = app.state.pipeline
        snap = p.metrics.snapshot() if p is not None else {}
        live = {"requests": snap.get("requests", 0), "latency_ms": snap.get("latency_ms", {"p50": None, "p95": None}),
                "ttft_ms": snap.get("ttft_ms", {"p50": None, "p95": None}), "abstain_rate": snap.get("abstain_rate", 0.0),
                "emergency_count": snap.get("emergency_count", 0), "feedback": feedback_counts(),
                "throughput_qps": snap.get("throughput_qps")}
        return {"eval": ev, "live": live}

    ui = ROOT / "ui"
    if ui.exists():
        app.mount("/", StaticFiles(directory=ui, html=True), name="ui")
    return app
