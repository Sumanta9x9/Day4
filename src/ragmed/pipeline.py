"""End-to-end pipeline. Imports no web framework."""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator

from .concurrency import GatedEmbedder, GatedReranker, InferenceGate
from .config import ROOT, Settings, load_settings
from .generation.context import build_context
from .generation.llm_client import LLMError, MissingApiKey
from .generation.prompt import build_messages
from .generation.validator import REFUSAL_TEMPLATE, validate_citations
from .indexing.chunk_store import ChunkStore
from .indexing.vector_store import ChromaStore
from .ingestion.pipeline import indexable
from .observability import Metrics, fingerprint, log_trace
from .retrieval.bm25 import BM25Index
from .retrieval.dedup import dedupe
from .retrieval.hybrid import HybridRetriever
from .retrieval.planner import QueryPlan, known_drug_aliases, load_synonyms, plan_query
from .safety.emergency import check_emergency, check_unsafe_request
from .safety.pii import scrub_pii
from .schemas import Chunk, Citation, Evidence, RetrievalHit

EMERGENCY_TEMPLATE = (
    "This may be a medical emergency. This service cannot help with emergencies. Call your local emergency "
    "number (for example 911 or 112) or go to the nearest emergency department now. If you are thinking about "
    "harming yourself, contact a crisis line or emergency services immediately.")
UNSAFE_NOTE = ("The user asked for personal medical advice (for example dosing, diagnosis or a prescription). "
               "Do not provide it; follow rule 4 and answer only with documented general information.")


class IndexNotBuilt(RuntimeError):
    pass


@dataclass
class RetrievalTrace:
    question: str
    plan: QueryPlan
    hits: list[RetrievalHit] = field(default_factory=list)
    reranked: list[tuple[Chunk, float]] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    abstain: str | None = None  # None | "abstain_no_evidence" | "abstain_low_score"

    def items(self) -> list[dict]:
        hit = {h.chunk_id: h for h in self.hits}
        score = {c.chunk_id: s for c, s in self.reranked}
        out = []
        for e in self.evidence:
            h = hit.get(e.chunk_id)
            out.append({"chunk_id": e.chunk_id, "doc_id": e.doc_id, "source_file": e.source_file,
                        "section": e.section_path, "text": e.text,
                        "dense_rank": h.dense_rank if h else None, "bm25_rank": h.bm25_rank if h else None,
                        "fused_score": h.fused_score if h else None, "rerank_score": score.get(e.chunk_id)})
        return out


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


class Pipeline:
    def __init__(self, settings: Settings, chunks: dict[str, Chunk], retriever: HybridRetriever, reranker, llm,
                 count_tokens: Callable[[str], int], synonyms: list[dict], known_drugs: dict[str, str]):
        self.settings, self.chunks, self.retriever = settings, chunks, retriever
        self.reranker, self.llm, self.count = reranker, llm, count_tokens
        self.synonyms, self.known_drugs = synonyms, known_drugs
        self.metrics = Metrics()
        self._cache: OrderedDict[tuple, RetrievalTrace] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.cache_size = 256

    @classmethod
    def from_settings(cls, settings: Settings | None = None, embedder=None, reranker=None, llm=None,
                      root: Path | None = None, count_tokens: Callable[[str], int] | None = None) -> "Pipeline":
        s = settings or load_settings()
        root = Path(root) if root else ROOT
        chunks = ChunkStore(root / s.paths.chunks_file).load()
        if not chunks:
            raise IndexNotBuilt("No index found. Run: python -m ragmed.cli ingest")
        if embedder is None:
            from .indexing.embedder import STEmbedder
            embedder = STEmbedder(s.dense.model, s.dense.batch_size, s.dense.query_instruction)
        if reranker is None:
            from .retrieval.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker(s.rerank.model)
        if llm is None:
            from .generation.llm_client import OpenRouterClient
            llm = OpenRouterClient(s.llm.model, s.llm.base_url)
        count = count_tokens or getattr(embedder, "count_tokens", None) or (lambda t: len(t.split()))
        if s.server.inference_concurrency > 0:
            gate = InferenceGate(s.server.inference_concurrency)
            embedder, reranker = GatedEmbedder(embedder, gate), GatedReranker(reranker, gate)
        bm25 = BM25Index(s.bm25)
        bm25.build(indexable(list(chunks.values())))
        store = ChromaStore(root / s.paths.chroma_dir, s.hnsw)
        retriever = HybridRetriever(s, chunks, store, bm25, embedder)
        return cls(s, chunks, retriever, reranker, llm, count, load_synonyms(s.paths.synonyms),
                   known_drug_aliases(list(chunks.values())))

    # ---- retrieval only (works without an LLM key) ----
    def warm_up(self) -> None:
        """Load models and prime caches so the first real request does not pay the cold start."""
        self.retrieve("warm up")

    def retrieve(self, question: str, mode: str = "hybrid") -> RetrievalTrace:
        key = (" ".join(question.split()), self.settings.config_hash(), mode)
        if self.cache_size <= 0:
            return self._retrieve_uncached(question, mode)
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
        if hit is not None:
            return replace(hit, timings={k: 0.0 for k in hit.timings}, cache_hit=True)
        trace = self._retrieve_uncached(question, mode)
        if self.cache_size <= 0:
            return trace
        with self._cache_lock:
            self._cache[key] = trace
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return trace

    def _retrieve_uncached(self, question: str, mode: str) -> RetrievalTrace:
        s = self.settings
        plan = plan_query(question, self.known_drugs, self.synonyms)
        trace = RetrievalTrace(question=question, plan=plan)
        trace.hits, rt = self.retriever.retrieve(plan, mode=mode)
        trace.timings.update(rt)
        cands = [self.chunks[h.chunk_id] for h in trace.hits if h.chunk_id in self.chunks]
        t = time.perf_counter()
        trace.reranked = self.reranker.rerank(plan.dense_text, cands, top_n=len(cands)) if cands else []
        trace.timings["rerank_ms"] = _ms(t)
        if not trace.reranked:
            trace.abstain = "abstain_no_evidence"
            return trace
        floor = s.rerank.min_rerank_score
        if floor is not None and trace.reranked[0][1] < floor:
            trace.abstain = "abstain_low_score"
        t = time.perf_counter()
        top = dedupe(trace.reranked, max_per_parent=s.retrieval.max_per_parent,
                     jaccard=s.retrieval.near_dup_threshold)[: s.rerank.final_top_n]
        trace.evidence = build_context(top, self.chunks, s.context.max_evidence_tokens, self.count)
        trace.timings["context_ms"] = _ms(t)
        return trace

    # ---- full answer as an event stream ----
    def answer_stream(self, question: str) -> Iterator[dict]:
        s = self.settings
        t0 = time.perf_counter()
        trace_id = uuid.uuid4().hex[:12]
        qhash, qlen = fingerprint(question)
        flags: list[str] = []
        timings: dict[str, float] = {}
        state = {"outcome": "error", "ttft": None, "abstain": False, "emergency": False, "n_hits": 0,
                 "chunk_ids": [], "usage": (None, None), "tte": None, "tps": None}

        def final(answer, sufficient=True, citations=None):
            timings["total"] = _ms(t0)
            return {"type": "final", "answer": answer, "citations": citations or [], "evidence_sufficient": sufficient,
                    "safety_flags": flags, "timings": timings, "prompt_tokens": state["usage"][0],
                    "completion_tokens": state["usage"][1], "tokens_per_s": state["tps"], "trace_id": trace_id,
                    "config_hash": s.config_hash()}

        try:
            q = question.strip()
            if not q or len(question) > s.server.max_question_chars:
                msg = ("Please enter a question." if not q else
                       f"Question is too long (limit {s.server.max_question_chars} characters).")
                state["outcome"] = "error:invalid_question"
                yield {"type": "error", "code": "invalid_question", "message": msg}
                return

            ts = time.perf_counter()
            scrubbed, kinds = scrub_pii(q)
            flags += [f"pii_scrubbed:{k}" for k in kinds]
            if check_emergency(scrubbed):
                flags.append("emergency")
                timings["safety"] = _ms(ts)
                state.update(outcome="emergency", emergency=True)
                yield {"type": "emergency", "message": EMERGENCY_TEMPLATE}
                yield final(EMERGENCY_TEMPLATE)
                return
            unsafe = check_unsafe_request(scrubbed)
            notes = []
            if unsafe:
                flags.append(f"unsafe_request:{unsafe}")
                notes.append(UNSAFE_NOTE)
            timings["safety"] = _ms(ts)

            trace = self.retrieve(scrubbed)
            timings.update({"dense": trace.timings.get("dense_ms", 0.0), "bm25": trace.timings.get("bm25_ms", 0.0),
                            "fusion": trace.timings.get("fusion_ms", 0.0), "rerank": trace.timings.get("rerank_ms", 0.0),
                            "context": trace.timings.get("context_ms", 0.0)})
            state["n_hits"], state["chunk_ids"] = len(trace.hits), [e.chunk_id for e in trace.evidence]
            if trace.cache_hit:
                flags.append("retrieval_cache_hit")
            timings["evidence"] = state["tte"] = _ms(t0)  # time-to-evidence: when the UI can show passages
            yield {"type": "evidence", "items": trace.items()}

            if trace.abstain:
                flags.append(trace.abstain)
                state.update(outcome="abstain", abstain=True)
                yield final(REFUSAL_TEMPLATE, sufficient=False)
                return

            buf: list[str] = []
            usage: dict = {}  # per-request: the shared client must not hold request state
            try:
                for tok in self.llm.stream(build_messages(scrubbed, trace.evidence, notes=notes),
                                           temperature=s.llm.temperature, max_tokens=s.llm.max_tokens, usage=usage):
                    if state["ttft"] is None:
                        state["ttft"] = _ms(t0)
                        timings["llm_ttft"] = state["ttft"]
                    buf.append(tok)
                    yield {"type": "token", "text": tok}
            except MissingApiKey as e:
                state["outcome"] = "error:missing_api_key"
                yield {"type": "error", "code": "missing_api_key", "message": str(e)}
                return
            except LLMError as e:
                state["outcome"] = "error:llm_error"
                yield {"type": "error", "code": "llm_error", "message": str(e)}
                return

            state["usage"] = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
            gen_s = (_ms(t0) - (state["ttft"] or 0.0)) / 1000
            if state["usage"][1] and state["ttft"] is not None and gen_s > 0:
                state["tps"] = round(state["usage"][1] / gen_s, 1)
            if usage.get("finish_reason") == "length":
                flags.append("truncated")  # hit max_tokens: tell the user instead of hiding it
            answer = "".join(buf)
            v = validate_citations(answer, trace.evidence)
            if not v.ok:
                flags.append("citation_validation_failed")
                state.update(outcome="abstain", abstain=True)
                yield final(REFUSAL_TEMPLATE, sufficient=False)
                return
            cites = [Citation(chunk_id=e.chunk_id, doc_id=e.doc_id, source_file=e.source_file,
                              section=e.section_path).model_dump() for e in v.cited]
            state.update(outcome="answered", abstain=v.insufficient)
            yield final(answer, sufficient=not v.insufficient, citations=cites)
        finally:
            total = _ms(t0)
            self.metrics.record(total, state["ttft"], state["abstain"], state["emergency"],
                                tte_ms=state["tte"], tokens_per_s=state["tps"])
            log_trace({"trace_id": trace_id, "question_hash": qhash, "question_len": qlen, "outcome": state["outcome"],
                       "flags": flags, "n_hits": state["n_hits"], "chunk_ids": state["chunk_ids"],
                       "timings": {**timings, "total": total}, "prompt_tokens": state["usage"][0],
                       "completion_tokens": state["usage"][1], "config_hash": s.config_hash()}, question=question)
