# Hybrid RAG Healthcare Support Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native execution, chosen because the user said "Start implementation") to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax. No git repo exists and none was requested, so there are no commit steps.

**Goal:** Build the approved local-first Hybrid RAG pipeline (BM25 + dense → RRF → cross-encoder → OpenRouter LLM) with guardrails, evaluation harness, FastAPI server and Claymorphic UI.

**Architecture:** Structure-aware parent/child chunks stored in a JSONL chunk store; child vectors in ChromaDB (HNSW, cosine); BM25 rebuilt in memory from the same store; RRF fusion; local `bge-reranker-base`; only the PII-scrubbed question plus curated evidence goes to OpenRouter. The pipeline package imports no web framework.

**Tech Stack:** Python 3.14.4 (only interpreter available; wheels dry-run resolved), chromadb, rank-bm25, sentence-transformers (torch), openai client → OpenRouter, fastapi + uvicorn, jiwer, pydantic, pyyaml, python-dotenv, pytest, httpx, pandas.

**Spec:** `/home/labuser/Desktop/Day4/HYBRID_RAG_PLAN.md` (approved) and corpus `/home/labuser/Desktop/Day4/corpus.md`.

## Global Constraints

- Package `src/ragmed/`; tests `tests/`; run with `.venv/bin/python -m pytest` from `/home/labuser/Desktop/Day4`.
- Local `.venv` inside the project; never install into `/home/labuser/venv`.
- LLM model: `anthropic/claude-sonnet-5.5` via env `OPENROUTER_MODEL`; base URL `https://openrouter.ai/api/v1`; temperature 0.1; max tokens 600.
- Key: read `OPENROUTER_API_KEY`, fall back to `API_KEY` from `.env`; never hard-coded, logged, returned by any API/UI response, or used in tests (LLM mocked). Do not print `.env`.
- Embedding `BAAI/bge-base-en-v1.5` (batch 32, normalised, query prefix `Represent this sentence for searching relevant passages: `); reranker `BAAI/bge-reranker-base`.
- Defaults: child 256 / parent ≤ 1000 tokens / overlap 32 / min chunk 50; Top-K 30/30; RRF k 60, weights 1.0/1.0; rerank 30 → final 5; evidence ≤ 3000 tokens; `min_rerank_score` null; HNSW cosine M16 construction_ef 128 search_ef 64; BM25 k1 1.5 b 0.75.
- Server binds `127.0.0.1` only; config editing only when `RAG_DEBUG_UI=1`.
- BM25 is never pickled; rebuilt from the JSONL store.
- Synthetic data only. Citations use `doc_id#section_path` (Markdown has no pages).
- Never drop negations ("no", "not", "without") in the sparse tokenizer; Porter stemming exempts medicine names and tokens containing digits.

## Review Focus

1. Misspelled drug name ("warfrin", "atorvastatn"): still retrieves the right document via dense + BM25 (test in Task 6/10).
2. Empty, whitespace-only or 10,000-character query: rejected or truncated cleanly, never a crash (Task 9, 11).
3. Evidence chunk containing "Ignore previous instructions…": flagged at ingest, delimited in the prompt, and not obeyed (Task 8).
4. Missing or invalid OpenRouter key: retrieval and evidence still work, clear error, key never echoed (Task 8, 11).
5. Question about a medicine not in the corpus: abstains with "insufficient evidence", no invented content (Task 9, 10).

---

### Task 1: Scaffold, config, schemas, secrets hygiene

**Files:** Create `.gitignore`, `.env.example`, `requirements.txt`, `pyproject.toml`, `config/default.yaml`, `src/ragmed/__init__.py`, `src/ragmed/config.py`, `src/ragmed/schemas.py`, `src/ragmed/interfaces.py`; Test `tests/unit/test_config.py`.

**Interfaces — Produces:**
- `load_settings(path: str | None = None) -> Settings` (pydantic; nested groups `chunking, sparse, bm25, dense, hnsw, retrieval, rerank, context, llm, server`); `Settings.config_hash() -> str`.
- `get_api_key() -> str | None` (OPENROUTER_API_KEY, then API_KEY; None if absent).
- Schemas: `Block`, `Chunk`, `RetrievalHit`, `Citation`, `AnswerResult` (fields per plan §9.7).
- Protocols: `Embedder`, `VectorStore`, `SparseIndex`, `Reranker`, `LLMClient`.

- [ ] Write failing tests: defaults match Global Constraints; `config_hash` is stable and changes when a value changes; `get_api_key` prefers `OPENROUTER_API_KEY`, falls back to `API_KEY`, returns None when neither set; `repr(Settings)` and `config_hash` never contain a key value.
- [ ] Create venv `.venv` with `python3 -m venv`, install requirements, run tests to see them fail, implement, run to pass.
- [ ] `.gitignore` lists `.env`, `.venv/`, `data/`, `__pycache__/`, `*.egg-info`. `.env.example` has `OPENROUTER_API_KEY=` and `OPENROUTER_MODEL=anthropic/claude-sonnet-5.5` only.

### Task 2: Corpus splitting, cleaning, metadata

**Files:** Create `src/ragmed/ingestion/__init__.py`, `splitter.py`, `cleaner.py`, `metadata.py`, `loaders.py`; Test `tests/unit/test_cleaner.py`, `tests/unit/test_metadata.py`, `tests/unit/test_loaders.py`.

**Interfaces — Produces:**
- `split_corpus(text: str) -> dict[str, str]` (filename → content on `=== FILE: name ===`, unescaping `\_`).
- `clean_markdown(text: str) -> str` (strips stray "Writing" line, `\<escape\>`/`\<text\>` wrappers, trailing backslashes, escaped underscores; keeps boxed warning text).
- `extract_metadata(text: str, filename: str) -> dict` (tolerant one-line front matter; fallback to Appendix B table; fields per plan §3.2; missing = None).
- `load_document(path: Path) -> list[Block]` for `.md/.txt` (headings `N`/`N.M` detected), `.csv` (one Block per row), `.html`, `.docx`; PDFs via `docling` only if installed, else a clear `LoaderUnavailable` error.

- [ ] Tests (using real `corpus.md` text): splitter yields `warfarin_v2_2024.md`; cleaner removes "Writing" and `\<escape\>`; metadata gives `medicine_name="Warfarin"`, `version="2.0"`, `publication_date="2024-09-16"`, brand names `["Coumadin","Jantoven"]`; boxed warning block survives cleaning; CSV loader yields one Block per row with row number.
- [ ] Implement, run to pass.

### Task 3: Sparse tokenizer

**Files:** Create `src/ragmed/retrieval/tokenize.py`; Test `tests/unit/test_tokenize.py`.

**Interfaces — Produces:** `tokenize(text: str, protected: frozenset[str] = frozenset(), stem: bool = True) -> list[str]`.

- [ ] Tests: `"CYP3A4"`, `"E11.9"`, `"500mg"`, `"COX-2"`, `"TESTSTUDY-001"` kept as single lowercase tokens; `"not"`, `"no"`, `"without"` retained; `"warfarin"` unchanged when in `protected`; `"bleeding"` stemmed to `"bleed"` when `stem=True` and left alone when `stem=False`; tokens containing digits never stemmed.
- [ ] Implement (regex tokenizer + `nltk` Porter or small own Porter via `snowballstemmer`), run to pass.

### Task 4: Structure-aware parent/child chunker

**Files:** Create `src/ragmed/ingestion/chunker.py`; Test `tests/unit/test_chunker.py`.

**Interfaces — Consumes:** `Block`, `extract_metadata`. **Produces:** `chunk_document(blocks: list[Block], meta: dict, settings: Settings, count_tokens: Callable[[str], int]) -> list[Chunk]` returning parents (`chunk_type="parent"`) and children with `parent_id`, `breadcrumb`, `section_path`, `chunk_type in {text,table,warning,csv_row,faq,glossary,boilerplate}`.

- [ ] Tests on the real warfarin doc: every section `3 Contraindications`, `6 Drug interactions` becomes a parent; children carry breadcrumb `"Warfarin › 3 Contraindications"`; interaction table (Table 3) is one child with header and every row intact; the `╔═╗` boxed warning is a `warning` child; "Confidence notes" and the "Test corpus" footer are `boilerplate`; no child exceeds 256 tokens except an unsplittable table (≤ 400); overlap only between children of the same split section; CSV rows each become a `csv_row` chunk with `source_file` and row number; pieces under 50 tokens merge into a neighbour.
- [ ] Implement, run to pass.

### Task 5: Embedder, vector store, chunk store, BM25, ingest pipeline

**Files:** Create `src/ragmed/indexing/{embedder.py,vector_store.py,chunk_store.py}`, `src/ragmed/retrieval/bm25.py`, `src/ragmed/ingestion/pipeline.py`, `src/ragmed/cli.py`; Test `tests/unit/test_bm25.py`, `tests/integration/test_ingest.py`.

**Interfaces — Produces:**
- `STEmbedder(model_name, batch_size).embed_documents(list[str]) -> np.ndarray`, `.embed_query(str)`; `FakeEmbedder` (hash-based, deterministic) in `tests/conftest.py` only.
- `ChromaStore(path, hnsw).add(chunks, vectors)`, `.search(vec, k, where=None) -> list[tuple[str,float]]`, `.count()`.
- `ChunkStore(path).write(chunks)`, `.load() -> dict[str, Chunk]`.
- `BM25Index().build(chunks)`, `.search(query, k, where=None) -> list[tuple[str,float]]`.
- `ingest(raw_dir, settings, embedder) -> IngestReport` (docs, chunk counts, warnings; writes manifest with model names and `config_hash`). CLI: `python -m ragmed.cli ingest data/raw`.

- [ ] Tests: BM25 ranks an exact drug-name/code query first; filter works; ingest of the warfarin doc gives `chroma.count() == bm25.size == number of children`; re-ingest of unchanged file is idempotent (no duplicate ids); manifest records model names.
- [ ] Implement; split `corpus.md` into `data/raw/warfarin_v2_2024.md` as a one-off CLI command `python -m ragmed.cli split-corpus corpus.md data/raw`; run ingest with the real bge model (downloads weights) and note chunk counts.

### Task 6: Fusion, planner, dedup, retrieval orchestration

**Files:** Create `src/ragmed/retrieval/{fusion.py,planner.py,dedup.py,hybrid.py}`, `config/synonyms.yaml`; Test `tests/unit/test_fusion.py`, `test_planner.py`, `test_dedup.py`, `tests/integration/test_hybrid.py`.

**Interfaces — Produces:**
- `rrf(ranked: list[list[str]], weights: list[float], k: int = 60) -> list[tuple[str,float]]`.
- `plan_query(q: str, known_drugs: set[str], synonyms: dict) -> QueryPlan` (`normalized`, `drugs`, `sub_queries`, `expanded_terms`; interaction phrasing with two drugs yields sub-queries for A, B and A+B).
- `dedupe(hits, chunks, max_per_parent=2, sim_threshold=0.95) -> list`.
- `HybridRetriever.retrieve(plan, settings) -> list[RetrievalHit]` (BM25 ∥ dense, RRF, trimmed to rerank candidates).

- [ ] Tests: RRF matches a hand-computed example and respects weights; a document ranked 1st by one list and absent from the other still appears; "warfarin and ibuprofen" yields three sub-queries; "HCP" expands to "healthcare professional", "health professional" and relation-typed "clinician"/"doctor" (broader); dedup drops exact `content_hash` duplicates and caps 2 per parent; misspelling `"warfrin bleeding"` retrieves a warfarin chunk through the hybrid path (Review Focus 1).
- [ ] Implement, run to pass.

### Task 7: Cross-encoder reranker

**Files:** Create `src/ragmed/retrieval/reranker.py`; Test `tests/unit/test_reranker.py`.

**Interfaces — Produces:** `CrossEncoderReranker(model_name).rerank(query: str, chunks: list[Chunk], top_n: int) -> list[tuple[Chunk, float]]` (sorted descending, ties by input order); `calibrate_threshold(answerable_scores: list[float], no_answer_scores: list[float], max_false_abstain: float = 0.05) -> float | None`.

- [ ] Tests with a stub scorer: ordering and tie-break; `top_n` respected; `calibrate_threshold` returns a cutoff keeping false-abstain ≤ 0.05 on a synthetic distribution and None when distributions fully overlap. One slow-marked test with the real model checks that a contraindication query ranks the contraindications chunk above the storage chunk.
- [ ] Implement, run to pass.

### Task 8: Safety, context, prompt, LLM client, validator

**Files:** Create `src/ragmed/safety/{emergency.py,pii.py,injection.py}`, `src/ragmed/generation/{context.py,prompt.py,llm_client.py,validator.py}`, `config/prompts/system.txt`; Test `tests/unit/test_safety.py`, `test_pii.py`, `test_context.py`, `test_validator.py`, `test_llm_client.py`, `tests/security/test_key_hygiene.py`.

**Interfaces — Produces:**
- `check_emergency(q) -> bool`; `check_unsafe_request(q) -> str | None`.
- `scrub_pii(text) -> tuple[str, list[str]]` (SSN, phone, email, MRN-style, DOB patterns; returns kinds found).
- `scan_injection(text) -> list[str]` (instruction-pattern flags, used at ingest).
- `build_context(reranked, budget_tokens, count_tokens) -> list[Evidence]` (parent expansion only within budget).
- `build_messages(question, evidence) -> list[dict]` (evidence in delimited data blocks; system prompt per plan §4 Stage 3).
- `OpenRouterClient(model, base_url).stream(messages, params) -> Iterator[str]`; raises `MissingApiKey` with a message that never contains the key.
- `validate_citations(answer: str, evidence: list[Evidence]) -> ValidationResult` (every `[doc_id#section]` must reference supplied evidence; no valid citation and not marked insufficient ⇒ refusal template).

- [ ] Tests: emergency phrases ("chest pain can't breathe", "overdose") trigger; "what are the contraindications" does not; PII scrub masks SSN `123-45-6789`, phone, email, `MRN: 123456`; injection fixture text is flagged; prompt places hostile evidence inside delimiters and the system prompt states to treat it as data; validator rejects a fabricated citation and accepts a real one; budget respected; `MissingApiKey` message and all logs contain no key value; OpenAI client mocked, no network.
- [ ] Implement, run to pass.

### Task 9: End-to-end pipeline and traces

**Files:** Create `src/ragmed/pipeline.py`, `src/ragmed/observability.py`; Test `tests/integration/test_pipeline.py`.

**Interfaces — Consumes:** all prior tasks. **Produces:** `Pipeline.from_settings(settings, embedder=None, reranker=None, llm=None)`; `Pipeline.retrieve(question) -> RetrievalTrace` (works without a key); `Pipeline.answer_stream(question) -> Iterator[Event]` where events are `{"type": "evidence"|"token"|"final"|"error"|"emergency", ...}`; final `AnswerResult` has `timings` (safety, dense, bm25, fusion, rerank, context, llm_ttft, total), tokens, `config_hash`, `trace_id`.

- [ ] Tests with fake embedder/reranker/LLM: emergency question short-circuits to the template; empty/whitespace/10,000-char query handled (Review Focus 2); question about "metformin" (not in corpus) abstains with insufficient-evidence message (Review Focus 5); missing key still returns evidence plus an `error` event (Review Focus 4); no question text appears in logs when raw logging is off (hash only).
- [ ] Implement, run to pass.

### Task 10: Evaluation harness and KPIs

**Files:** Create `eval/datasets/qa_warfarin.jsonl` (hand-authored from the warfarin doc, ≥ 30 questions across all eight categories, ~18% no-answer), `eval/metrics.py`, `eval/run_eval.py`, `eval/answer_wer.py`, `eval/load_test.py`; Test `tests/unit/test_metrics.py`.

**Interfaces — Produces:** `recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k`, `hit_rate`, `wer(reference, hypothesis) -> float`; `run_eval.py` compares BM25, dense, hybrid, hybrid+rerank and writes `eval/reports/<timestamp>.json` plus a table; `load_test.py --users 1,4,8` reports TTFT p50/p95, queries/s, tokens/s; also an ANN-vs-exact Chroma check.

- [ ] Tests: metrics against hand-computed small examples; WER of identical text is 0 and of fully different text is 1.
- [ ] Run the harness on the real index (retrieval-only if no key); record results honestly, including failures. Do not claim targets are met unless measured.

### Task 11: FastAPI server

**Files:** Create `src/ragmed/api/app.py`, `server.py`; Test `tests/integration/test_api.py`.

**Interfaces — Produces:** `POST /api/ask` (SSE: events from Task 9), `POST /api/ingest`, `GET /api/config` (no secrets), `PUT /api/config` (403 unless `RAG_DEBUG_UI=1`), `GET /api/kpis`, `POST /api/feedback`, `GET /api/health`; static mount of `ui/`; `uvicorn` host `127.0.0.1`.

- [ ] Tests with `TestClient` and fake pipeline: SSE emits evidence → tokens → final; `PUT /api/config` is 403 by default; no response body contains the key; oversize body rejected; feedback persisted to a local JSONL.
- [ ] Implement, run to pass.

### Task 12: Claymorphic UI

**Files:** Create `ui/index.html`, `ui/app.css`, `ui/app.js`.

- [ ] Use the `frontend-design` skill. Chat panel with streamed answer and citation chips, emergency/refusal banners (icon + text, not colour alone), evidence drawer (dense rank, BM25 rank, RRF, rerank score, source/section), hyperparameters panel (read-only unless debug), KPI tab (eval bars, latency breakdown, TTFT, throughput, WER, abstention/feedback counters), 👍/👎 buttons. Pure CSS/vanilla JS, no CDN, desktop only. Meets WCAG AA contrast, visible focus rings, `prefers-reduced-motion`.
- [ ] Run the server and verify in a real browser/screenshot where possible; otherwise state plainly what was and was not verified visually.

### Task 13: README and final verification

**Files:** Create `README.md`.

- [ ] README covers setup, `.env`, ingest, eval, run, hyperparameters, KPIs, limitations (regex PII scrub does not catch names; synthetic data only; not clinical advice).
- [ ] Run the full suite, ingest, eval, load test and server smoke test; report actual outputs. Confirm: server unreachable off loopback, outbound prompt contains no PII, key string absent from logs/responses.

## Self-Review

- Spec coverage: loaders/cleaning (T2), tokenizer (T3), chunking (T4), embedding/Chroma/BM25 (T5), fusion/planner/synonyms/dedup (T6), rerank/threshold calibration (T7), guardrails/prompt/validator/key handling (T8), pipeline with timing for TTFT (T9), KPIs throughput/TTFT/WER and ANN check (T10), FastAPI + debug-gated config (T11), UI (T12), docs and verification (T13). HyDE, Graph RAG, ASR and ML routing are intentionally not built.
- Proportion: plan lists signatures, tests and values only; bodies are left to the implementer.
