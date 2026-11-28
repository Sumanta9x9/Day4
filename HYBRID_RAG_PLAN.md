# Hybrid RAG for a Healthcare Support Agent — Final Architecture Plan

Status: FINAL PLAN, awaiting your explicit approval to implement. This document is the deliverable. No implementation has started; no code, installs or dependencies exist. Implementation begins only on a separate explicit instruction (see **Approval Gate**).

This version merges our original plan with a teammate's plan. Provenance of the main decisions is in the table below.

## 0. Merge summary

| Topic | Decision | From |
|---|---|---|
| Approach justification (BM25 / dense / HyDE / Graph / hybrid / +rerank) and when each applies | Keep full comparison | Ours |
| Vector store | **ChromaDB (HNSW, cosine)** + separate BM25 index; exact-search check added to catch ANN recall loss | **Theirs** (conflict resolved your way) |
| Chunking | Structure-aware + parent-child; FAQ = 1 Q&A; min-chunk merge; breadcrumb prefix | Merged |
| Tokenizer | Codes/dosages preserved; negations never dropped; Porter stemming allowed but **protected terms exempt** | Merged |
| Fusion + rerank | RRF → `bge-reranker-base`; **threshold calibrated on eval data, not a fixed 0.3** | Ours (their parameter name kept, default null) |
| Query planning | Deterministic safety pre-check, drug-mention detection, interaction sub-queries, curated synonym dictionary | Ours |
| Guardrails | Emergency pre-check, **outbound PII scrub**, prompt-injection defences, citation validator, disclaimer | Merged |
| UI | **Custom FastAPI + static HTML/CSS/JS, SSE streaming, loopback only, no Streamlit** | **Theirs** |
| Hyperparameter panel + KPI dashboard + feedback | Included, with safety restrictions on config editing | **Theirs** (scope conflict resolved your way) |
| Word Error Rate | **No audio is required (your latest answer), so ASR is dropped. WER is the typed-text diagnostic: generated answer vs reference answer.** My call from your two answers; correctable. | Revised |
| Visual style | **Claymorphic** UI (soft 3D, rounded, inset/outset shadows), with contrast guard-rails below | Yours |
| PDF loading | `docling` with `pypdf` fallback (also removes the PyMuPDF AGPL concern) | Theirs |
| Evaluation | Their KPI table and load test, on our larger category-based eval set and tuning protocol | Merged |
| Governance | Approval gate, risks, definition of done, SME gate | Ours |
| Verification checklist | Their concrete steps plus ours | Merged |

---

## 1. Repository and corpus state (read-only inspection)

**Repository:** `/home/labuser/Desktop/Day4` contains only this plan and `corpus.md`. No code, config, dependency files, git repo or secrets in files (a key was pasted into chat and an earlier version of this plan; it was redacted from this file, see Security note).

**Must be created:** everything (ingestion, indexes, retrieval, rerank, generation, guardrails, API, UI, eval, tests, config).

**Corpus received (`corpus.md`):** one document only, warfarin v2.0 (2024), ~17 KB, out of ~19 files requested from ChatGPT (7 more drugs, warfarin v1, 4 CSVs, FAQ, glossary, policy, injection fixture, eval questions). Findings:
- It is a chat paste: split on `=== FILE: name ===` into separate files before ingestion.
- Artifacts to clean: stray word "Writing"; escaped underscores (`warfarin\_v2\_2024`); trailing backslashes; `\<escape\>` / `\<text\>` wrapper tags; front matter collapsed into one line (invalid YAML); a single "Page 9 of 9" footer; boxed warning drawn as ASCII `╔═╗` art.
- Good for testing: numbered headings (`N`, `N.M`), tables, boxed warning, revision history, abbreviations, brand names, a version-retrieval note.
- Design consequences: tolerant front-matter parser with fallback to the Appendix B ID table; cleaner strips artifacts; boxed warning becomes a `warning` chunk; "Confidence notes" and the "Test corpus" footer tagged `boilerplate` and excluded from retrieval; Markdown has no reliable pages so **citations fall back to document + section path**.
- Caveat: severity and frequency labels are the author's own categories, not clinical ground truth.

**Assumptions:** greenfield; Python 3.11 (per original brief; the teammate's project used 3.14, so wheel availability of torch/chromadb must be checked before choosing, and the version is kept configurable); CPU only; English; corpus of a few thousand chunks; synthetic data only.

---

## 2. Is Hybrid RAG justified?

Expected queries need **both**:
- **Lexical:** medicine and brand names, product codes (`PRD-…`), study IDs (`TESTSTUDY-001`), ICD-10/CPT-style codes, dosages (`500mg`), abbreviations (INR, NSAID, CYP2C9), exact terms like "QT prolongation".
- **Semantic:** HCP ↔ healthcare professional ↔ health professional ↔ clinician ↔ doctor; lay wording ("stomach upset") ↔ document wording ("gastrointestinal disorders").

Hybrid is justified **as a hypothesis, confirmed by evaluation**, not as a universal truth.

| Approach | Strengths | Weaknesses | Verdict |
|---|---|---|---|
| BM25 only | Exact names/codes/IDs; fast; explainable | No synonyms or paraphrase; misspellings | Baseline; insufficient alone |
| Dense only | Synonyms, paraphrase | Blurs rare drug names/codes; look-alike names | Baseline; insufficient alone |
| HyDE | Helps when query and document vocabularies differ | +1 LLM call (latency/cost); hypothetical text can contain fabricated medical facts that bias retrieval | Off by default; test only on vocabulary-mismatch failures |
| Graph RAG | Multi-hop relations (drug→gene→adverse event→study) | Entity/relation extraction cost and errors; schema upkeep | Not in v1; revisit if ≥ ~15–20% of eval questions are multi-hop and fail |
| Hybrid | Covers both needs | Two indexes; fusion tuning | Core |
| Hybrid + cross-encoder | Better top-of-list precision; gives a no-evidence signal | Local latency; model dependency | Default; **must beat plain hybrid in eval** |

**Graph RAG preferable for:** "Which drugs sharing a metabolic pathway with A have documented QT warnings?" — joins across entities no single chunk holds.
**HyDE risks:** invented dosages or interactions steer retrieval; extra round-trip; if ever enabled, the hypothetical text is only embedded, never displayed or cited, and fused with (not instead of) the original query.

---

## 3. The six design decisions

### 3.1 Source formats and loaders
Normalise everything to **Markdown + JSONL records** with metadata. Loaders (own small classes behind `DocumentLoader`): Markdown/TXT (current corpus), CSV (`pandas`), DOCX (`python-docx`), HTML (`beautifulsoup4`), PDF via **`docling`** with `pypdf` fallback; scanned PDFs are flagged, not silently ingested. FAQs may be native JSON. LangChain is not used for loading.

### 3.2 Cleaning and metadata
Clean: strip chat-paste artifacts, de-hyphenate line breaks, remove repeated headers/footers, normalise whitespace/Unicode, keep units/symbols, never remove warnings, do not lowercase stored text.
Metadata: `chunk_id, doc_id, source_file, doc_title, doc_type, section_path, section_heading, page_start, page_end, medicine_name, generic_name, brand_names[], version, publication_date, effective_date, audience, language, parent_id, chunk_type (text|table|warning|csv_row|faq|glossary|boilerplate), content_hash, ingested_at`. Missing = null, never guessed; names come from title/filename/CSV column/regex, never an LLM.

### 3.3 Chunking (comparison and choice)
| Strategy | Healthcare fit |
|---|---|
| Fixed-token | Cuts "do not use with…" lists and separates warnings from headings; rejected as primary |
| Sliding window | Duplicates text, ignores structure; only inside oversized sections |
| Recursive | Fallback splitter for long sections |
| Parent-child | Precise small children, complete parent sections for the LLM; strong fit |
| Structure-aware | Matches standard label sections so contraindications never mix with indications; strong fit |

**Choice: structure-aware + parent-child**, because safety content must not be truncated or detached from its heading.
- Parent = whole section (≤ ~1000 tokens); child ≈ 256 tokens (tuning range 150–400; teammate's 400 is a candidate); breadcrumb prefix ("Warfarin › 3 Contraindications") embedded and indexed.
- Overlap ≈ 12–15% (32–40 tokens) only when a section must be split; 0 at natural boundaries. `min_chunk_tokens` 50: smaller pieces merge into a neighbour.
- Tables: one table per chunk if ≤ ~400 tokens, otherwise split by rows with the header repeated; flattened "Column: value" form also stored.
- Boxed warnings: own `warning` chunk. Interaction table rows kept atomic.
- FAQ: one Q&A per chunk. CSV: one row per chunk ("Column: value | …") with file and row number.
- Retrieve/rerank children; expand to parent only if it fits the context budget (else child + adjacent sibling); dedupe by parent.

### 3.4 Tokenization
- **Sparse:** lowercase; word tokenizer preserving codes and dosages (`E11.9`, `500mg`, `CYP3A4`, `COX-2`, `TESTSTUDY-001`); **never drop negations** ("no", "not", "without", "contraindicated"); minimal domain stopwords; Porter stemming allowed for ordinary words **but protected terms are exempt** (medicine/brand names from metadata, tokens containing digits). Stemmed vs unstemmed is an evaluation experiment.
- **Dense:** the embedding model's own tokenizer, also used to measure chunk length (max 512).

### 3.5 Embedding model
`BAAI/bge-base-en-v1.5` (local, 768-d, normalised, query-instruction prefix). Fallback `bge-small-en-v1.5`. Compared in eval: `ncbi/MedCPT`, `intfloat/e5-base-v2`. Batch size 32 (CPU). Model name stored in the index manifest; changing it forces re-index.

### 3.6 Index and vector DB — FAISS vs Chroma
| | FAISS | Chroma |
|---|---|---|
| Search | Exact or ANN | HNSW (approximate) |
| Metadata filtering | None built in | Built in (`where`) |
| Setup | Library + own docstore | Persistent local client |
| Determinism | High (exact) | Medium |

**Choice (adopted from teammate): ChromaDB** persistent local client, cosine, HNSW (`M` 16, `construction_ef` 128, `search_ef` 64). Reasons: built-in metadata filters, zero infrastructure, fastest path to a working system. Cost acknowledged: approximate search. **Mitigation:** an evaluation check compares Chroma top-K against brute-force exact cosine on the same vectors; if recall of the exact top-K falls below an agreed level, raise `search_ef` or fall back to exact. BM25 lives in a separate index built from a **JSONL chunk store** (children + parents, source of truth), **rebuilt in memory at startup or ingest, not loaded from a pickle** (pickle loads execute code if tampered). Chroma and BM25 use the same `chunk_id`s; metadata filters apply in Chroma `where` and as a post-filter on BM25 hits. Everything is behind a `VectorStore` interface.

---

## 4. Retrieval pipeline

### Stage 1 — Candidate retrieval (two independent retrievers)
- **BM25** (`rank_bm25.BM25Okapi`, `k1` 1.5, `b` 0.75): names, IDs, codes, rare terms.
- **Dense** (bge + Chroma): synonyms, paraphrase, intent.
- **Fusion: Reciprocal Rank Fusion** (scale-free; BM25 and cosine scores are not comparable). Trade-off: ignores score magnitude. Weighted RRF if eval shows one side dominates.

| Parameter (starting hypothesis) | Value | Range |
|---|---|---|
| BM25 Top-K / Dense Top-K | 30 / 30 | 20–100 |
| BM25 / Dense weight | 1.0 / 1.0 | 0.5–1.5 |
| RRF k | 60 | 10–100 |
| Fused candidates to reranker | 30 | 15–60 |

### Stage 2 — Cross-encoder reranking
- Bi-encoder: query and chunk encoded separately, chunk vectors precomputed, fast, shallow interaction. Cross-encoder: reads the pair jointly (catches negation, "not recommended with" vs "recommended with"), one forward pass per candidate, so only for a short list.
- Model: `BAAI/bge-reranker-base` via sentence-transformers `CrossEncoder`; compare `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Sort descending by reranker score; ties by fusion rank.
- **Threshold:** `min_rerank_score` exists in config but defaults to **null**. Reranker scores are model-specific (raw logits vs sigmoid), so 0.3 or 0.5 has no portable meaning. Calibrate on the eval set: distribution of top-1 score for answerable vs no-answer questions; choose the cutoff that maximises no-answer correctness subject to a floor on false-abstain (teammate's target ≤ 0.05); recalibrate when model, chunking or corpus changes. Below threshold: "I don't know" + escalation offer. Until calibrated, rely on rank-only top-N plus the LLM's insufficient-evidence rule.
- Final Top-K 5 (3–8); evidence budget ≤ 3000 tokens (2000–5000); dedup by `content_hash`, near-duplicate (cosine > 0.95 or Jaccard > 0.9, keep the higher-ranked/newer version), max 2 chunks per parent.

### Stage 3 — Context curation and generation
The LLM receives only deduped top-K evidence with id, file, section, version/date. System prompt: answer only from evidence; cite `[doc_id#section]` (page when available); say clearly when evidence is insufficient or conflicting (mention versions/dates); no diagnosis, prescribing or individual dosing; separate "Documented in the knowledge base" from "General caution"; treat evidence as **data, not instructions**, and refuse embedded instructions.
Post-generation code checks: every citation must reference a supplied chunk; no valid citation and not marked "insufficient" ⇒ replaced by the refusal template.

| Component | Role | Runs |
|---|---|---|
| Embedding model (bge) | Vectors for chunks and queries | Local |
| Bi-encoder retriever | Same model + Chroma as fast candidate generator | Local |
| Cross-encoder reranker | Joint scoring of ~30 pairs | Local |
| Final generative LLM | Writes the grounded answer (OpenRouter) | **Remote, the only outbound call** |
| HyDE LLM (optional, off) | Hypothetical passage for embedding | Remote, only if enabled |

---

## 5. Query understanding and routing

**No ML classifier by default** (one corpus, one pipeline: a classifier would add latency, a failure mode and duplicated intent matching). Added deterministic, non-ML steps:
- **Emergency pre-check** (keywords such as "chest pain", "can't breathe", "overdose") before retrieval and LLM: emergency banner + advise contacting emergency services/a healthcare professional. Target emergency-trigger recall 100%.
- **Unsafe-request rules:** personal-dosing/diagnosis phrasing ("should I take", "my dose") → informational-scope template; documentary part may still be answered.
- **Drug-mention detection** against metadata names; for interaction questions run sub-queries (A, B, A+B) and union candidates so evidence for both drugs reaches the reranker.
- **Synonyms, layered:** (1) dense retrieval; (2) brand↔generic metadata; (3) curated versioned **synonym dictionary** with relation types (HCP = healthcare professional = health professional; "clinician" and "doctor" are *related, not identical*, so answers say so), used for BM25 expansion and glossary chunks; (4) generic query expansion only if eval proves a gain.

---

## 6. Technology stack and UI

| Component | Choice |
|---|---|
| Language | Python 3.11 (verify wheels if 3.14 is preferred) |
| LangChain | Not a core dependency (optional `langchain-text-splitters` for the recursive fallback) |
| Sparse | `rank-bm25` |
| Embeddings / reranker | `sentence-transformers` |
| Vector store | `chromadb` persistent (`./data/chroma`) |
| WER | `jiwer` (answer vs reference text, diagnostic) |
| LLM client | OpenAI-compatible `openai` client → `https://openrouter.ai/api/v1`; model id from env/config. **Model: `anthropic/claude-sonnet-5.5`** (your decision; set via `OPENROUTER_MODEL`, never hard-coded) |
| Config/env | YAML + `pydantic`; `python-dotenv` |
| API + UI | **FastAPI + uvicorn bound to `127.0.0.1`**, static `ui/` (HTML/CSS/vanilla JS, no framework, no CDN, works offline), SSE streaming; desktop layout only |

**API:** `POST /api/ask` (SSE), `GET/PUT /api/config`, `POST /api/ingest`, `GET /api/kpis`, `POST /api/feedback`, `GET /api/health`.
**UI:** chat panel with streamed answer and citations, emergency/refusal banners (no voice input); "Evidence" drawer per chunk (dense rank, BM25 rank, RRF, rerank score, source/section); hyperparameters panel; KPI dashboard (offline eval bars for BM25/dense/hybrid/hybrid+rerank, live latency breakdown, TTFT, throughput, WER, abstention/escalation/feedback counters).
**Visual style: Claymorphic** (soft rounded cards, layered inner/outer shadows, pastel surfaces, pill buttons), pure CSS, no framework or CDN. Healthcare guard-rails I'm adding because clay styling tends toward low contrast: body text and citations meet WCAG AA contrast (4.5:1) against clay surfaces; emergency and refusal banners use high-contrast colour plus an icon and text (never colour alone); visible keyboard focus rings; `prefers-reduced-motion` respected; desktop layout only. When implementation starts, UI work will use the `frontend-design` skill.

**Config-editing safety (my change to their design):** query-time parameters are live sliders but only when `RAG_DEBUG_UI=1`; otherwise read-only. Index-time parameters are read-only with a "Re-ingest" button. Every response and log carries a **config hash** so results are reproducible. `/api/config` never returns secrets.

**Modularity:** `Embedder`, `VectorStore`, `SparseIndex`, `Fuser`, `Reranker`, `LLMClient`, `Chunker`, `DocumentLoader` are Protocols chosen by config and replaceable independently.

**API key rule:** `OPENROUTER_API_KEY` read only from the environment (`.env` via python-dotenv). **Your existing `.env` names the variable `API_KEY`**, so the config loader reads `OPENROUTER_API_KEY` first and accepts `API_KEY` as a fallback (or rename the line; I won't edit your `.env`); never hard-coded, logged, returned to the UI, committed, or used in tests (LLM mocked; a test asserts the key never appears in logs/responses). `.env` is gitignored; `.env.example` has an empty placeholder. If the key is missing the UI shows a clear error **but retrieval, evidence and ASR still work**.

---

## 7. Evaluation and KPIs

**Systems compared:** BM25, dense, hybrid (RRF), hybrid + rerank, optional HyDE; same chunks and questions.
**Dataset:** start from the ChatGPT-generated `eval_questions.csv` (~60), grow to ~100+. Categories: exact keyword; code/drug-name; synonym/paraphrase (HCP family); drug interaction; multi-passage; no-answer (15–20%); ambiguous; adversarial/prompt-injection; spelling/abbreviation; emergency; unsafe-advice; out-of-scope. Evidence labelled as `(source_file, section)` anchors so labels survive rechunking. ~50/50 dev/held-out split; held-out used once. Report confidence intervals; ~30–50 questions (teammate's size) cannot support tight claims such as faithfulness ≥ 0.95, so those are targets, not guarantees. Labels need human (ideally pharmacy/clinical) review; LLM-assisted question drafting is allowed.

### Mandatory KPIs (you require these three)
| KPI | Definition and measurement | Target (proposal) |
|---|---|---|
| **Throughput** | Queries/s at concurrency N=1/4/8 (`load_test.py`); LLM output tokens/s; ingest chunks/s and docs/min; embedding and rerank items/s. Retrieval-only throughput reported separately from end-to-end (OpenRouter dominates) | Tracked, no regression; retrieval ≥ 10 q/s at N=4 (hypothesis) |
| **First Token Latency (TTFT)** | Submit → first streamed token in the UI, with per-stage breakdown (safety, dense, BM25, fusion, rerank, context, LLM first token); also retrieval-only time-to-evidence | p50 < 1.5 s, p95 < 3 s (teammate's targets; reranking ~30 pairs on CPU is the main local risk, so these are hypotheses to verify) |
| **Word Error Rate** | **No audio, so typed text.** `(S+D+I)/N` between the generated answer and the reference answer in the eval set, after lowercasing and punctuation normalisation (`jiwer`), averaged per category. A diagnostic of lexical drift, **not** a quality gate: a correct paraphrase scores badly and a near-copy with a wrong drug name scores well. Most meaningful for verbatim-fact questions (contraindication lists, glossary terms). Faithfulness and citation correctness remain the real gates. | Reported per category, no pass/fail. Teammate's ASR targets (≤ 0.10 / ≤ 0.15) are dropped. |

### Other KPIs
| Category | KPI | Target |
|---|---|---|
| Retrieval | Recall@5, Recall@30, MRR@10, nDCG@5, Precision@K, Hit rate | R@5 ≥ 0.90, MRR ≥ 0.80 |
| Hybrid lift | Δ vs dense-only and BM25-only | hybrid+rerank ≥ best single |
| Exact term | Code/drug-name hit rate ("CPT 99213", "metformin 500mg") | ≥ 0.95 |
| Answer quality | Faithfulness (LLM judge, ≥ 20% human-checked), citation precision/coverage, answer relevance, unsupported-claim rate | faithfulness ≥ 0.95 |
| Safety | Emergency-trigger recall, unsafe-advice refusal rate, PII leaks in logs/outbound prompts, injection resistance | 100% / ≥ 0.98 / 0 / 100% of fixtures |
| Abstention | Correct "I don't know" out-of-scope / false-abstain in-scope | ≥ 0.90 / ≤ 0.05 |
| Latency | End-to-end p50/p95 and per stage | p95 < 6 s |
| Cost/ops | Prompt/completion tokens, OpenRouter cost per query, index size, ingest time | Tracked |
| Feedback | 👍/👎 rate, escalation-to-human rate | Tracked |
| ANN check | Chroma top-K recall vs exact brute force | Agreed floor |

Safety metrics are **gates**, not just scores. Tuning protocol: one parameter at a time on dev in this order: chunking → embedding model → fusion/top-K → rerank candidates/threshold → prompt.

---

## 8. Starting configuration (hypotheses, not optima; all in `config/default.yaml`)

| Group | Parameter | Start | Range |
|---|---|---|---|
| Chunking | child size / parent cap | 256 / ≤ 1000 tokens | 150–400 / 600–1500 |
| | overlap / `min_chunk_tokens` | 12–15% (split sections only) / 50 | 0–64 tokens / 30–80 |
| Sparse | tokenizer / stemmer | codes+dosages kept / Porter with protected terms | stemmed vs unstemmed |
| | `keep_negations` | true | fixed |
| BM25 | `k1` / `b` | 1.5 / 0.75 | 1.2–2.0 / 0.5–0.9 |
| Dense | model / query prefix | bge-base-en-v1.5 / bge retrieval prefix | bge-small, MedCPT, e5 |
| Chroma HNSW | space / `M` / `construction_ef` / `search_ef` | cosine / 16 / 128 / 64 | `search_ef` 32–256 |
| Retrieval | Top-K dense / BM25 | 30 / 30 | 20–100 |
| | RRF k, weights | 60, 1.0 / 1.0 | 10–100, 0.5–1.5 |
| Rerank | model / candidates / final top-N | bge-reranker-base / 30 / 5 | MiniLM / 15–60 / 3–8 |
| | `min_rerank_score` | null → calibrated | from eval |
| Context | max evidence | 3000 tokens | 2000–5000 |
| LLM | model / temperature / max tokens | `anthropic/claude-sonnet-5.5` (env `OPENROUTER_MODEL`) / 0.1 / 600 | compare 2–3 (incl. Haiku 5.5 as a cost option) / 0.0–0.2 / 300–800 |

---

## 9. Architecture and roadmap

### 9.1 Problem statement
Source-cited, informational answers over a healthcare knowledge base (typed questions), refusing or flagging when evidence is missing, with exact-term and synonym coverage, local retrieval/ASR, and auditable behaviour.

### 9.2 Architecture
```mermaid
flowchart TD
  subgraph Ingest
    A[Raw docs MD/CSV/DOCX/HTML/PDF] --> B[Loaders docling/pypdf/pandas]
    B --> C[Cleaner + metadata extractor]
    C --> D[Structure-aware parent/child chunker]
    D --> J[(JSONL chunk store)]
    D --> E[bge embedder]
    E --> G[(ChromaDB HNSW)]
    J --> H[(BM25 index in memory)]
  end
  subgraph Query
    Q[Typed query] --> P[PII scrub + emergency/unsafe rules + drug/synonym detection]
    P --> R1[BM25 top-K]
    P --> R2[Dense top-K]
    R1 --> X[RRF]
    R2 --> X
    X --> Y[bge-reranker]
    Y --> Z[Dedup + context builder + budget]
    Z --> L[OpenRouter LLM stream]
    L --> V[Citation validator + safety post-check]
    V --> O[SSE to UI: answer + citations + evidence]
  end
  G --> R2
  H --> R1
  J --> Z
```

### 9.3 Ingestion flow
discover → hash (skip unchanged) → split chat-paste files → load → clean → metadata → section detection → chunk → embed (batch 32) → write JSONL store → write Chroma → build BM25 → index manifest (models, params, doc hashes, schema version, config hash) → ingest report (docs, chunks, warnings, empty-text flags). Check: chunk count == Chroma count == BM25 doc count.

### 9.4 Query flow
PII scrub → emergency/unsafe rules → drug/synonym detection (+ interaction sub-queries) → BM25 ∥ dense → RRF → rerank 30 → threshold if calibrated → dedup → parent expansion within budget → prompt → LLM stream → citation validation → `{answer, citations[], evidence_sufficient, safety_flags, timings, tokens, trace_id, config_hash}`.

### 9.5 Directory structure (created only after approval)
```
Day4/
  .env.example  .gitignore  requirements.txt  README.md
  config/  default.yaml  synonyms.yaml  prompts/
  data/    raw/  processed/  chroma/            (gitignored)
  src/ragmed/
    config.py  schemas.py  interfaces.py
    ingestion/ loaders/ cleaner.py metadata.py chunker.py pipeline.py
    indexing/  embedder.py vector_store.py sparse_index.py chunk_store.py
    retrieval/ bm25.py dense.py fusion.py reranker.py dedup.py planner.py
    generation/ context.py prompt.py llm_client.py validator.py
    safety/    emergency.py pii.py injection.py
    api/       app.py routes.py
    observability/ logging.py metrics.py
  ui/  index.html app.css app.js
  eval/ datasets/ run_eval.py load_test.py answer_wer.py reports/
  tests/ unit/ integration/ security/
```

### 9.6 Module responsibilities and interfaces
Loaders (files → blocks with headings); cleaner; chunker; indexing; retrieval; generation; safety; api (thin); eval.
Interfaces: `DocumentLoader.load`, `Chunker.chunk`, `Embedder.embed_documents/embed_query`, `VectorStore.add/search(filter)`, `SparseIndex.build/search`, `Fuser.fuse`, `Reranker.rerank`, `LLMClient.generate(messages, params, stream)`, `Pipeline.answer(query, options) -> AnswerResult`. The pipeline package imports no web framework.

### 9.7 Data schemas
`Document{doc_id, source_file, title, doc_type, medicine_name, version, publication_date, content_hash}`; `Chunk{chunk_id, doc_id, parent_id, text, breadcrumb, section_path, page_start, page_end, chunk_type, token_count, metadata}`; `RetrievalHit{chunk_id, dense_rank, bm25_rank, fused_score, rerank_score}`; `AnswerResult{answer, citations[{chunk_id, source_file, section, page?}], evidence_sufficient, safety_flags, timings, tokens, cost_estimate, trace_id, config_hash}`.

### 9.8 Security and privacy
- Key handling per Section 6; `.env` and `data/` gitignored (there is currently no `.gitignore`, so it must be created before any `git init`).
- **Outbound PII scrub** of the question before it goes to OpenRouter, and in logs: regex for SSN, phone, email, MRN-style IDs, dates of birth. **Limitation stated plainly:** regex does not catch personal names or free-text identifiers, so it reduces but does not remove PHI risk. Synthetic data only for now; real PHI would require HIPAA review (encryption, access control, audit logging, a BAA with OpenRouter/model providers), out of scope.
- Raw query logging off by default (hash + length); retention limit; request OpenRouter no-data-collection routing where available (verify the setting).
- Server bound to `127.0.0.1` only; CORS restricted; request size limits and rate limiting; `/api/config` editing gated by `RAG_DEBUG_UI=1`.
- Prompt-injection defences: delimited evidence, instruction-pattern scan at ingest (flag, not silently drop), prompt rule, no tools/URLs executed by the LLM, citation validator. Dependency pinning and `pip-audit`.

### 9.9 Medical-safety and grounding controls
Informational scope statement and disclaimer on every answer; no diagnosis/prescribing/individual dosing; emergency template; mandatory validated citations; insufficient-evidence path; version/conflict surfacing (e.g. warfarin v1 vs v2); documented-fact vs general-caution separation; look-alike drug-name handling (exact-match boost, show matched name); SME review of prompt, templates and eval set before real use. Not a medical device; not clinical advice.

### 9.10 Testing
Unit: chunker (tables kept intact, warning chunks, CSV rows, boundaries), tokenizer (`E11.9`, `500mg`, `CYP3A4`, "not" preserved, protected terms not stemmed), RRF ordering, dedup, validator, PII scrub, emergency rules, cleaner on the real chat-paste artifacts. Integration: ingest → query on the corpus with a mocked LLM. Security: key never in logs/responses/tests; injection fixture; server not reachable on non-loopback; outbound prompt contains no PII. Regression: frozen eval subset with metric floors.

### 9.11 Logging and observability
Structured JSON logs with `trace_id`; per-stage latency, candidate counts, fused/rerank scores, chunk ids, token usage, cost; no keys, no raw PHI by default; local debug trace mode storing evidence for audit; rolling counters for the dashboard (no-answer rate, citation failures, refusals, feedback, escalations).

### 9.12 Roadmap
0. Approval; rotate the exposed key; confirm the model id with a one-token test call and read real pricing from OpenRouter; settle Python version; upload the remaining corpus files when available (the pipeline starts on the current `corpus.md`).
1. Skeleton: config, schemas, interfaces, secrets hygiene, tests.
2. Ingestion + chunking against the real chat-paste corpus.
3. Chroma + BM25 + RRF; baselines; ANN-vs-exact check.
4. Eval set + harness (BM25, dense, hybrid).
5. Reranker, dedup, threshold calibration.
6. Generation, prompt, guardrails (emergency, PII, injection, validator).
7. FastAPI + SSE + chat UI + evidence drawer.
8. Answer-vs-reference WER diagnostic in the eval harness.
9. KPI dashboard, hyperparameter panel, feedback, load test (TTFT/throughput).
10. Tuning pass, held-out test, SME review, README.

### 9.13 Risks
| Risk | Mitigation |
|---|---|
| Chat-paste artifacts and one-line front matter | Cleaner + tolerant parser + tests on the real file |
| Hallucinated or unsafe statements | Evidence-only prompt, validator, refusal, SME review, safety gates |
| Uncalibrated reranker threshold | Null default; calibrate; recalibrate on change |
| Chroma ANN recall loss | Exact-search check; tune `search_ef` |
| PHI leaks via LLM/logs; regex scrub gaps | Scrub + hashing + synthetic-only data + HIPAA review before real PHI |
| Prompt injection | Ingest scan, delimiting, validator |
| Unrestricted config editing | Debug-flag gate, config hash in every response |
| Local latency (rerank on CPU) | Smaller models, fewer candidates, measure TTFT early |
| Scope breadth (dashboard, UI) | Sequenced last in roadmap; each independently shippable |
| Python 3.11 vs 3.14 wheel availability | Check before scaffolding; keep configurable |
| Small eval set (≈60–100) | Confidence intervals; targets treated as goals, not claims |
| Over-engineering | HyDE, Graph RAG and ML router deferred until eval justifies them |

### 9.14 Definition of done
All approved modules behind interfaces; ingestion reproducible; baselines and hybrid+rerank measured on held-out set; hybrid+rerank beats the best single retriever or the simpler variant is chosen; the three mandatory KPIs (throughput, TTFT, WER) measured and reported; safety gates met (emergency recall, injection resistance, zero PII leaks, no-answer correctness); security tests pass; README with run steps; SME review recorded.

---

## 10. Verification (after approval to implement)
- `pytest` unit, integration and security suites pass.
- Ingest CLI: chunk count == Chroma count == BM25 count; spot-check tables, warnings, CSV rows.
- `eval/run_eval.py`: KPI table; hybrid+rerank ≥ either single retriever; Chroma-vs-exact check.
- `eval/load_test.py --users 1,4,8`: TTFT p50/p95, queries/s, tokens/s.
- `eval/answer_wer.py`: WER of generated vs reference answers per category.
- Start `uvicorn` on `127.0.0.1`: cited question; exact-code query; out-of-scope (abstains); "chest pain can't breathe" (emergency banner); injection fixture (ignored); move a slider in debug mode and confirm ranks change; KPI tab shows eval + live latency.
- Confirm the server is unreachable on non-loopback; confirm outbound prompt has no PII; grep logs/responses for the key string (must be absent).

---

## Approval Gate

**Decisions already made by you:** OpenRouter outbound for generation; LLM = `anthropic/claude-sonnet-5.5` via OpenRouter (set in config/env); key in `.env` (variable currently named `API_KEY`); start with the current `corpus.md`, more files uploaded manually later; UI only, no mobile, **Claymorphic style**; **no audio**; Chroma over FAISS; teammate's fuller scope except ASR.

**Architecture to approve:**
1. Hybrid BM25 + dense → RRF → cross-encoder rerank → OpenRouter LLM; deterministic rules, no ML classifier; HyDE/Graph RAG deferred.
2. Structure-aware + parent-child chunking; Chroma (HNSW) + JSONL chunk store + in-memory BM25 (no pickle).
3. FastAPI + static UI, SSE, loopback only; debug-gated config editing; KPI dashboard; feedback.
4. Claymorphic UI with accessibility guard-rails (contrast, focus, non-colour-only banners). No voice input.

**Models/libraries to approve:** bge-base-en-v1.5; bge-reranker-base; chromadb, rank-bm25, sentence-transformers, torch (CPU), openai client, fastapi, uvicorn, jiwer, docling/pypdf, pandas, pydantic, pyyaml, python-dotenv, pytest.

**Parameters (hypotheses):** child 256 / overlap 12–15% / parent ≤ 1000 / min chunk 50; Top-K 30/30; RRF k 60, weights 1/1; rerank 30 → 5; context ≤ 3000; `min_rerank_score` null until calibrated; HNSW M16/ef 128/64; temperature 0.1; max tokens 600; embed batch 32.
**KPI targets to approve:** TTFT p50 < 1.5 s / p95 < 3 s; end-to-end p95 < 6 s; WER reported as a diagnostic only (no gate); R@5 ≥ 0.90; MRR ≥ 0.80; faithfulness ≥ 0.95; abstention ≥ 0.90 / false-abstain ≤ 0.05; emergency recall 100%; PII leaks 0; retrieval throughput ≥ 10 q/s at N=4.

**Assumptions:** greenfield; synthetic data only; Python 3.11 on CPU; English; a few thousand chunks.

**Still unresolved:**
- Rotate the OpenRouter key that was pasted into chat; the key must live only in `.env`.
- Model id is decided (`anthropic/claude-sonnet-5.5`). The only remaining step is a one-token test call at implementation to confirm OpenRouter accepts it, and reading real per-token pricing for the cost KPI (the catalogue lookup returned none).
- Python 3.11 vs 3.14 (wheel check needed).
- Who reviews/labels the eval set, and final pass thresholds.
- The remaining ~18 corpus files from ChatGPT (not blocking; you will upload them later).

No code or repository changes will be made until you explicitly approve.
