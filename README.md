# ragmed — Hybrid RAG for healthcare customer support

Grounded, source-cited, **informational** answers over a healthcare knowledge base. It does not diagnose, prescribe or give personal dosing advice, and it is **not a medical device**. Synthetic data only until a clinical/privacy review has been done.

Pipeline: structure-aware parent/child chunks → **BM25 + dense (bge)** → **RRF fusion** → **cross-encoder rerank** → context curation → **OpenRouter LLM** → citation validation. Everything except the final generation call runs locally.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
cp .env.example .env     # then put your key in .env (never commit it)
```

`.env` (git-ignored):

```
OPENROUTER_API_KEY=...            # a legacy variable name API_KEY is also accepted
OPENROUTER_MODEL=anthropic/claude-sonnet-5.5
```

The key is read only from the environment, never logged, never returned by any endpoint, never used by tests (the LLM is mocked). If it is missing, retrieval and evidence still work and the UI shows a clear message.

## Run

```bash
# 1. put documents in data/raw/ (md, txt, csv, html, docx; pdf needs `pip install docling`)
#    a chat-paste with "=== FILE: name ===" delimiters can be split first:
.venv/bin/python -m ragmed.cli split-corpus corpus.md data/raw
# 2. build the indexes (downloads bge-base-en-v1.5 on first run)
.venv/bin/python -m ragmed.cli ingest
# 3. start the UI (binds 127.0.0.1 only)
.venv/bin/python server.py           # http://127.0.0.1:8000
```

`RAG_DEBUG_UI=1 python server.py` enables live editing of query-time settings and the UI "Re-ingest" button. Without it both are disabled (403). Set `RAG_LOG_QUESTIONS=1` only for local debugging: by default logs contain a hash and length of the question, never the text.

## Evaluate

```bash
.venv/bin/python -m eval.run_eval --tag baseline            # retrieval metrics, safety, calibration (no API calls)
.venv/bin/python -m eval.run_eval --generate --judge        # + generation KPIs (calls OpenRouter, costs tokens)
.venv/bin/python -m eval.load_test --users 1,4,8            # throughput + time-to-evidence (add --generate for end-to-end)
.venv/bin/python -m eval.answer_wer                         # WER by category (diagnostic only)
.venv/bin/python -m pytest -m "not slow"                    # unit + integration + security tests
```

Reports go to `eval/reports/` and feed the KPI tab of the UI.

## KPIs

| KPI | How it is measured |
|---|---|
| Throughput | `eval.load_test`: queries/s at 1/4/8 concurrent users; output tokens/s with `--generate` |
| First-token latency | submit → first streamed token (`llm_ttft` in every response; per-stage breakdown in `timings`) |
| Word error rate | `eval.answer_wer`: generated vs reference answer per category. **Diagnostic only**: a correct paraphrase scores badly, so it is not a quality gate |
| Retrieval | Recall@K, Precision@K, MRR, nDCG@5, hit rate for BM25 / dense / hybrid / hybrid+rerank |
| Generation | citation precision, faithfulness (LLM judge), no-answer correctness, tokens, estimated cost |

## Configuration

`config/default.yaml` overrides the defaults in `src/ragmed/config.py`. Every value is a starting hypothesis to tune with the evaluation harness, not an optimum. Each response and report carries a `config_hash` so results are reproducible. `min_rerank_score` is `null` until calibrated from evaluation data (reranker scores are model-specific; 0.5 has no portable meaning).

## Safety and privacy design

- Deterministic emergency check before retrieval/LLM; personal-advice requests are flagged and the model is told not to answer them.
- Question text is PII-scrubbed (regex: SSN, phone, email, MRN, DOB) before logging and before it leaves the machine. **Regex cannot catch names or free-text identifiers**, so this reduces but does not remove PHI risk.
- Retrieved text is treated as untrusted data: escaped inside delimiters, scanned for injection patterns at ingest (flagged, not dropped), and the model is instructed not to follow instructions inside it.
- Every citation in an answer must reference an evidence block that was supplied; otherwise the answer is replaced by a refusal template.
- **Streaming trade-off:** tokens are streamed before the citation check finishes (for first-token latency). If validation fails, the final event replaces the streamed text with the refusal template, so the draft may be briefly visible.
- The server binds to 127.0.0.1, refuses non-loopback clients, has no CORS, rate-limits and size-limits requests. Real PHI would additionally need a HIPAA review (encryption, access control, audit logging, BAA with the model provider).

## Layout

```
config/        default.yaml, synonyms.yaml, prompts/system.txt
src/ragmed/    ingestion/ indexing/ retrieval/ generation/ safety/ api/ pipeline.py cli.py
ui/            index.html app.css app.js   (Claymorphic, no framework, no CDN)
eval/          datasets/ run_eval.py load_test.py answer_wer.py metrics.py reports/
tests/         unit/ integration/ security/
```
