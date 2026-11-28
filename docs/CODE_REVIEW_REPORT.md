# Code Review Report: ragmed (Hybrid RAG healthcare support agent)

- **Date:** 2026-11-28 (updated after fixes)
- **Scope:** `src/ragmed/`, `server.py`, `eval/`, `ui/` (full current contents; there is no git repo, so this is not a diff review)
- **Method:** automated review at "high" effort, then manual triage: each finding was re-checked against the code, six were reproduced by running them, and every finding was re-graded by the effect on a person using the software.
- **State reviewed:** 162 automated tests pass. None of them exercise the defects below.
- **Not reviewed:** the generation-quality KPIs (the paid OpenRouter evaluation has not been run), the retrieval evaluation (still running at the time of writing), and most UI interactions beyond the sample-question buttons.

## Verdict

**Original verdict: do not ship as is** (1 critical, 4 important, 5 minor). **Update: all 10 findings are fixed** (see Resolution below). No hard-coded secret was found, and the API key never appears in logs, responses or tests. The system is not release-ready for other reasons listed under "Known limitations", mainly reranker latency.

## Resolution

Every finding was fixed test-first: a failing test was written and watched fail, then the fix was made. Suite: **181 passing** (was 162).

| # | Fix | Test that failed first |
|---|---|---|
| 1 | Paragraph parsing always consumes at least one line and stops only at real headings | `test_lines_starting_with_hash_that_are_not_headings_do_not_hang` |
| 2 | Ingest embeds first, then updates the vector index in place (never dropped) and writes the chunk file last; an empty ingest touches nothing | `test_embedder_failure_leaves_existing_index_untouched`, `test_no_valid_files_does_not_wipe_existing_index`, `test_replace_upserts_new_and_removes_stale_without_dropping_collection` |
| 3 | Brand, generic and medicine names map to one canonical drug before counting | `test_brand_and_generic_of_one_drug_are_not_an_interaction` and two more |
| 4 | Token usage is returned per request through a dict the caller passes in; the shared client holds no request state | `test_usage_is_per_call_when_requests_interleave_on_one_client` |
| 5 | `Host` must be 127.0.0.1, localhost or ::1; `Origin` is checked on POST/PUT; IPv4-mapped loopback accepted | `test_foreign_host_header_is_refused_dns_rebinding`, `test_foreign_origin_refused_on_state_changing_routes`, `test_ipv4_mapped_loopback_client_allowed` |
| 6 | Integer settings must be whole numbers and are stored as ints | `test_integer_settings_reject_fractions_and_store_ints` |
| 7 | Malformed or negative `Content-Length` returns 400; chunked bodies return 411 | `test_malformed_content_length_is_400_and_chunked_is_411` |
| 8 | The server sends the list of editable settings (with types and ranges) and the UI uses it; `min_rerank_score` is now editable and clearable, `rerank.model` is read-only | `test_config_exposes_server_defined_editable_fields`; UI checked in headless Chrome |
| 9 | `near_dup_threshold` now drives deduplication (word-overlap similarity, default 0.9) | `test_near_dup_threshold_setting_controls_deduplication` |
| 10 | `ann_check` handles empty input; optional checks cannot lose a run; the report is saved before the paid step; `answer_wer` picks the newest report that has generation results | `tests/unit/test_eval_harness.py` |

Checked on the running server after the fixes: a foreign `Host` header returns 403, a foreign `Origin` returns 403, a bad `Content-Length` returns 400, and config editing is still refused without debug mode. A real question returned a validated answer with real token counts (1645 in / 536 out), which also confirms the per-request usage change works with the real OpenRouter SDK.

### Additional defect found by the evaluation and fixed

The evaluation showed the personal-advice check caught only 1 of 2 test questions. "I missed two doses, should I just take extra tonight to catch up?" was missed because the rule required "should I take" word for word. The rule now tolerates filler words and "take extra" / "double up", with tests for both what must and must not trigger.

## Findings, graded after triage

The automated review labelled nine findings "important" and one "nit". After re-grading by effect, there is 1 critical, 4 important and 5 minor.

| # | Grade | Finding | Location | Verified |
|---|---|---|---|---|
| 1 | **Critical** | Ingestion loops forever on a line that starts with `#` but is not a heading (for example `#1 priority`) | `src/ragmed/ingestion/loaders.py:79` | Reproduced: timed out after 10 s |
| 2 | Important | Ingest overwrites the stored chunks and empties the vector index before the new embeddings exist, so a failure leaves no usable index | `src/ragmed/ingestion/pipeline.py:80-82` | Read in code |
| 3 | Important | A brand name and its generic name in the same question are treated as two drugs, which triggers wrong "interaction" sub-queries | `src/ragmed/retrieval/planner.py:85` | Reproduced |
| 4 | Important | Token usage is stored on one shared client object, so concurrent requests overwrite each other's token counts and cost | `src/ragmed/generation/llm_client.py:43,52` | Read in code |
| 5 | Important | The server checks only the connecting IP and not the `Host` header, so a DNS-rebinding web page could call the local API | `src/ragmed/api/app.py:110` | Reproduced: a request with `Host: evil.example` returned 200 |
| 6 | Minor | Integer settings accept decimals (for example `rerank.candidates = 5.5`) and then break every query until fixed (debug mode only) | `src/ragmed/api/app.py:78` | Reproduced |
| 7 | Minor | A malformed `Content-Length` header returns 500, and the 32 KB body limit does not apply to chunked requests | `src/ragmed/api/app.py:113` | Reproduced (500) |
| 8 | Minor | The Settings tab cannot edit `min_rerank_score` (the calibrated threshold) but offers a text box for `rerank.model`, which the server rejects | `ui/app.js:14,488` | Read in code |
| 9 | Minor | `retrieval.near_dup_threshold` is configurable and editable but never used | `src/ragmed/pipeline.py:117` | Read in code |
| 10 | Minor | `ann_check` crashes when no answerable questions are selected (for example with `--limit`), losing the whole evaluation run | `eval/run_eval.py:130` | Read in code |

The automated review's line numbers were wrong for most findings (it cited `loaders.py:286`, but the file is about 150 lines). The locations above are corrected.

### Why each grade

1. **Critical.** Medical documents often contain lines like `#1`. One such line makes `ragmed.cli ingest` (and the debug Re-ingest button) hang while memory grows. It is silent and needs no unusual input.
2. **Important.** The failure window is real (an out-of-memory error or a model download problem during embedding), and the damage is an empty index plus a running server holding a deleted collection. Recoverable by re-ingesting, but the cause is not obvious to an operator.
3. **Important.** "What is Coumadin (warfarin) used for?" is a natural question. Instead of the question's own topic, retrieval is diluted by bare-drug-name sub-queries.
4. **Important.** It corrupts the required throughput and cost measurements under load (`load_test --users 8 --generate`), and the token counts shown to users.
5. **Important.** It is a cross-site attack on a loopback-only app. It needs a user to visit a hostile page, but the fix is a few lines.
6-10. **Minor.** Debug-only, edge-case, cosmetic or misleading-config issues, with workarounds. The server's loopback check also wrongly refuses IPv4-mapped IPv6 loopback (`::ffff:127.0.0.1`), which is minor.

## Recommended fixes (not applied)

No code was changed in this review. Suggested order:

1. **#1:** always advance the line counter in the paragraph branch of `parse_markdown`, and only stop a paragraph at `#` when the line is a valid heading. Add a regression test with `#1 priority`, `#tag` and seven hashes.
2. **#2:** compute all chunks and embeddings first, then write both stores; do nothing if there are no chunks (ideally build into a temporary collection and swap).
3. **#3:** map brand, generic and medicine names to one canonical drug before counting drugs. Test with the Coumadin/warfarin question.
4. **#4:** return token usage per call (a final usage item or a result object) instead of storing it on the shared client. Test with two interleaved requests.
5. **#5:** reject requests whose `Host` is not `127.0.0.1`, `localhost` or `[::1]` (with the port), and check `Origin` on state-changing routes.
6. **#6, #7, #10:** validate integer fields as integers, parse `Content-Length` defensively (400 on bad input), enforce the body limit while reading, and guard the empty case in `ann_check`.
7. **#8, #9:** have the server tell the UI which settings are editable; either wire `near_dup_threshold` into `dedupe` or remove it.

Each fix should follow a failing test first. The 162 existing tests would not have caught any of these.

## Known limitations outside the review's scope

These came from running the system, not from the review:

- **Latency target is not met.** The reranker takes 14-38 s for 30 candidates on this 4-core CPU (partly inflated by other work running at the same time). The first-token target was p50 under 1.5 s. A smaller reranker (`ms-marco-MiniLM-L-6-v2`) and fewer candidates need to be measured.
- **Answers may be cut off.** One real answer used exactly the 600-token output limit.
- **Reranker scores overlap.** Measured on 29 answerable and 7 unanswerable questions: answerable top scores ranged 0.03 to 0.99 (median 0.86), unanswerable 0.003 to 0.73 (median 0.02). One unanswerable question scored 0.73. The calibration suggests a cutoff of only 0.034, which would reject roughly half of the unanswerable questions at best, so it is **not applied** (`min_rerank_score` stays null). The LLM's own "insufficient evidence" behaviour and the citation check remain the main guards.
- **Draft text is streamed before the citation check.** If validation fails the final event replaces it with a refusal, but the draft is briefly visible.
- **Safety rules are pattern-based.** The emergency and personal-advice checks are regular expressions tuned on a small set of examples; they will miss unusual phrasings. The PII scrub cannot detect names.
- **Retrieval results (29 answerable questions, one document, so wide uncertainty):**

  | System | Recall@5 | MRR | nDCG@5 | Hit@5 |
  |---|---|---|---|---|
  | BM25 | 0.710 | 0.570 | 0.592 | 0.793 |
  | Dense | 0.885 | 0.837 | 0.827 | 0.931 |
  | Hybrid (RRF) | 0.782 | 0.765 | 0.738 | 0.862 |
  | Hybrid + rerank | **0.937** | 0.817 | **0.839** | **0.966** |

  Plain hybrid scored **below dense alone** here. With a single document, every chunk contains "warfarin", which makes keyword matching noisy. Reranking recovers the loss and gives the best recall, but its MRR is slightly below dense (0.817 vs 0.837). The plan's target was "hybrid + rerank at least as good as the best single retriever", which holds for recall and nDCG but not for MRR. The numbers should be re-run on a larger, multi-document corpus before drawing conclusions.
- **Other measured results:** Chroma matched exact search on all queries (overlap 1.0, only 34 vectors); emergency detection recall 1.0 and prompt-injection detection in questions 1.0 on the small test set; reranking took a median of 13.1 s.
- **Not yet measured:** faithfulness, no-answer correctness, cost per query, and throughput. The paid generation evaluation has not been run.
- **Your OpenRouter key was pasted into chat earlier** and should be rotated.
