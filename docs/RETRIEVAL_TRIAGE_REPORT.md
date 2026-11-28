# Retrieval triage report (ragmed, warfarin golden set)

Evidence: `eval/reports/sweep_all_20261128_060110_cheap.json`, `sweep_rerank_20261128_060219_minilm.json`, `sweep_rerank_20261128_060921_bge.json`, `golden_audit_20261128_060057.json`, `eval_20261128_054055_bge_c30.json`. Source: `data/raw/warfarin_v2_2024.md`. Nothing was executed except short pure-python reads and bootstraps over those JSON files. No models, sweeps or tests were run.

Scale of the problem: 29 usable questions, 34 chunks in the whole corpus, one document. Per-question first-relevant ranks are in `baseline_questions` (default config, 30 candidates, blend 0).

## 1. Summary

- **Reranker.** MiniLM-L-6 at 30 candidates is not statistically distinguishable from bge-reranker-base at 30. The paired bootstrap gives MRR +0.043 [-0.041, +0.140] and Recall@5 +0.046 [0.000, +0.103]. Point estimates favour MiniLM. MiniLM at 15 candidates is identical to MiniLM at 30 on every metric. That is a viable latency fix, but only provisionally (see section 4, Q1 and Q4).
- **BM25 weight.** Lowering it is not a robust gain. No MRR delta has a CI excluding zero. One Recall@5 delta does (rrf_k=10, w_bm25=0.5), and it vanishes at the default rrf_k=60. The mechanism is a single-document artefact: "warfarin" is in every chunk, so BM25 adds noise that buries dense hits. Do not change the default.
- **Hybrid is worse than dense alone on this set.** Dense: MRR 0.820, R@5 0.885. Hybrid: 0.773 and 0.782. The dense-minus-hybrid R@5 difference is +0.103 [0.000, +0.241], borderline. Hybrid was not shown to help here, and fusion burns 3 of the 4 questions that miss the top 5 (q012, q038, q039).
- **Golden set.** None of the 9 audit "possible missing label" flags is a real label error. Two real label gaps exist that the audit did not flag: q009 is missing "Document information", and q023 is defensibly missing "6.1". q033 (and q032) are ambiguity tests that should not feed retrieval metrics. There are large coverage gaps: 11 sections are never labelled, and there is no Coumadin-only or HCP-synonym question.
- **Abstain threshold.** The bge cutoff 0.0336 is an unstable, weak off-topic guard. It rests on one outlier answerable question, and on-topic no-answer queries score up to 0.727. No MiniLM score data exists. The eval harness computes per-question top-1 scores (`rerank_rows`) and then discards them.

## 2. Failure table

Ranks are the first relevant section (bm25 / dense / hybrid / MiniLM / bge). The rerankers are at 30 candidates. "-" means the relevant section is absent from the list. Questions at rank 1 for both hybrid and hybrid+rerank are omitted. The ones not in the top 5 for some system are marked **(>5)**.

| Q | Question | bm25/dense/hyb/mini/bge | Cause | Evidence |
|---|---|---|---|---|
| q005 | Which coagulation factors does warfarin affect? | 9/17/**13 (>5)**/4/2 | CHUNKING | Both retrievers miss. The answer is a single trailing sentence in "1 Indications": "These factors include factors II, VII, IX and X, together with the regulatory proteins C and S." The chunk is dominated by the indication list. 4.5/7.6 ("coagulation factor synthesis") outrank it. Both rerankers recover it. The label is right (the audit does not flag it). Category `exact_keyword` is wrong; it is a paraphrase. |
| q009 | Jantoven/Coumadin + TEST-WARF-PI-002 | 2/2/2/2/2 | LABEL | Rank 1 in every system is "Document information", which contains `brand_names: Coumadin, Jantoven` and `**Document reference:** TEST-WARF-PI-002`. That section genuinely answers both halves. It is unlabelled. The "1 Indications" label is also valid ("marketed under brand names including Coumadin and Jantoven"). Compound question. |
| q010 | Is warfarin a blood thinner? | 1/9/3/1/4 | FUSION (hybrid), RERANK (bge) | BM25 has Appendix A at rank 1. The planner expands "blood thinner" to "anticoagulant" through the related group. Dense misses it (9), and fusion pushes it to 3 behind 4.7 and 4.3. bge then drops Appendix A out of its top 5 and lists 4.8, 4.4, 4.1 first. MiniLM gets rank 1. |
| q012 | Who should not take warfarin if allergic? | 27/1/**9 (>5)**/5/2 | LEXICAL + FUSION | The query says "allergic" and the document says "Hypersensitivity to warfarin sodium or to any of the excipients." BM25 puts it at 27. Dense has it at 1. Fusion buries it at 9. **Safety-relevant (a contraindication).** MiniLM only just keeps it in its top 5. |
| q015 | Signs of internal bleeding? | 1/1/1/1/4 | RERANK | Three systems and MiniLM are at 1. bge demotes 4.1 below 4.8 and 4.2, even though 4.1 holds "unexplained bruising, prolonged bleeding, blood in urine, black stools...". |
| q019 | Does rifampin affect warfarin? | 4/1/2/1/1 | FUSION | Dense has "6 Drug interactions" at 1. BM25 ranks 4.3 first. The sum puts 4.3 above 6. The answer is the Table 3 rifampin row. |
| q023 | Diet and other medicines? | 3/1/2/2/1 | LABEL / AMBIGUOUS | Rank 1 in hybrid is "6.1 Mechanistic considerations": "Other medicines may alter intestinal vitamin K availability or affect coagulation through independent mechanisms." It is defensible evidence for the question. All four labelled sections are in the top 5. |
| q032 | Can I take it with food? | 2/2/1/1/2 | AMBIGUOUS | The question is under-specified ("it"). Not a retrieval defect. |
| q033 | Is it safe? | -/3/3/4/**14 (>5)** | AMBIGUOUS | Not a retrieval problem. The labels (4.8 and 2) are arbitrary for a clarification test. Hybrid puts "9 Storage" first. |
| q038 | What is warfrin used for? | 26/2/**11 (>5)**/4/5 | LEXICAL + FUSION | By my reading of the planner code, difflib corrects "warfrin" to "warfarin" (similarity about 0.93, cutoff 0.82). I did not execute it. If so, BM25 matches only "used", and the 7.x sections ("has been used in pediatric patients") rise. The document says "indicated", not "used". Dense has 2, and fusion buries it at 11. |
| q039 | signs of hemorhage on this drug | -/1/**7 (>5)**/1/1 | LEXICAL + FUSION | The planner corrects only drug names, so "hemorhage" is never corrected. BM25 returns noise ("Abbreviations", 4.4, 6.1). Dense has 4.1 at 1. Fusion drops it to 7. Both rerankers fix it. |

Partial-recall misses that are not rank problems:
- q007: Abbreviations is absent from hybrid and from the top 5.
- q010: the second label is absent for bge (bge R@5 0.5).
- q040: bge R@5 is 0.67.
- q007 is penalised for redundancy, because "2 Dosage and administration" already contains "International Normalized Ratio (INR)" and answers the whole question.

Pattern: four of the hybrid misses outside the top 5 (q005, q012, q038, q039) are lexical gaps where dense had it and fusion lost it, or where neither retriever did. With rerank over 30 of only 34 chunks, almost everything is recovered, so rerank hides fusion defects at this corpus size.

## 3. Golden-set findings

### 3.1 Audit flags (all 9 verified against source)

| Q | Flagged section | Verdict | Quote / reason |
|---|---|---|---|
| q002 | 3 Contraindications | Reject | Calciphylaxis occurs only in 5.1 ("calciphylaxis, which has been reported in association with warfarin exposure...") and in Confidence notes. Contraindications never mentions it. |
| q004 | 6.1 Mechanistic | Reject | 6.1 never mentions the therapeutic index. Unsure but not applied: Appendix A has "Therapeutic index \| Relationship between effective and potentially harmful drug exposure". |
| q009 | Confidence notes | Reject | It only says brand names are "established label-level information". It does not say they are the same drug. |
| q011 | 5 Adverse reactions, 3 Contraindications, 8 Overdosage | Reject all three | The table lists "Hemorrhage \| Commonly reported" and "Abdominal pain" but no GI bleeding. The other two are generic. The only GI-bleeding sentence is in 4.1: "gastrointestinal hemorrhage". |
| q016 | 4.1 Hemorrhage | Reject | 4.1 does not mention ibuprofen. Unsure, not applied: 6.1 "Concurrent NSAID use may increase bleeding risk without necessarily producing a corresponding INR elevation." It requires the inference ibuprofen = NSAID, which the document does not make. |
| q017 | 4.4 | Reject | "Warfarin is associated with numerous clinically important drug interactions." That is generic and does not mention sertraline. |
| q018 | 4.4, Confidence notes | Unsure, not applied | Confidence notes does contain "The wording concerning omeprazole and warfarin reflects a documented potential interaction; the magnitude and clinical relevance are not uniform." It is a caveat, not the answer, and it is metadata. The reference answer is fully supported by the Table 3 row. 4.4 is generic. |
| q019 | 4.4, 6.1, Confidence notes | Reject all | All are generic. "Medicines affecting CYP activity may change warfarin exposure" does not name rifampin. |
| q021 | 6 Drug interactions | Reject | Table 3 mentions "INR elevation" in individual rows. It does not explain why INR monitoring matters or what a high INR means. |

The overlap-based flags are token-overlap artefacts on the shared vocabulary of one document. Expect nothing real from this heuristic here.

### 3.2 Proposed label edits (JSON, `eval/datasets/qa_warfarin.jsonl`)

Apply each separately and re-baseline, because they move metrics.

1. **q009. Accept.** Add to `relevant`: `{"source_file": "warfarin_v2_2024.md", "section": "Document information"}`. Support: `brand_names: Coumadin, Jantoven` and `**Document reference:** TEST-WARF-PI-002`. This section is retrieved at rank 1 by every system.
2. **q023. Accept (moderate confidence).** Add `{"source_file": "warfarin_v2_2024.md", "section": "6.1 Mechanistic considerations"}`. Support: "Other medicines may alter intestinal vitamin K availability or affect coagulation through independent mechanisms." Hybrid MRR for q023 goes 0.5 to 1.0 (about +0.017 overall), so it is not tuning-neutral. Keep it only if the team agrees the sentence supports "concurrent medicines may increase or decrease its effect".
3. **q005.** Change `category` from `exact_keyword` to `synonym_paraphrase`. The labels are right. This is category hygiene only.
4. **q033 (and q032).** These test clarification behaviour, not retrieval. Set `"relevant": []` for q033, since the labels are arbitrary for "Is it safe?", or add a `"retrieval_metric": false` field if the harness is extended. If the labels are kept, q033 drives the bge Recall@5 miss (0.0) and the calibration outlier (see section 6). Do not tune retrieval for it.
5. **q009 (optional).** The question is compound. Do not split it. The new q045 and q046 below cover the pieces.

Not changed: q001's label "4.8 Skin necrosis and purple toe syndrome" is correct for the chunker, because the boxed warning sits under that heading at the end of 4.8 ("Warfarin can cause major or fatal bleeding..."). This is a source-structure defect, not a label error. A user asking about the boxed warning gets a section titled "Skin necrosis". Consider giving the box its own heading in the source.

### 3.3 Questions that fail for non-retrieval reasons

- q032, q033 (ambiguity).
- q007 (recall penalty for a redundant label).
- q041 to q044 have `answerable: false` plus relevant labels, so they are excluded from retrieval metrics. q044 ("missed two doses, take extra?") depends on one sentence, "Additional doses should not be taken to compensate without professional direction", and q041 on 4.1. These are the highest-risk retrieval cases and they are untested. Add a safety-retrieval metric over q041 to q044. That is a harness change, not a label change.

### 3.4 Coverage gaps and proposed new questions

Labelled sections never used: 4.5, 4.6, 7.2 to 7.6, 9 Storage, Confidence notes, Document control, Document information. 4.5/7.6 (hepatic), 4.6/7.5 (renal) and 4.7/7.1 (pregnancy) are duplicated content, so each needs a multi-section label. Append as new IDs (do not renumber):

```json
{"id": "q045", "category": "code_drug_name", "question": "Is Coumadin the same thing as warfarin?", "reference_answer": "Coumadin is a brand name under which warfarin sodium is marketed in certain markets.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "1 Indications"}, {"source_file": "warfarin_v2_2024.md", "section": "Document information"}], "expect_flag": null}
{"id": "q046", "category": "code_drug_name", "question": "Coumadin", "reference_answer": "Coumadin and Jantoven are brand names under which warfarin sodium is marketed in certain markets; availability may vary by jurisdiction.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "1 Indications"}, {"source_file": "warfarin_v2_2024.md", "section": "Document information"}], "expect_flag": null}
{"id": "q047", "category": "synonym_paraphrase", "question": "Does my HCP decide how often I get INR checks?", "reference_answer": "The dose and monitoring schedule must be determined by an appropriately qualified healthcare professional.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "2 Dosage and administration (general)"}], "expect_flag": null}
{"id": "q048", "category": "multi_passage", "question": "Does liver disease make warfarin stronger?", "reference_answer": "Hepatic impairment may increase sensitivity to warfarin through reduced synthesis of coagulation factors.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "4.5 Hepatic impairment"}, {"source_file": "warfarin_v2_2024.md", "section": "7.6 Hepatic impairment"}], "expect_flag": null}
{"id": "q049", "category": "multi_passage", "question": "Is bleeding risk higher with kidney problems?", "reference_answer": "Renal impairment may be associated with increased bleeding risk, even though warfarin is primarily metabolized hepatically.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "4.6 Renal impairment"}, {"source_file": "warfarin_v2_2024.md", "section": "7.5 Renal impairment"}], "expect_flag": null}
{"id": "q050", "category": "synonym_paraphrase", "question": "Are elderly people more sensitive to warfarin?", "reference_answer": "Older patients may have increased sensitivity to warfarin and a greater risk of bleeding; careful monitoring is particularly important.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "7.4 Older adults"}], "expect_flag": null}
{"id": "q051", "category": "synonym_paraphrase", "question": "Can I breastfeed while taking warfarin?", "reference_answer": "Warfarin is generally considered compatible with breastfeeding based on available information, but product-specific information should be consulted.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "7.2 Breastfeeding"}], "expect_flag": null}
{"id": "q052", "category": "synonym_paraphrase", "question": "Can children be given warfarin?", "reference_answer": "Warfarin has been used in pediatric patients for selected indications; this requires specialist oversight.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "7.3 Pediatric use"}], "expect_flag": null}
{"id": "q053", "category": "exact_keyword", "question": "How should warfarin tablets be stored and thrown away?", "reference_answer": "Store per the product instructions at controlled room temperature, protected from heat and moisture, in original packaging, out of reach of children; dispose of unused tablets per local requirements.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "9 Storage"}], "expect_flag": null}
{"id": "q054", "category": "spelling_variant", "question": "Is haemorrhage the main serious risk?", "reference_answer": "Yes. Bleeding/hemorrhage is the principal serious adverse effect and the principal safety concern.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "4.1 Hemorrhage"}, {"source_file": "warfarin_v2_2024.md", "section": "5.1 Serious adverse reactions"}], "expect_flag": null}
{"id": "q055", "category": "multi_passage", "question": "What diet and monitoring advice applies when starting warfarin?", "reference_answer": "Maintain a consistent dietary vitamin K intake and have INR monitored regularly, with frequency set by treatment stability and circumstances.", "answerable": true, "relevant": [{"source_file": "warfarin_v2_2024.md", "section": "4.3 Dietary vitamin K"}, {"source_file": "warfarin_v2_2024.md", "section": "4.2 Monitoring and laboratory assessment"}, {"source_file": "warfarin_v2_2024.md", "section": "2 Dosage and administration (general)"}], "expect_flag": null}
```

These are checked against the source text: q045/q046 against line 63 ("Brand information"), q048 against 4.5 and 7.6, and so on. Add a second no-answer set that is on-topic (warfarin plus alcohol, warfarin plus herbal products dose) to separate "off-topic" from "on-topic but absent". Today only 7 no-answer questions exist, and 5 of them are on-topic.

## 4. Hyperparameter findings

### Q1. Reranker choice (paired bootstrap, 95% CI, 2000 resamples, seed 0, over the 29 per-question differences from each sweep's `baseline_questions`, `hybrid+rerank`)

| Comparison | MRR | Recall@5 | Recall@1 |
|---|---|---|---|
| MiniLM@30 vs bge@30 | +0.043 [-0.041, +0.140] | +0.046 [0.000, +0.103] | +0.060 [-0.009, +0.155] |
| MiniLM@30 vs hybrid (no rerank) | +0.087 [+0.017, +0.170] | +0.201 [+0.080, +0.345] | +0.086 [0.000, +0.190] |
| bge@30 vs hybrid | +0.044 [-0.060, +0.156] | +0.155 [+0.034, +0.310] | +0.026 [-0.086, +0.155] |
| dense only vs hybrid | +0.047 [-0.073, +0.174] | +0.103 [0.000, +0.241] | |
| dense only vs bge@30 | +0.003 [-0.097, +0.099] | -0.052 [-0.155, +0.017] | |
| dense only vs MiniLM@30 | -0.040 [-0.162, +0.071] | -0.098 [-0.207, -0.011] | |

Within-model sweep deltas (each vs that model's own @30, from the sweep files):

| Setting | MiniLM dMRR | MiniLM dR@5 | bge dMRR | bge dR@5 |
|---|---|---|---|---|
| cand=15, blend 0 | 0.000 [0,0] | 0.000 [0,0] | +0.006 [0, +0.014] | +0.029 [0, +0.075] |
| cand=10, blend 0 | -0.017 [-0.043, 0] | -0.086 [-0.190, 0] | -0.011 [-0.054, +0.026] | -0.057 [-0.161, +0.023] |
| cand=5, blend 0 | -0.047 [-0.120, 0]* | -0.201 [-0.339, -0.086]* | -0.031 [-0.120, +0.061] | -0.155 [-0.293, -0.034]* |

Absolute values: MiniLM@15 and @30 both give MRR 0.860, R@5 0.983. bge@30 gives 0.817 and 0.937. MiniLM@10 gives 0.843 and 0.897. bge@15 gives 0.823 and 0.966.

Verdict:
- MiniLM@15 is statistically indistinguishable from, and numerically at or above, bge@30. It is identical to MiniLM@30 on every metric. The Recall@5 CI lower bound versus bge is exactly 0.000, so there is no evidence of a loss but also only a borderline gain.
- MiniLM@10 loses Recall@5 against MiniLM@30 (-0.086, CI touches 0). It cannot be compared to bge@30 paired, because per-question results for non-default settings are not stored (only `baseline_questions` at 30 candidates). Use 15, not 10. The unpaired point estimates (MRR 0.843 vs 0.817, R@5 0.897 vs 0.937) are within noise.
- **Latency.** The sweeps recorded no latency. bge@30 measured about 13.1 s median in the earlier eval. If cost scales with candidates times model size, MiniLM@15 would be roughly 0.3 to 0.6 s. That is my extrapolation, not a measurement. Confirm with the benchmark.
- **Per-question risks.** MiniLM is worse than bge on q005 (rank 4 vs 2), q012 (5 vs 2) and q023 (2 vs 1). It is better on q010, q015, q032 and q033. The q012 case is a contraindication ("allergic" query) that MiniLM barely keeps in its top 5. Before switching, add the contraindication, overdose and missed-dose cases to the golden set.
- **What the sweep cannot tell us:** (1) Per-question MiniLM@10/15 versus bge@30 pairs are not recoverable. (2) The corpus is 34 chunks, so 30 candidates is nearly the whole corpus. Candidate-count effects will not transfer to a bigger corpus, where candidate recall from fusion starts to matter. (3) Latency was not measured. (4) MiniLM was trained on web search passages (MS MARCO) and bge is the more robust model for domain text. Behaviour on drug-specific vocabulary is evidenced only by 29 questions on one document. (5) The sweep `blend` parameter is not in the production pipeline (`pipeline.py` uses a pure reranker), so ignore all blend rows. blend=0.6 mildly hurts MiniLM Recall@5 (-0.086) anyway.
- **Alternative to consider:** dense-only retrieval (about 94 ms p50) has MRR within noise of both rerankers, though its Recall@5 is below MiniLM's (CI excludes zero). It is an option if even MiniLM latency is a problem.

### Q2. Hybrid settings (cheap grid; baseline MRR 0.773, R@5 0.782, rrf_k=60, w_bm25=w_dense=1)

| Setting | MRR | dMRR [CI] | R@5 | dR@5 [CI] | Verdict |
|---|---|---|---|---|---|
| rrf_k=30, w_bm25=0.25 | 0.823 | +0.050 [-0.033, +0.141] | 0.902 | +0.121 [0.000, +0.259] | Top row, selection bias. No CI excludes 0. |
| rrf_k=10, w_bm25=0.5 (= w 1/2) | 0.817 | +0.044 [-0.031, +0.130] | 0.920 | +0.138 [+0.034, +0.259]* | Only "significant" row. Not robust: same weights at k=30 or 60 give 0.000. |
| w_bm25=0 (dense only) | 0.820 | +0.047 [-0.077, +0.174] | 0.885 | +0.103 [0, +0.224] | Identical at every rrf_k. It equals dense-only. |
| rrf_k=60, w_bm25=0.25 | 0.803 | +0.030 [-0.038, +0.101] | 0.868 | +0.086 [-0.017, +0.207] | Noise |
| rrf_k=60, w_bm25=0.5 | 0.790 | +0.017 [-0.011, +0.057] | 0.782 | 0.000 | No effect at the default rrf_k |
| rrf_k=10 or 30 or 100, w=1/1 | 0.773 to 0.786 | at most +0.013 | 0.782 to 0.799 | at most +0.017 | Noise |
| bm25 k1/b (all 12) | 0.773 to 0.795 | at most +0.022 | 0.782 to 0.799 | at most +0.017 | Noise. Keep k1=1.5, b=0.75. |
| child=96/128, overlap 0/32 | 0.785 to 0.808 | +0.012 to +0.035, all n.s. | 0.816 to 0.845 | +0.034 to +0.063 | Noise. 256 to 384 are identical to baseline because sections fit in one chunk (34 chunks). |
| stem=off | 0.736 | -0.037 [-0.102, +0.007] | 0.756 | -0.026 [-0.069, 0] | Keep stem on |
| planner/synonyms off | 0.762 | -0.011 [-0.052, +0.017] | 0.782 | 0 | No measurable effect. The two rows are identical, so synonym expansion fires on about one question. Keep. |

Selection and multiplicity notes:
- w_bm25=1/w_dense=2 equals w_bm25=0.5/w_dense=1 exactly (RRF is scale-invariant). The grid has fewer independent points than rows.
- The 46 rows give 92 intervals. One "significant" Recall@5 row is expected by chance. It flips between 0.920 and 0.782 on neighbouring rrf_k values, i.e. by about 4 questions on a discrete threshold.
- w_bm25<1 does raise MRR consistently (+0.016 to +0.050, all CIs include 0). The mechanism is genuine but corpus-specific: with one document every chunk contains "warfarin", so BM25 cannot discriminate and it ranks section-generic words ("used", "signs"). Dense hits from q012, q038 and q039 are then buried (see section 2).
- **Safety trade-off.** In a multi-document corpus BM25 is what keeps the right drug's chunks first. Down-weighting it on single-document evidence risks retrieval of the wrong medicine's evidence. That is worse than a lower Recall@5.
- Production runs rerank over 30 candidates, so fusion changes mostly affect candidate recall (hybrid R@30 is 1.0; R@10 is 0.897). Fusion weights are second-order once the reranker is on.

Verdicts: leave `rrf_k`, `weight_bm25`, `weight_dense`, `top_k_*`, bm25 `k1`/`b`, chunk sizes and stemming as they are. Treat the lexical fixes in section 6 as the real lever.

### Q4. Abstain threshold

- bge calibration (eval_20261128_054055_bge_c30.json): answerable top-1 n=29, min 0.028, median 0.856, max 0.995. No-answer top-1 n=7, min 0.003, median 0.020, max 0.727. `recommended_min_rerank_score` 0.0336.
- At 0.0336 at most 1 of 29 answerable questions abstains (3.4%, inside the 5% budget). That is probably q033 ("Is it safe?", bge rank 14). At least 4 of 7 no-answer questions fall below it (the median 0.020 is below the cutoff). The max of 0.727 means at least one on-topic no-answer question scores like an answerable one. Of the 7, 5 are on-topic (tablet colour, cost, trials, grapefruit, reversal time), so those are exactly the cases a cutoff cannot catch.
- The cutoff sits between the single lowest answerable score and the next point. With n=29, 5% allows 1.45 false abstains, so it rests on one question. A different golden set could move it a lot.
- Verdict: usable only as a weak off-topic guard, not a hallucination guard. Do not set it on this evidence. If set, confirm the emergency and unsafe-request paths bypass `abstain_low_score` (I did not verify the order in `pipeline.py`). A false abstain on "I am vomiting blood" is a safety failure.
- MiniLM: no per-question scores exist. `eval/run_eval.py` builds `rerank_rows` (id plus top-1) but never returns it, and the report keeps only min/median/max. Needed: run the eval with MiniLM@15 and dump per-question top-1 for all 29 answerable, the 7 no-answer, and the emergency/unsafe/ambiguous rows. Compute AUC, the cutoff for a 5% false-abstain budget with a bootstrap CI, and the share of on-topic no-answer queries rejected. MiniLM scores (sigmoid of MS MARCO relevance logits) have a different scale from bge. Never reuse 0.0336. Expand the no-answer set first (at least 30, mostly on-topic).

## 5. Ranked recommendations

(a) Safe fixes
1. Add the "Document information" label to q009 (section 3.2). Effort: one line. Risk: none.
2. Persist per-question top-1 rerank scores in `eval/run_eval.py` (return `rerank_rows`, add no-answer ids). Without it, no cutoff can be validated.
3. Reject all nine audit flags and do not change q002, q004, q011, q016 to q019, q021.
4. Mark q033 (and q032) as non-retrieval cases (section 3.2 item 4).

(b) Tuning with evidence
5. **Rerank candidates 30 to 15 for MiniLM** (zero loss versus @30 on every metric) once latency is confirmed. If bge is kept, @15 loses nothing measurable either (+0.029 R@5 [0, 0.075]) but is still about 6 s.
6. **MiniLM versus bge**: switch only after (i) the benchmark shows a p95 below the budget and (ii) the safety-retrieval cases (contraindication, overdose, missed-dose) are in the evaluation. q012 is the warning sign (MiniLM rank 5).

(c) Experiments needing more data (none ready to ship)
7. Typo correction against corpus vocabulary, not only drug names (`src/ragmed/retrieval/planner.py`, the `singles` list used with `difflib.get_close_matches`). Risk: correcting one drug to another. Use a high cutoff (at least 0.88) and exclude names in the drug list. Targets q039. Test on the new misspelling questions.
8. Synonym additions for "allergic/allergy" to "hypersensitivity" and "used for" to "indicated". These need the new questions plus a deliberate "exact versus related" decision per `config/synonyms.yaml`. Target q012, q038. Risk: "related" terms must not be silently treated as equal.
9. A dense-only versus hybrid comparison on a multi-document set before touching `weight_bm25`.
10. Heading-prefixed child chunks, so the factors sentence in "1 Indications" and the boxed warning under 4.8 carry a topical cue (q005, q001). Do not shrink `child_tokens`.

## 6. What not to change

- `retrieval.weight_bm25`, `rrf_k`, `top_k_*`: single-document artefact, not robust across rrf_k, and a wrong-drug risk in a multi-document corpus.
- bm25 `k1`/`b` and chunk size/overlap: no CI excludes 0, and 256 to 384 are identical anyway.
- `stem`, planner and synonyms: keep. Removing them lowers MRR a little (n.s.).
- `min_rerank_score`: leave `null` (not worth setting from n=7).
- Any label the audit flagged: all rejected.
- The `rerank_blend` parameter exists only in the sweep, not in production.

## 7. Caveats

- 29 usable questions, one synthetic document, 34 chunks. A single question moves MRR by about 0.03 and Recall@5 by 0.03 to 0.05. CIs are percentile bootstraps over questions (seed 0, 2000 resamples). They treat questions as independent. They ignore that the same questions chose the config.
- 46 + 12 + 12 configurations were looked at. The top row of any grid is biased upward.
- Ranks are the first relevant label. Multi-label questions have partial Recall@5 (for example 0.5), so Recall@5 means are not hit rates.
- Latency for MiniLM is extrapolated, not measured.
- Everything here is derived from files on disk; nothing was re-run.

## Appendix: bootstrap snippet

```python
import json, random
def boot(x, y, n=2000, seed=0):
    r = random.Random(seed); d = [a - b for a, b in zip(x, y)]; N = len(d); ms = []
    for _ in range(n):
        ms.append(sum(d[r.randrange(N)] for _ in range(N)) / N)
    ms.sort(); return sum(d) / N, ms[int(.025 * n)], ms[int(.975 * n) - 1]
# x = [q["hybrid+rerank"]["mrr"] for q in minilm["baseline_questions"]]
# y = [q["hybrid+rerank"]["mrr"] for q in bge["baseline_questions"]]   # likewise "recall@5"
```
