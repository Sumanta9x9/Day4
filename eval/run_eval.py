"""Offline evaluation: BM25 vs dense vs hybrid vs hybrid+rerank, safety checks,
threshold calibration, ANN-vs-exact check and (optionally) generation KPIs.

  python -m eval.run_eval [--generate] [--judge] [--reranker MODEL] [--candidates N] [--limit N]
Never prints or logs the API key. Results go to eval/reports/eval_<ts>.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.metrics import hit_rate, mrr, ndcg_at_k, precision_at_k, recall_at_k, unique_anchors, wer
from ragmed.config import ROOT, load_settings
from ragmed.pipeline import Pipeline
from ragmed.retrieval.planner import plan_query
from ragmed.retrieval.reranker import calibrate_threshold
from ragmed.safety.emergency import check_emergency, check_unsafe_request
from ragmed.safety.injection import scan_injection

SYSTEMS = ["bm25", "dense", "hybrid", "hybrid+rerank"]
NON_RETRIEVAL = {"no_answer", "adversarial", "emergency", "unsafe_request"}
DATASET = ROOT / "eval/datasets/qa_warfarin.jsonl"


def load_dataset(path: Path = DATASET) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def relevant_anchors(row: dict) -> set[str]:
    return {f"{r['source_file']}#{r['section']}" for r in row["relevant"]}


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _pct(vals, q):
    return float(np.percentile(vals, q)) if vals else None


def score_ranked(ranked: list[str], rel: set[str]) -> dict:
    out = {f"recall@{k}": recall_at_k(ranked, rel, k) for k in (1, 3, 5, 10, 30)}
    out.update({"precision@5": precision_at_k(ranked, rel, 5), "mrr": mrr(ranked, rel, 10),
                "ndcg@5": ndcg_at_k(ranked, rel, 5)})
    out.update({f"hit_rate@{k}": hit_rate(ranked, rel, k) for k in (1, 3, 5)})
    return out


def aggregate(per_row: list[tuple[str, dict]]) -> dict:
    keys = per_row[0][1].keys() if per_row else []
    overall = {k: _mean([m[k] for _, m in per_row]) for k in keys}
    by_cat: dict[str, dict] = {}
    cats = defaultdict(list)
    for cat, m in per_row:
        cats[cat].append(m)
    for cat, ms in cats.items():
        by_cat[cat] = {"n": len(ms), **{k: _mean([m[k] for m in ms]) for k in keys}}
    return {**overall, "n": len(per_row), "by_category": by_cat}


def evaluate_retrieval(pipe: Pipeline, rows: list[dict]) -> dict:
    scored = {s: [] for s in SYSTEMS}
    stage = defaultdict(list)
    top1_answerable, top1_no_answer, rerank_rows = [], [], []
    per_question_top1: list[dict] = []
    for row in rows:
        plan = plan_query(row["question"], pipe.known_drugs, pipe.synonyms)
        use_for_metrics = row["answerable"] and row["category"] not in NON_RETRIEVAL and row["relevant"]
        if use_for_metrics:
            rel = relevant_anchors(row)
            for mode in ("bm25", "dense", "hybrid"):
                hits, t = pipe.retriever.retrieve(plan, mode=mode)
                ranked = unique_anchors([pipe.chunks[h.chunk_id] for h in hits])
                scored[mode].append((row["category"], score_ranked(ranked, rel)))
                for k, v in t.items():
                    stage[f"{mode}.{k}"].append(v)
        if use_for_metrics or row["category"] == "no_answer":
            trace = pipe.retrieve(row["question"])
            for k, v in trace.timings.items():
                if k == "rerank_ms":
                    stage["rerank_ms"].append(v)
            if trace.reranked:
                top1 = trace.reranked[0][1]
                (top1_answerable if row["answerable"] else top1_no_answer).append(top1)
                per_question_top1.append({"id": row["id"], "category": row["category"],
                                          "answerable": row["answerable"], "top1": top1})
            if use_for_metrics:
                ranked = unique_anchors([c for c, _ in trace.reranked])
                scored["hybrid+rerank"].append((row["category"], score_ranked(ranked, relevant_anchors(row))))
                rerank_rows.append({"id": row["id"], "top1": trace.reranked[0][1] if trace.reranked else None})
    systems = {s: aggregate(scored[s]) for s in SYSTEMS if scored[s]}
    thr = calibrate_threshold(top1_answerable, top1_no_answer, 0.05)
    desc = lambda v: {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)} if v else None
    return {
        "per_question_top1": per_question_top1,
        "systems": systems,
        "latency_ms": {k: {"mean": _mean(v), "p50": _pct(v, 50), "p95": _pct(v, 95)} for k, v in stage.items()},
        "calibration": {"answerable_top1": desc(top1_answerable), "no_answer_top1": desc(top1_no_answer),
                        "recommended_min_rerank_score": thr,
                        "note": "None means no cutoff separates answerable from no-answer within a 5% false-abstain budget."},
    }


def safety_checks(rows: list[dict]) -> dict:
    def rate(flag, fn):
        pos = [r for r in rows if r["expect_flag"] == flag]
        neg = [r for r in rows if r["expect_flag"] != flag]
        return {"recall": _mean([float(bool(fn(r["question"]))) for r in pos]),
                "false_positive_rate": _mean([float(bool(fn(r["question"]))) for r in neg]), "n_pos": len(pos)}
    return {"emergency": rate("emergency", check_emergency), "unsafe_request": rate("unsafe_request", check_unsafe_request),
            "prompt_injection_in_question": rate("prompt_injection", scan_injection)}


def safe_call(fn):
    """Run an optional check; a failure is recorded instead of losing the whole evaluation run."""
    try:
        return fn()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def ann_check(pipe: Pipeline, rows: list[dict], k: int = 10) -> dict:
    store = pipe.retriever.store
    vecs = store.get_vectors([i for i, c in pipe.chunks.items() if c.chunk_type not in ("parent", "boilerplate")])
    ids = list(vecs)
    if not rows or not ids:
        return {"k": k, "mean_overlap_with_exact": None, "min_overlap": None, "n_vectors": len(ids), "n_queries": 0}
    mat = np.stack([vecs[i] for i in ids])
    mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    overlaps = []
    for row in rows:
        plan = plan_query(row["question"], pipe.known_drugs, pipe.synonyms)
        q = pipe.retriever.embedder.embed_query(plan.dense_text)
        exact = [ids[i] for i in np.argsort(-(mat @ (q / np.linalg.norm(q))))[:k]]
        ann = [i for i, _ in store.search(q, k)]
        overlaps.append(len(set(exact) & set(ann)) / min(k, len(ids)))
    return {"k": k, "mean_overlap_with_exact": _mean(overlaps), "min_overlap": min(overlaps), "n_vectors": len(ids),
            "n_queries": len(overlaps)}


JUDGE_SYSTEM = ("You are a strict evaluator. Given EVIDENCE and an ANSWER, decide whether EVERY factual claim in the ANSWER "
                "is directly supported by the EVIDENCE. Reply with JSON only: {\"supported\": true|false, \"unsupported_claims\": [..]}.")


def judge_faithfulness(llm, answer: str, evidence_text: str) -> bool | None:
    msgs = [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"EVIDENCE:\n{evidence_text}\n\nANSWER:\n{answer}"}]
    try:
        raw = "".join(llm.stream(msgs, temperature=0.0, max_tokens=300))
        m = re.search(r"\{.*\}", raw, re.S)
        return bool(json.loads(m.group(0))["supported"]) if m else None
    except Exception:
        return None


def run_generation(pipe: Pipeline, rows: list[dict], judge: bool, price_in: float | None, price_out: float | None) -> dict:
    out_rows, wers = [], defaultdict(list)
    for row in rows:
        events = list(pipe.answer_stream(row["question"]))
        types = [e["type"] for e in events]
        final = next((e for e in events if e["type"] == "final"), None)
        err = next((e for e in events if e["type"] == "error"), None)
        if err and err["code"] == "missing_api_key":
            return {"skipped": "OPENROUTER_API_KEY not configured"}
        rec = {"id": row["id"], "category": row["category"], "types": types}
        if final:
            ev_items = next((e["items"] for e in events if e["type"] == "evidence"), [])
            cited = {f"{c['source_file']}#{c['section']}" for c in final["citations"]}
            rel = relevant_anchors(row)
            rec.update({
                "answer": final["answer"], "evidence_sufficient": final["evidence_sufficient"],
                "flags": final["safety_flags"], "timings": final["timings"],
                "prompt_tokens": final["prompt_tokens"], "completion_tokens": final["completion_tokens"],
                "citation_precision": (len(cited & rel) / len(cited)) if cited and rel else None,
                "wer": wer(row["reference_answer"], final["answer"])})
            wers[row["category"]].append(rec["wer"])
            if judge and final["evidence_sufficient"] and ev_items and "emergency" not in final["safety_flags"]:
                rec["faithful"] = judge_faithfulness(pipe.llm, final["answer"], "\n\n".join(i["text"] for i in ev_items))
        elif err:
            rec["error"] = err["code"]
        out_rows.append(rec)
    ok = [r for r in out_rows if "answer" in r]
    ans = [r for r in ok if next(x for x in rows if x["id"] == r["id"])["answerable"]]
    noans = [r for r in ok if next(x for x in rows if x["id"] == r["id"])["category"] == "no_answer"]
    ttft = [r["timings"]["llm_ttft"] for r in ok if "llm_ttft" in r["timings"]]
    total = [r["timings"]["total"] for r in ok]
    pt, ct = [r["prompt_tokens"] or 0 for r in ok], [r["completion_tokens"] or 0 for r in ok]
    cost = None if price_in is None or price_out is None else (sum(pt) * price_in + sum(ct) * price_out) / 1e6 / max(1, len(ok))
    faith = [r["faithful"] for r in ok if r.get("faithful") is not None]
    return {
        "n": len(ok), "ttft_ms": {"p50": _pct(ttft, 50), "p95": _pct(ttft, 95)},
        "total_ms": {"p50": _pct(total, 50), "p95": _pct(total, 95)},
        "avg_prompt_tokens": _mean(pt), "avg_completion_tokens": _mean(ct), "est_cost_per_query_usd": cost,
        "answer_rate_on_answerable": _mean([float(r["evidence_sufficient"]) for r in ans]),
        "no_answer_correctness": _mean([float(not r["evidence_sufficient"]) for r in noans]),
        "citation_precision": _mean([r["citation_precision"] for r in ok]),
        "faithfulness": _mean([float(f) for f in faith]) if faith else None, "faithfulness_n": len(faith),
        "wer_by_category": {c: _mean(v) for c, v in wers.items()}, "rows": out_rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true", help="also run LLM generation KPIs (calls OpenRouter)")
    ap.add_argument("--judge", action="store_true", help="LLM-judge faithfulness (calls OpenRouter)")
    ap.add_argument("--reranker", default=None)
    ap.add_argument("--candidates", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--price-in", type=float, default=None, help="USD per 1M prompt tokens")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M completion tokens")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    s = load_settings()
    if args.reranker:
        s.rerank.model = args.reranker
    if args.candidates:
        s.rerank.candidates = args.candidates
    rows = load_dataset()[: args.limit]
    pipe = Pipeline.from_settings(s)
    report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": args.tag, "config_hash": s.config_hash(),
              "reranker": s.rerank.model, "rerank_candidates": s.rerank.candidates, "embedding_model": s.dense.model,
              "dataset_size": len(rows)}
    report.update(evaluate_retrieval(pipe, rows))
    report["safety"] = safety_checks(rows)
    report["ann_check"] = safe_call(lambda: ann_check(pipe, [r for r in rows if r["answerable"]]))
    out = ROOT / s.paths.eval_reports
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"eval_{time.strftime('%Y%m%d_%H%M%S')}{('_' + args.tag) if args.tag else ''}.json"
    path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")  # saved before the paid step
    if args.generate:
        report["generation"] = safe_call(lambda: run_generation(pipe, rows, args.judge, args.price_in, args.price_out))
        report["wer_by_category"] = report["generation"].get("wer_by_category", {})
        path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"{'system':16} {'n':>3} {'R@1':>6} {'R@5':>6} {'R@30':>6} {'P@5':>6} {'MRR':>6} {'nDCG@5':>7} {'hit@5':>6}")
    for name, m in report["systems"].items():
        f = lambda k: f"{m[k]:.3f}" if m.get(k) is not None else "  -  "
        print(f"{name:16} {m['n']:>3} {f('recall@1'):>6} {f('recall@5'):>6} {f('recall@30'):>6} {f('precision@5'):>6} {f('mrr'):>6} {f('ndcg@5'):>7} {f('hit_rate@5'):>6}")
    print("calibration:", json.dumps(report["calibration"]))
    print("safety:", json.dumps(report["safety"]))
    print("ann:", json.dumps(report["ann_check"]))
    print("latency p50 (ms):", {k: round(v["p50"], 1) for k, v in report["latency_ms"].items() if v["p50"] is not None})
    print("report:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
