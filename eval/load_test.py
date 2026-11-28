"""Throughput / first-token latency under concurrency.
  python -m eval.load_test --users 1,4,8 [--requests 24] [--generate]
Default is retrieval-only (time-to-evidence); --generate calls OpenRouter (costs tokens)."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from eval.run_eval import load_dataset
from ragmed.config import ROOT, load_settings
from ragmed.pipeline import Pipeline


def _one(pipe: Pipeline, q: str, generate: bool) -> dict:
    t0 = time.perf_counter()
    if not generate:
        pipe.retrieve(q)
        t = (time.perf_counter() - t0) * 1000
        return {"ttft": t, "total": t, "tokens": 0}
    ttft, toks, final = None, 0, None
    for e in pipe.answer_stream(q):
        if e["type"] == "token":
            toks += 1
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
        elif e["type"] == "final":
            final = e
    total = (time.perf_counter() - t0) * 1000
    return {"ttft": ttft, "total": total, "tokens": (final or {}).get("completion_tokens") or toks,
            "gen_ms": (total - ttft) if ttft else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default="1,4,8")
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--cache", action="store_true", help="allow the retrieval cache (default: off, to measure real work)")
    ap.add_argument("--gate", type=int, default=None, help="override server.inference_concurrency")
    ap.add_argument("--reranker", default=None)
    ap.add_argument("--candidates", type=int, default=None)
    args = ap.parse_args(argv)
    s = load_settings()
    if args.reranker:
        s.rerank.model = args.reranker
    if args.candidates:
        s.rerank.candidates = args.candidates
    if args.gate is not None:
        s.server.inference_concurrency = args.gate
    pipe = Pipeline.from_settings(s)
    if not args.cache:
        pipe.cache_size = 0
    qs = [r["question"] for r in load_dataset() if r["category"] not in ("emergency", "adversarial")]
    qs = (qs * (args.requests // len(qs) + 1))[: args.requests]
    pipe.retrieve(qs[0])  # warm-up (model load) excluded from timing
    out = {"mode": "end_to_end" if args.generate else "retrieval_only", "reranker": s.rerank.model,
           "candidates": s.rerank.candidates, "gate": s.server.inference_concurrency, "cache": args.cache,
           "requests_per_level": args.requests, "levels": {}}
    for u in [int(x) for x in args.users.split(",")]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=u) as ex:
            res = list(ex.map(lambda q: _one(pipe, q, args.generate), qs))
        wall = time.perf_counter() - t0
        ttft = [r["ttft"] for r in res if r["ttft"] is not None]
        tot = [r["total"] for r in res]
        gen = [r["tokens"] / (r["gen_ms"] / 1000) for r in res if r.get("gen_ms") and r["tokens"]]
        out["levels"][u] = {"requests": len(res), "wall_s": round(wall, 2), "queries_per_s": round(len(res) / wall, 3),
                            "ttft_ms": {"p50": float(np.percentile(ttft, 50)), "p95": float(np.percentile(ttft, 95))} if ttft else None,
                            "total_ms": {"p50": float(np.percentile(tot, 50)), "p95": float(np.percentile(tot, 95))},
                            "output_tokens_per_s": float(np.mean(gen)) if gen else None}
        print(f"users={u}: {out['levels'][u]['queries_per_s']} q/s  ttft p50={out['levels'][u]['ttft_ms']['p50']:.0f}ms "
              f"p95={out['levels'][u]['ttft_ms']['p95']:.0f}ms" if ttft else f"users={u}: no ttft")
    d = ROOT / s.paths.eval_reports
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"load_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("report:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
