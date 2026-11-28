"""Retrieval lab: hyperparameter sweeps on the golden set using the PRODUCTION retrieval code
(HybridRetriever, planner, BM25, chunker) with cached embeddings and cached rerank scores,
so a sweep costs seconds instead of minutes.

  python -m eval.sweep --grid fusion            # cheap: no reranker
  python -m eval.sweep --grid rerank --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2
Grids: baseline bm25 stem planner fusion chunk rerank all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from eval.metrics import unique_anchors
from eval.run_eval import NON_RETRIEVAL, aggregate, load_dataset, relevant_anchors, score_ranked
from ragmed.config import BM25, ROOT, load_settings
from ragmed.ingestion.chunker import chunk_document
from ragmed.ingestion.pipeline import indexable, load_blocks
from ragmed.retrieval.bm25 import BM25Index
from ragmed.retrieval.fusion import rrf
from ragmed.retrieval.hybrid import HybridRetriever
from ragmed.retrieval.planner import QueryPlan, known_drug_aliases, load_synonyms, plan_query
from ragmed.schemas import Chunk

SYSTEMS = ["bm25", "dense", "hybrid", "hybrid+rerank"]


def _h(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def first_relevant_rank(ranked: list[str], relevant: set[str]) -> int | None:
    for i, a in enumerate(ranked, start=1):
        if a in relevant:
            return i
    return None


def paired_bootstrap(a: list, b: list, n: int = 2000, seed: int = 0) -> dict:
    """Mean paired difference (a - b) with a bootstrap 95% CI over questions."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return {"mean_diff": None, "ci_low": None, "ci_high": None, "significant": False, "n": 0}
    d = np.array([x - y for x, y in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {"mean_diff": float(d.mean()), "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0), "n": len(d)}


class DiskCache:
    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self.data: dict = json.loads(self.path.read_text()) if self.path and self.path.exists() else {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value):
        self.data[key] = value

    def save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data))


class CachedEmbedder:
    def __init__(self, embedder, cache: DiskCache):
        self.inner, self.cache = embedder, cache
        self.model_name = getattr(embedder, "model_name", "embedder")

    def _many(self, kind: str, texts: list[str], fn) -> np.ndarray:
        keys = [f"{self.model_name}|{kind}|{_h(t)}" for t in texts]
        missing = [i for i, k in enumerate(keys) if self.cache.get(k) is None]
        if missing:
            vecs = fn([texts[i] for i in missing])
            for i, v in zip(missing, vecs):
                self.cache.set(keys[i], [round(float(x), 6) for x in v])
        return np.array([self.cache.get(k) for k in keys], dtype="float32")

    def embed_documents(self, texts):
        return self._many("d", texts, self.inner.embed_documents) if texts else np.zeros((0, 1), dtype="float32")

    def embed_query(self, text):
        return self._many("q", [text], lambda ts: np.stack([self.inner.embed_query(t) for t in ts]))[0]


class CachedReranker:
    def __init__(self, model_name: str, cache: DiskCache, scorer=None, batch_size: int = 16):
        self.model_name, self.cache, self._scorer, self.batch_size = model_name, cache, scorer, batch_size

    @property
    def scorer(self):
        if self._scorer is None:
            from sentence_transformers import CrossEncoder
            self._scorer = CrossEncoder(self.model_name, device="cpu", max_length=512)
        return self._scorer

    def rerank(self, query: str, chunks: list[Chunk], top_n: int):
        keys = [f"{self.model_name}|{_h(query)}|{_h(c.index_text)}" for c in chunks]
        missing = [i for i, k in enumerate(keys) if self.cache.get(k) is None]
        if missing:
            scores = self.scorer.predict([(query, chunks[i].index_text) for i in missing],
                                         batch_size=self.batch_size, show_progress_bar=False)
            for i, s in zip(missing, scores):
                self.cache.set(keys[i], float(s))
        scored = [(c, float(self.cache.get(k))) for c, k in zip(chunks, keys)]
        return sorted(scored, key=lambda cs: -cs[1])[:top_n]


class NumpyStore:
    """Exact cosine search; the ANN-vs-exact check showed Chroma matches it."""
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.ids = [c.chunk_id for c in chunks]
        self.chunks = chunks
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.mat = vectors / np.where(norm == 0, 1, norm)

    def count(self) -> int:
        return len(self.ids)

    def search(self, vector, k, where=None):
        q = np.asarray(vector, dtype="float32")
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self.mat @ q
        out = []
        for i in np.argsort(-sims):
            if where and any(getattr(self.chunks[i], key, None) != val for key, val in where.items()):
                continue
            out.append((self.ids[i], float(sims[i])))
            if len(out) >= k:
                break
        return out


@dataclass
class LabConfig:
    child_tokens: int = 256
    parent_max_tokens: int = 1000
    overlap_tokens: int = 32
    min_chunk_tokens: int = 50
    k1: float = 1.5
    b: float = 0.75
    stem: bool = True
    rrf_k: int = 60
    w_dense: float = 1.0
    w_bm25: float = 1.0
    top_k: int = 30
    use_planner: bool = True
    use_synonyms: bool = True
    rerank_candidates: int = 30
    rerank_blend: float = 0.0  # weight of the pre-rerank (fused) order mixed back in by RRF; 0 = pure reranker

    def chunk_key(self) -> tuple:
        return (self.child_tokens, self.parent_max_tokens, self.overlap_tokens, self.min_chunk_tokens)


class Built:
    def __init__(self, chunks, kids, store):
        self.chunks, self.kids, self.store = chunks, kids, store
        self.n_chunks = len(kids)


class Lab:
    def __init__(self, raw_dir, embedder, count_tokens=None, cache_dir=None, root: Path | None = None):
        self.raw_dir = Path(raw_dir)
        self.root = Path(root) if root else ROOT
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.emb_cache = DiskCache(self.cache_dir / "embeddings.json" if self.cache_dir else None)
        self.embedder = CachedEmbedder(embedder, self.emb_cache)
        self.count = count_tokens or getattr(embedder, "count_tokens", None) or (lambda t: len(t.split()))
        self.synonyms = load_synonyms("config/synonyms.yaml")
        self._built: dict[tuple, Built] = {}
        self._bm25: dict[tuple, BM25Index] = {}
        self._rerankers: dict[str, CachedReranker] = {}

    def build(self, cfg: LabConfig) -> Built:
        key = cfg.chunk_key()
        if key not in self._built:
            s = load_settings()
            s.chunking.child_tokens, s.chunking.parent_max_tokens = cfg.child_tokens, cfg.parent_max_tokens
            s.chunking.overlap_tokens, s.chunking.min_chunk_tokens = cfg.overlap_tokens, cfg.min_chunk_tokens
            all_chunks: list[Chunk] = []
            for path in sorted(self.raw_dir.iterdir()):
                if path.is_file() and not path.name.startswith("."):
                    blocks, meta = load_blocks(path)
                    all_chunks.extend(chunk_document(blocks, meta, s, self.count))
            kids = indexable(all_chunks)
            store = NumpyStore(kids, self.embedder.embed_documents([c.index_text for c in kids]))
            self._built[key] = Built({c.chunk_id: c for c in all_chunks}, kids, store)
        return self._built[key]

    def _bm25_index(self, cfg: LabConfig, built: Built) -> BM25Index:
        key = (*cfg.chunk_key(), cfg.k1, cfg.b, cfg.stem)
        if key not in self._bm25:
            idx = BM25Index(BM25(k1=cfg.k1, b=cfg.b), stem=cfg.stem)
            idx.build(built.kids)
            self._bm25[key] = idx
        return self._bm25[key]

    def reranker(self, model: str) -> CachedReranker:
        if model not in self._rerankers:
            safe = model.replace("/", "_")
            cache = DiskCache(self.cache_dir / f"rerank_{safe}.json" if self.cache_dir else None)
            self._rerankers[model] = CachedReranker(model, cache)
        return self._rerankers[model]

    def save(self):
        self.emb_cache.save()
        for r in self._rerankers.values():
            r.cache.save()

    def evaluate(self, cfg: LabConfig, rows: list[dict], rerank_model: str | None = None) -> dict:
        built = self.build(cfg)
        s = load_settings()
        s.retrieval.top_k_dense = s.retrieval.top_k_bm25 = cfg.top_k
        s.retrieval.rrf_k, s.retrieval.weight_dense, s.retrieval.weight_bm25 = cfg.rrf_k, cfg.w_dense, cfg.w_bm25
        s.rerank.candidates = max(cfg.rerank_candidates, cfg.top_k)
        retriever = HybridRetriever(s, built.chunks, built.store, self._bm25_index(cfg, built), self.embedder)
        aliases = known_drug_aliases(list(built.chunks.values()))
        syn = self.synonyms if cfg.use_synonyms else []
        modes = ["bm25", "dense", "hybrid"] + (["hybrid+rerank"] if rerank_model else [])
        per_system: dict[str, list] = {m: [] for m in modes}
        questions = []
        for row in rows:
            if not (row["answerable"] and row["relevant"] and row["category"] not in NON_RETRIEVAL):
                continue
            rel = relevant_anchors(row)
            if cfg.use_planner:
                plan = plan_query(row["question"], aliases, syn)
            else:
                q = " ".join(row["question"].split())
                plan = QueryPlan(original=row["question"], normalized=q, dense_text=q, bm25_text=q)
            qrec = {"id": row["id"], "category": row["category"], "question": row["question"]}
            hybrid_hits = None
            for mode in modes:
                if mode == "hybrid+rerank":
                    cand_hits = hybrid_hits[: cfg.rerank_candidates]
                    cands = [built.chunks[h.chunk_id] for h in cand_hits]
                    scored = self.reranker(rerank_model).rerank(plan.dense_text, cands, top_n=len(cands))
                    order = [c.chunk_id for c, _ in scored]
                    if cfg.rerank_blend > 0:
                        fused = [c.chunk_id for c in cands]
                        order = [i for i, _ in rrf([order, fused], [1.0, cfg.rerank_blend], k=10)]
                    ids = order + [h.chunk_id for h in hybrid_hits[cfg.rerank_candidates:]]
                else:
                    hits, _ = retriever.retrieve(plan, mode=mode)
                    ids = [h.chunk_id for h in hits]
                    if mode == "hybrid":
                        hybrid_hits = hits
                anchors = unique_anchors([built.chunks[i] for i in ids])
                metrics = score_ranked(anchors, rel)
                per_system[mode].append((row["category"], metrics))
                qrec[mode] = {"first_rank": first_relevant_rank(anchors, rel), "top_anchors": anchors[:5], **metrics}
            questions.append(qrec)
        return {"config": asdict(cfg), "rerank_model": rerank_model, "n_chunks": built.n_chunks,
                "systems": {m: aggregate(v) for m, v in per_system.items() if v}, "questions": questions}


# ---------------- CLI ----------------
def _grid(name: str) -> list[tuple[str, LabConfig]]:
    c = LabConfig
    g: dict[str, list[tuple[str, LabConfig]]] = {
        "baseline": [("baseline", c())],
        "bm25": [(f"bm25 k1={k1} b={b}", c(k1=k1, b=b)) for k1 in (0.9, 1.2, 1.5, 2.0) for b in (0.4, 0.75, 0.9)],
        "stem": [("stem=off", c(stem=False))],
        "planner": [("planner=off", c(use_planner=False)), ("synonyms=off", c(use_synonyms=False))],
        "fusion": [(f"rrf_k={k} w_bm25={wb} w_dense={wd}", c(rrf_k=k, w_bm25=wb, w_dense=wd))
                   for k in (10, 30, 60, 100) for wb, wd in ((1, 1), (.5, 1), (.25, 1), (1, 2), (0, 1))],
        "chunk": [(f"child={ch} overlap={ov}", c(child_tokens=ch, overlap_tokens=ov))
                  for ch in (96, 128, 192, 256, 384) for ov in (0, 32)],
        "rerank": [(f"candidates={n} blend={bl}", c(rerank_candidates=n, rerank_blend=bl))
                   for n in (5, 10, 15, 30) for bl in (0.0, 0.3, 0.6)],
    }
    g["all"] = [x for k in ("baseline", "bm25", "stem", "planner", "fusion", "chunk") for x in g[k]]
    return g[name]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="baseline", choices=["baseline", "bm25", "stem", "planner", "fusion", "chunk", "rerank", "all"])
    ap.add_argument("--rerank-model", default=None)
    ap.add_argument("--system", default=None, help="system to rank by (default: hybrid+rerank if a reranker is given, else hybrid)")
    ap.add_argument("--rerank-baseline-only", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    from ragmed.indexing.embedder import STEmbedder
    s = load_settings()
    emb = STEmbedder(s.dense.model, s.dense.batch_size, s.dense.query_instruction)
    lab = Lab(ROOT / s.paths.raw_dir, emb, cache_dir=ROOT / "data/cache")
    rows = load_dataset()
    system = args.system or ("hybrid+rerank" if args.rerank_model else "hybrid")
    base = lab.evaluate(LabConfig(), rows, args.rerank_model)
    results = []
    for name, cfg in _grid(args.grid):
        res = lab.evaluate(cfg, rows, args.rerank_model)
        lab.save()
        b = [q[system]["mrr"] for q in base["questions"]]
        v = [q[system]["mrr"] for q in res["questions"]]
        r5b = [q[system]["recall@5"] for q in base["questions"]]
        r5v = [q[system]["recall@5"] for q in res["questions"]]
        m = res["systems"][system]
        results.append({"name": name, "config": res["config"], "n_chunks": res["n_chunks"], "metrics": {k: m[k] for k in
                        ("recall@1", "recall@5", "mrr", "ndcg@5", "hit_rate@5")},
                        "vs_baseline_mrr": paired_bootstrap(v, b), "vs_baseline_recall@5": paired_bootstrap(r5v, r5b)})
    results.sort(key=lambda r: (-r["metrics"]["mrr"], -r["metrics"]["recall@5"]))
    print(f"system={system} questions={len(base['questions'])} grid={args.grid}")
    print(f"{'config':44} {'chunks':>6} {'R@1':>6} {'R@5':>6} {'MRR':>6} {'nDCG':>6}  dMRR[95% CI]")
    for r in results:
        d = r["vs_baseline_mrr"]; m = r["metrics"]
        sig = "*" if d["significant"] else " "
        print(f"{r['name'][:44]:44} {r['n_chunks']:>6} {m['recall@1']:.3f}  {m['recall@5']:.3f}  {m['mrr']:.3f}  {m['ndcg@5']:.3f}  "
              f"{d['mean_diff']:+.3f} [{d['ci_low']:+.3f},{d['ci_high']:+.3f}]{sig}")
    out = ROOT / s.paths.eval_reports
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"sweep_{args.grid}_{time.strftime('%Y%m%d_%H%M%S')}{('_' + args.tag) if args.tag else ''}.json"
    path.write_text(json.dumps({"system": system, "grid": args.grid, "rerank_model": args.rerank_model, "results": results,
                                "baseline_questions": base["questions"]}, indent=2, default=float))
    print("report:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
