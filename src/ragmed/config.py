"""Typed settings. Secrets are NOT part of Settings; use get_api_key()."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"
DEFAULT_ENV_FILE = ROOT / ".env"


class Chunking(BaseModel):
    child_tokens: int = 256
    parent_max_tokens: int = 1000
    overlap_tokens: int = 32
    min_chunk_tokens: int = 50
    table_max_tokens: int = 400


class Sparse(BaseModel):
    lowercase: bool = True
    stemmer: bool = True
    keep_negations: bool = True


class BM25(BaseModel):
    k1: float = 1.5
    b: float = 0.75


class Dense(BaseModel):
    model: str = "BAAI/bge-base-en-v1.5"
    batch_size: int = 32
    query_instruction: str = "Represent this sentence for searching relevant passages: "


class HNSW(BaseModel):
    space: str = "cosine"
    M: int = 16
    construction_ef: int = 128
    search_ef: int = 64


class Retrieval(BaseModel):
    top_k_dense: int = 30
    top_k_bm25: int = 30
    rrf_k: int = 60
    weight_dense: float = 1.0
    weight_bm25: float = 1.0
    max_per_parent: int = 2
    near_dup_threshold: float = 0.9  # word-set Jaccard similarity


class Rerank(BaseModel):
    model: str = "BAAI/bge-reranker-base"
    candidates: int = 30
    final_top_n: int = 5
    min_rerank_score: float | None = None


class Context(BaseModel):
    max_evidence_tokens: int = 3000


class LLM(BaseModel):
    model: str = "anthropic/claude-sonnet-5.5"
    base_url: str = "https://openrouter.ai/api/v1"
    temperature: float = 0.1
    max_tokens: int = 900


class Server(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    max_question_chars: int = 2000
    inference_concurrency: int = 2  # concurrent model forward passes (small CPU: more just thrashes)


class Paths(BaseModel):
    raw_dir: str = "data/raw"
    chunks_file: str = "data/processed/chunks.jsonl"
    chroma_dir: str = "data/chroma"
    manifest: str = "data/processed/manifest.json"
    synonyms: str = "config/synonyms.yaml"
    system_prompt: str = "config/prompts/system.txt"
    feedback_file: str = "data/feedback.jsonl"
    eval_reports: str = "eval/reports"


class Settings(BaseModel):
    chunking: Chunking = Chunking()
    sparse: Sparse = Sparse()
    bm25: BM25 = BM25()
    dense: Dense = Dense()
    hnsw: HNSW = HNSW()
    retrieval: Retrieval = Retrieval()
    rerank: Rerank = Rerank()
    context: Context = Context()
    llm: LLM = LLM()
    server: Server = Server()
    paths: Paths = Paths()

    def config_hash(self) -> str:
        payload = self.model_dump_json()
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_settings(path: str | Path | None = None) -> Settings:
    data: dict = {}
    cfg = Path(path) if path else DEFAULT_CONFIG
    if cfg.exists():
        data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    settings = Settings.model_validate(data)
    model = os.environ.get("OPENROUTER_MODEL")
    if model:
        settings.llm.model = model
    return settings


def get_api_key(env_file: str | Path | None = DEFAULT_ENV_FILE) -> str | None:
    """OPENROUTER_API_KEY first, then API_KEY; process env wins over .env file."""
    file_vals = dotenv_values(env_file) if env_file and Path(env_file).exists() else {}
    for name in ("OPENROUTER_API_KEY", "API_KEY"):
        val = os.environ.get(name) or file_vals.get(name)
        if val:
            return val
    return None
