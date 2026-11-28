"""Ingestion: raw files -> cleaned -> chunked -> JSONL store + Chroma + manifest."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import ROOT, Settings
from ..indexing.chunk_store import ChunkStore
from ..indexing.vector_store import ChromaStore
from ..schemas import Chunk
from .chunker import chunk_document
from .cleaner import clean_markdown
from .loaders import LoaderUnavailable, load_document, parse_markdown
from .metadata import extract_metadata

SCHEMA_VERSION = 1


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    indexed: int = 0
    warnings: list[str] = field(default_factory=list)


def indexable(chunks: list[Chunk]) -> list[Chunk]:
    """Chunks that go into the search indexes (no parents, no boilerplate)."""
    return [c for c in chunks if c.chunk_type not in ("parent", "boilerplate")]


def load_blocks(path: Path):
    """File -> (blocks, metadata). Raises LoaderUnavailable for unsupported/unreadable types."""
    if path.suffix.lower() in (".md", ".txt", ".markdown"):
        cleaned = clean_markdown(path.read_text(encoding="utf-8"))
        return parse_markdown(cleaned, path.name), extract_metadata(cleaned, path.name)
    return load_document(path), extract_metadata("", path.name)


def ingest(raw_dir: str | Path, settings: Settings, embedder, count_tokens: Callable[[str], int] | None = None,
           root: Path | None = None, scan: Callable[[str], list[str]] | None = None) -> IngestReport:
    root = Path(root) if root else ROOT
    count = count_tokens or getattr(embedder, "count_tokens", None) or (lambda t: len(t.split()))
    report = IngestReport()
    all_chunks: list[Chunk] = []
    docs_manifest = []

    for path in sorted(Path(raw_dir).iterdir()):
        if path.is_dir() or path.name.startswith("."):
            continue
        try:
            blocks, meta = load_blocks(path)
        except LoaderUnavailable as e:
            report.warnings.append(f"{path.name}: skipped ({e})")
            continue
        except Exception as e:  # corrupt/unreadable: warn, never crash the whole ingest
            report.warnings.append(f"{path.name}: failed ({type(e).__name__}: {e})")
            continue
        chunks = chunk_document(blocks, meta, settings, count)
        if not chunks:
            report.warnings.append(f"{path.name}: produced no chunks")
            continue
        if scan:
            for c in chunks:
                kinds = scan(c.text)
                if kinds:
                    c.flags = sorted(set(kinds))
                    report.warnings.append(
                        f"{path.name}: possible prompt injection {c.flags} in section '{c.section_path}'")
        all_chunks.extend(chunks)
        docs_manifest.append({
            "source_file": path.name, "doc_id": meta["doc_id"], "version": meta.get("version"),
            "content_hash": hashlib.sha256(path.read_bytes()).hexdigest()[:16], "chunks": len(chunks)})
        report.documents += 1

    if not all_chunks:
        report.warnings.append("No documents were ingested; the existing index was left untouched.")
        return report

    kids = indexable(all_chunks)
    vectors = embedder.embed_documents([c.index_text for c in kids]) if kids else None  # may raise: nothing written yet
    chroma = ChromaStore(root / settings.paths.chroma_dir, settings.hnsw)
    chroma.replace(kids, vectors)
    ChunkStore(root / settings.paths.chunks_file).write(all_chunks)
    report.chunks, report.indexed = len(all_chunks), len(kids)

    manifest = {
        "schema_version": SCHEMA_VERSION, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "embedding_model": getattr(embedder, "model_name", "unknown"),
        "reranker_model": settings.rerank.model, "config_hash": settings.config_hash(),
        "documents": docs_manifest, "chunks": report.chunks, "indexed": report.indexed,
    }
    mpath = root / settings.paths.manifest
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report
