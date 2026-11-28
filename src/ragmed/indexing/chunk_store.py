"""JSONL chunk store: source of truth for chunk text/metadata (children + parents)."""
from __future__ import annotations

from pathlib import Path

from ..schemas import Chunk


class ChunkStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def write(self, chunks: list[Chunk]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(c.model_dump_json() + "\n")
        tmp.replace(self.path)

    def load(self) -> dict[str, Chunk]:
        out: dict[str, Chunk] = {}
        if not self.path.exists():
            return out
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    c = Chunk.model_validate_json(line)
                    out[c.chunk_id] = c
        return out
