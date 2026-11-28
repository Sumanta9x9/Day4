"""ChromaDB persistent vector store (HNSW, cosine). Behind the VectorStore protocol."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import HNSW
from ..schemas import Chunk

_COLLECTION = "chunks"


def _metadata(c: Chunk) -> dict:
    meta = {
        "doc_id": c.doc_id, "source_file": c.source_file, "chunk_type": c.chunk_type,
        "section_path": c.section_path, "medicine_name": c.medicine_name,
        "version": c.version, "publication_date": c.publication_date, "parent_id": c.parent_id,
    }
    return {k: v for k, v in meta.items() if v is not None}  # Chroma rejects None


def _where(where: dict | None):
    if not where:
        return None
    items = [{k: v} for k, v in where.items()]
    return items[0] if len(items) == 1 else {"$and": items}


class ChromaStore:
    def __init__(self, path: str | Path, hnsw: HNSW):
        import chromadb

        Path(path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._hnsw = hnsw
        self._col = self._open()

    def _open(self):
        return self._client.get_or_create_collection(
            _COLLECTION,
            configuration={"hnsw": {
                "space": self._hnsw.space, "ef_construction": self._hnsw.construction_ef,
                "ef_search": self._hnsw.search_ef, "max_neighbors": self._hnsw.M}},
            embedding_function=None,
        )

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        for i in range(0, len(chunks), 500):
            part = chunks[i:i + 500]
            self._col.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=[v.astype("float32").tolist() for v in vectors[i:i + 500]],
                documents=[c.index_text for c in part],
                metadatas=[_metadata(c) for c in part],
            )

    def replace(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Upsert the new set, then delete stale ids; the collection is never dropped,
        so existing handles stay valid and a failure never leaves it empty."""
        if chunks:
            self.add(chunks, vectors)
        keep = {c.chunk_id for c in chunks}
        stale = [i for i in self._col.get(include=[])["ids"] if i not in keep]
        for j in range(0, len(stale), 500):
            self._col.delete(ids=stale[j:j + 500])

    def search(self, vector: np.ndarray, k: int, where: dict | None = None) -> list[tuple[str, float]]:
        n = self._col.count()
        if n == 0 or k <= 0:
            return []
        res = self._col.query(
            query_embeddings=[np.asarray(vector, dtype="float32").tolist()],
            n_results=min(k, n), where=_where(where), include=["distances"],
        )
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]

    def count(self) -> int:
        return self._col.count()

    def reset(self) -> None:
        self._client.delete_collection(_COLLECTION)
        self._col = self._open()

    def get_vectors(self, ids: list[str]) -> dict[str, np.ndarray]:
        res = self._col.get(ids=ids, include=["embeddings"])
        return {i: np.asarray(e, dtype="float32") for i, e in zip(res["ids"], res["embeddings"])}
