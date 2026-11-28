from __future__ import annotations

from typing import Iterator, Protocol

import numpy as np

from .schemas import Chunk


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, k: int, where: dict | None = None) -> list[tuple[str, float]]: ...
    def count(self) -> int: ...


class SparseIndex(Protocol):
    def build(self, chunks: list[Chunk]) -> None: ...
    def search(self, query: str, k: int, where: dict | None = None) -> list[tuple[str, float]]: ...


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[Chunk], top_n: int) -> list[tuple[Chunk, float]]: ...


class LLMClient(Protocol):
    def stream(self, messages: list[dict], **params) -> Iterator[str]: ...
