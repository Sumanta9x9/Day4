"""Local sentence-transformers embedder (bi-encoder). Normalised vectors."""
from __future__ import annotations

import numpy as np


class STEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32, query_instruction: str = ""):
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
            self._model.max_seq_length = min(512, self._model.max_seq_length or 512)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True).astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(self.query_instruction + text, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True).astype("float32")

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))
