from pathlib import Path

import pytest

CORPUS = Path(__file__).resolve().parents[1] / "corpus.md"


def words(text: str) -> int:
    return len(text.split())


@pytest.fixture
def count_tokens():
    return words


@pytest.fixture
def warfarin(tmp_path):
    from ragmed.ingestion.splitter import split_corpus
    from ragmed.ingestion.cleaner import clean_markdown
    from ragmed.ingestion.metadata import extract_metadata
    from ragmed.ingestion.loaders import load_document

    name, raw = next(iter(split_corpus(CORPUS.read_text(encoding="utf-8")).items()))
    cleaned = clean_markdown(raw)
    p = tmp_path / name
    p.write_text(cleaned, encoding="utf-8")
    return load_document(p), extract_metadata(cleaned, name)


class FakeEmbedder:
    """Deterministic bag-of-hashed-words embedder for tests (no model download)."""
    model_name = "fake-hash-embedder"
    dim = 128

    def _vec(self, text: str):
        import hashlib
        import numpy as np
        v = np.zeros(self.dim, dtype="float32")
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        import numpy as np
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype="float32")

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def project_root(tmp_path, warfarin):
    """tmp project root containing the cleaned warfarin doc in data/raw."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    from pathlib import Path
    from ragmed.ingestion.splitter import split_corpus
    name, text = next(iter(split_corpus(CORPUS.read_text(encoding="utf-8")).items()))
    (raw / name).write_text(text, encoding="utf-8")
    return tmp_path


class FakeReranker:
    """Scores by query-word overlap with chunk text; deterministic, no model."""
    model_name = "fake-reranker"

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def rerank(self, query, chunks, top_n):
        q = set(query.lower().split())
        scored = []
        for c in chunks:
            words = set(c.index_text.lower().split())
            scored.append((c, self.scale * len(q & words) / max(1, len(q))))
        return sorted(scored, key=lambda cs: -cs[1])[:top_n]


class FakeLLM:
    """Scripted LLM. `reply` may be a str or a callable(messages)->str."""

    def __init__(self, reply="Documented in the knowledge base: see [TEST-WARF-PI-002#3 Contraindications].",
                 finish_reason="stop"):
        self.reply, self.calls, self.finish_reason = reply, [], finish_reason

    def configured(self):
        return True

    def stream(self, messages, temperature=0.1, max_tokens=600, usage=None):
        self.calls.append(messages)
        if usage is not None:
            usage.update(prompt_tokens=321, completion_tokens=17, finish_reason=self.finish_reason)
        text = self.reply(messages) if callable(self.reply) else self.reply
        for i in range(0, len(text), 12):
            yield text[i:i + 12]


@pytest.fixture
def make_pipeline(project_root, fake_embedder):
    from ragmed.config import load_settings
    from ragmed.ingestion.pipeline import ingest
    from ragmed.pipeline import Pipeline

    def _make(llm=None, reranker=None, settings=None, extra_docs=None, scan=None):
        s = settings or load_settings()
        for name, text in (extra_docs or {}).items():
            (project_root / "data" / "raw" / name).write_text(text, encoding="utf-8")
        ingest(project_root / "data" / "raw", s, fake_embedder, count_tokens=words, root=project_root, scan=scan)
        return Pipeline.from_settings(s, embedder=fake_embedder, reranker=reranker or FakeReranker(),
                                      llm=llm or FakeLLM(), root=project_root, count_tokens=words)

    return _make
