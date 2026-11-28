import logging
import re
from pathlib import Path

import pytest

from ragmed.generation.llm_client import LLMError, OpenRouterClient

ROOT = Path(__file__).resolve().parents[2]
KEY = "sk-test-SECRET-KEY-98765"
KEY_PATTERN = re.compile(r"sk-or-v1-[0-9a-fA-F]{16,}")


def test_no_real_key_committed_in_source_docs_or_config():
    offenders = []
    for base in ["src", "tests", "config", "ui", "eval", "docs"]:
        for p in (ROOT / base).rglob("*"):
            if p.is_file() and p.suffix in {".py", ".md", ".yaml", ".yml", ".txt", ".js", ".html", ".css", ".json", ".jsonl"}:
                if KEY_PATTERN.search(p.read_text(encoding="utf-8", errors="ignore")):
                    offenders.append(str(p.relative_to(ROOT)))
    for p in ROOT.glob("*.md"):
        if KEY_PATTERN.search(p.read_text(encoding="utf-8", errors="ignore")):
            offenders.append(p.name)
    assert offenders == []


def test_env_example_has_empty_key_placeholder():
    text = (ROOT / ".env.example").read_text()
    assert "OPENROUTER_API_KEY=\n" in text and not KEY_PATTERN.search(text)


def test_gitignore_excludes_env():
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()


def test_errors_and_logs_never_contain_key(caplog):
    class Boom:
        chat = completions = None

        def __init__(self):
            self.chat = self
            self.completions = self

        def create(self, **kw):
            raise RuntimeError(f"auth failed, Authorization: Bearer {KEY}")

    c = OpenRouterClient("m", "https://x", api_key_provider=lambda: KEY, client_factory=lambda **kw: Boom())
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMError) as e:
            list(c.stream([{"role": "user", "content": "hi"}]))
    assert KEY not in str(e.value) and KEY not in caplog.text and KEY not in repr(c)
