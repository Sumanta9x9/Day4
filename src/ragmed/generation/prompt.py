"""Prompt assembly. Evidence and question are escaped DATA inside delimiters."""
from __future__ import annotations

from functools import lru_cache
from html import escape
from pathlib import Path

from ..config import ROOT
from ..schemas import Evidence


@lru_cache(maxsize=4)
def load_system_prompt(path: str = "config/prompts/system.txt") -> str:
    p = Path(path)
    return (p if p.is_absolute() else ROOT / p).read_text(encoding="utf-8")


def _attr(v) -> str:
    return escape(str(v if v is not None else ""), quote=True)


def build_messages(question: str, evidence: list[Evidence], system_prompt: str | None = None,
                   notes: list[str] | None = None) -> list[dict]:
    blocks = []
    for n, e in enumerate(evidence, start=1):
        blocks.append(
            f'<evidence n="{n}" cite="{_attr(e.citation_key)}" source="{_attr(e.source_file)}" '
            f'version="{_attr(e.version)}" date="{_attr(e.publication_date)}">\n{escape(e.text, quote=False)}\n</evidence>')
    body = "\n".join(blocks) if blocks else "(no evidence retrieved)"
    note_xml = "".join(f"<scope_note>{escape(n, quote=False)}</scope_note>\n" for n in (notes or []))
    user = f"{note_xml}<question>\n{escape(question, quote=False)}\n</question>\n<evidence_blocks>\n{body}\n</evidence_blocks>"
    return [{"role": "system", "content": system_prompt or load_system_prompt()},
            {"role": "user", "content": user}]
