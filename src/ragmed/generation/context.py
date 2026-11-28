"""Stage 3a: curate the best-supported evidence within a token budget."""
from __future__ import annotations

from typing import Callable

from ..schemas import Chunk, Evidence


def _truncate(text: str, max_words: int) -> str:
    return " ".join(text.split()[:max_words])


def build_context(reranked: list[tuple[Chunk, float]], chunks: dict[str, Chunk], budget_tokens: int,
                  count_tokens: Callable[[str], int]) -> list[Evidence]:
    out: list[Evidence] = []
    used = 0
    expanded_parents: set[str] = set()
    for chunk, _score in reranked:
        if chunk.parent_id and chunk.parent_id in expanded_parents:
            continue
        text, parent_used = chunk.text, None
        parent = chunks.get(chunk.parent_id) if chunk.parent_id else None
        if parent is not None and parent.chunk_type == "parent" and parent.text != chunk.text:
            p_tokens = count_tokens(parent.text)
            if used + p_tokens <= budget_tokens:
                text, parent_used = parent.text, parent.chunk_id
        tokens = count_tokens(text)
        if used + tokens > budget_tokens:
            if out:
                continue
            text = _truncate(text, budget_tokens)
            tokens = count_tokens(text)
        if parent_used:
            expanded_parents.add(parent_used)
        used += tokens
        out.append(Evidence(
            chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, source_file=chunk.source_file,
            section_path=chunk.section_path, breadcrumb=chunk.breadcrumb, text=text,
            version=chunk.version, publication_date=chunk.publication_date, tokens=tokens))
    return out
