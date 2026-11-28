"""Structure-aware parent/child chunker.

Parents are whole sections (capped); children are retrieval units. Tables,
boxed warnings and CSV rows are never split mid-row/mid-warning. Overlap is
applied only when one contiguous text run must be split.
"""
from __future__ import annotations

import hashlib
import re
from typing import Callable

from ..config import Settings
from ..schemas import Block, Chunk

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_BOILERPLATE_LINE = re.compile(r"^Test corpus\b.*not for clinical use", re.IGNORECASE)


def _hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()[:16]


def _cid(doc_id: str, *parts) -> str:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:10]
    return f"{doc_id}-{h}"


def _units(block: Block) -> list[tuple[str, bool]]:
    """(text, is_list_item) units for a paragraph or list block."""
    if block.kind == "list":
        return [(ln.strip(), True) for ln in block.text.splitlines() if ln.strip()]
    return [(s.strip(), False) for s in _SENTENCE.split(block.text) if s.strip()]


def _join(units: list[tuple[str, bool]]) -> str:
    out = ""
    for i, (t, is_item) in enumerate(units):
        if i:
            out += "\n" if (is_item or units[i - 1][1]) else " "
        out += t
    return out


def _pack(units, limit: int, overlap: int, count: Callable[[str], int]) -> list[str]:
    chunks: list[str] = []
    cur: list[tuple[str, bool]] = []
    cur_tok = 0
    for u in units:
        t = count(u[0])
        if t > limit:  # one oversized unit: split on words
            if cur:
                chunks.append(_join(cur))
                cur, cur_tok = [], 0
            words = u[0].split()
            step = max(1, limit - overlap)
            for s in range(0, len(words), step):
                chunks.append(" ".join(words[s:s + limit]))
                if s + limit >= len(words):
                    break
            continue
        if cur and cur_tok + t > limit:
            chunks.append(_join(cur))
            carry, ct = [], 0
            for cu in reversed(cur):
                c = count(cu[0])
                if ct + c > overlap:
                    break
                carry.insert(0, cu)
                ct += c
            if ct + t > limit:
                carry, ct = [], 0
            cur, cur_tok = carry, ct
        cur.append(u)
        cur_tok += t
    if cur:
        tail = _join(cur)
        if not chunks or tail != chunks[-1]:
            chunks.append(tail)
    return chunks


def _split_table(text: str, limit: int, count) -> list[str]:
    lines = text.splitlines()
    first = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("|")), 0)
    head = lines[: first + 2]
    rows = lines[first + 2:]
    pieces, cur = [], []
    for r in rows:
        if cur and count("\n".join(head + cur + [r])) > limit:
            pieces.append("\n".join(head + cur))
            cur = []
        cur.append(r)
    if cur:
        pieces.append("\n".join(head + cur))
    return pieces or [text]


def _merge_small(children: list[dict], minimum: int, limit: int, count) -> list[dict]:
    changed = True
    while changed:
        changed = False
        for i, c in enumerate(children):
            if c["type"] != "text" or count(c["text"]) >= minimum:
                continue
            for j in [k for k in range(i - 1, -1, -1) if children[k]["type"] == "text"][:1] + \
                     [k for k in range(i + 1, len(children)) if children[k]["type"] == "text"][:1]:
                if count(children[j]["text"]) + count(c["text"]) <= limit:
                    if j < i:
                        children[j]["text"] += " " + c["text"]
                    else:
                        children[j]["text"] = c["text"] + " " + children[j]["text"]
                    del children[i]
                    changed = True
                    break
            if changed:
                break
    return children


def _children_for(blocks: list[Block], boiler: bool, doc_type: str | None, s: Settings, count) -> list[dict]:
    ch = s.chunking
    if doc_type in ("faq", "glossary"):
        kind = doc_type
        return [{"type": kind, "text": b.text} for b in blocks]
    out: list[dict] = []
    run: list[tuple[str, bool]] = []

    def flush():
        nonlocal run
        if run:
            for piece in _pack(run, ch.child_tokens, ch.overlap_tokens, count):
                out.append({"type": "boilerplate" if boiler else "text", "text": piece})
            run = []

    for b in blocks:
        if b.kind in ("paragraph", "list"):
            for u in _units(b):
                if _BOILERPLATE_LINE.match(u[0]):
                    flush()
                    out.append({"type": "boilerplate", "text": u[0]})
                else:
                    run.append(u)
        elif b.kind == "table":
            flush()
            pieces = [b.text] if count(b.text) <= ch.table_max_tokens else _split_table(b.text, ch.table_max_tokens, count)
            out.extend({"type": "boilerplate" if boiler else "table", "text": p} for p in pieces)
        elif b.kind == "warning":
            flush()
            out.append({"type": "boilerplate" if boiler else "warning", "text": b.text})
    flush()
    return _merge_small([c for c in out if c["text"].strip()], ch.min_chunk_tokens, ch.child_tokens, count)


def _meta_fields(meta: dict) -> dict:
    return dict(
        doc_title=meta.get("title"), doc_type=meta.get("doc_type"),
        medicine_name=meta.get("medicine_name"), generic_name=meta.get("generic_name"),
        brand_names=list(meta.get("brand_names") or []), version=meta.get("version"),
        publication_date=meta.get("publication_date"), source_file=meta.get("source_file", ""),
    )


def chunk_document(blocks: list[Block], meta: dict, settings: Settings,
                   count_tokens: Callable[[str], int]) -> list[Chunk]:
    doc_id = meta.get("doc_id") or "doc"
    common = _meta_fields(meta)
    root = meta.get("medicine_name") or meta.get("title") or doc_id
    chunks: list[Chunk] = []

    if blocks and all(b.kind == "csv_row" for b in blocks):
        for b in blocks:
            chunks.append(Chunk(
                chunk_id=_cid(doc_id, "row", b.row), doc_id=doc_id, text=b.text,
                breadcrumb=f"{root} › row {b.row}", section_path=f"row {b.row}", chunk_type="csv_row",
                token_count=count_tokens(b.text), row=b.row, content_hash=_hash(b.text), **common))
        return chunks

    # group content blocks by section
    sections: list[tuple[list[str], str, list[Block]]] = []
    stack: list[tuple[int, str]] = []
    current: list[Block] = []
    path_labels: list[str] = []
    label = "Document information"

    def close():
        if current:
            sections.append((list(path_labels), label, list(current)))

    for b in blocks:
        if b.kind == "heading":
            if (b.level or 2) <= 1:
                continue  # document title
            close()
            current = []
            while stack and stack[-1][0] >= (b.level or 2):
                stack.pop()
            stack.append((b.level or 2, b.text))
            path_labels = [t for _, t in stack]
            label = b.text
        else:
            current.append(b)
    close()

    for labels, sec_label, sec_blocks in sections:
        boiler = sec_label.lower().startswith("confidence notes")
        crumb = " › ".join([str(root)] + labels)
        # parent groups capped by parent_max_tokens
        groups: list[list[Block]] = [[]]
        total = 0
        for b in sec_blocks:
            t = count_tokens(b.text)
            if groups[-1] and total + t > settings.chunking.parent_max_tokens:
                groups.append([])
                total = 0
            groups[-1].append(b)
            total += t
        for gi, group in enumerate(groups):
            ptext = "\n\n".join(b.text for b in group)
            pid = _cid(doc_id, "parent", sec_label, gi)
            chunks.append(Chunk(
                chunk_id=pid, doc_id=doc_id, text=ptext, breadcrumb=crumb, section_path=sec_label,
                chunk_type="parent", token_count=count_tokens(ptext), content_hash=_hash(ptext), **common))
            for ci, child in enumerate(_children_for(group, boiler, meta.get("doc_type"), settings, count_tokens)):
                chunks.append(Chunk(
                    chunk_id=_cid(doc_id, "child", sec_label, gi, ci, child["text"]), doc_id=doc_id, parent_id=pid,
                    text=child["text"], breadcrumb=crumb, section_path=sec_label, chunk_type=child["type"],
                    token_count=count_tokens(child["text"]), content_hash=_hash(child["text"]), **common))
    return chunks
