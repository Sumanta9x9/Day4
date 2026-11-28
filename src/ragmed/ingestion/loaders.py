"""Document loaders: file -> list[Block]. Own small parsers, no LangChain."""
from __future__ import annotations

import re
from pathlib import Path

from ..schemas import Block


class LoaderUnavailable(RuntimeError):
    pass


_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\s+(.+)$")
_BOX_CHARS = re.compile(r"[╔╗╚╝═║]+")
_TABLE_CAPTION = re.compile(r"^Table \d+\.")


def _warning_text(raw: str) -> str:
    return re.sub(r"\s+", " ", _BOX_CHARS.sub(" ", raw)).strip()


def parse_markdown(text: str, source_file: str) -> list[Block]:
    lines = text.splitlines()
    i = 0
    if lines and lines[0].strip() == "---":  # skip front matter
        j = 1
        while j < len(lines) and lines[j].strip() != "---":
            j += 1
        i = j + 1
    blocks: list[Block] = []

    def add(kind, txt, **kw):
        blocks.append(Block(kind=kind, text=txt, source_file=source_file, **kw))

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped == "---":
            i += 1
            continue
        if "╔" in line:
            buf = [line]
            while "╚" not in buf[-1] and i + 1 < len(lines):
                i += 1
                buf.append(lines[i])
            add("warning", _warning_text(" ".join(buf)))
            i += 1
            continue
        h = _HEADING.match(stripped)
        if h:
            level, title = len(h.group(1)), h.group(2).strip()
            n = _NUMBERED.match(title)
            add("heading", title, level=level,
                section_number=n.group(1) if n else None,
                heading=n.group(2).strip() if n else title)
            i += 1
            continue
        if stripped.startswith("|"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                buf.append(lines[i].rstrip())
                i += 1
            caption = ""
            if blocks and blocks[-1].kind == "paragraph" and _TABLE_CAPTION.match(blocks[-1].text) \
                    and "\n" not in blocks[-1].text:
                caption = blocks.pop().text + "\n"
            add("table", caption + "\n".join(buf))
            continue
        if re.match(r"^[-*]\s+", stripped):
            buf = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                buf.append(lines[i].strip())
                i += 1
            add("list", "\n".join(buf))
            continue
        buf = [stripped]  # the line that got us here is always consumed (guarantees progress)
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt == "---" or "╔" in lines[i] or _HEADING.match(nxt)
                    or nxt.startswith("|") or re.match(r"^[-*]\s+", nxt)):
                break
            buf.append(nxt)
            i += 1
        add("paragraph", "\n".join(buf))
    return blocks


def _load_csv(path: Path) -> list[Block]:
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = []
    for n, row in enumerate(df.to_dict("records"), start=1):
        text = " | ".join(f"{k}: {v}" for k, v in row.items())
        out.append(Block(kind="csv_row", text=text, row=n, source_file=path.name))
    return out


def _load_html(path: Path) -> list[Block]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    blocks: list[Block] = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table"]):
        txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if not txt:
            continue
        if el.name.startswith("h"):
            n = _NUMBERED.match(txt)
            blocks.append(Block(kind="heading", text=txt, level=int(el.name[1]),
                                section_number=n.group(1) if n else None,
                                heading=n.group(2) if n else txt, source_file=path.name))
        else:
            blocks.append(Block(kind="table" if el.name == "table" else "paragraph", text=txt,
                                source_file=path.name))
    return blocks


def _load_docx(path: Path) -> list[Block]:
    import docx

    blocks: list[Block] = []
    for p in docx.Document(str(path)).paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        style = p.style.name if p.style is not None else ""
        if style.startswith("Heading"):
            lvl = int(re.sub(r"\D", "", style) or 1)
            n = _NUMBERED.match(txt)
            blocks.append(Block(kind="heading", text=txt, level=lvl + 1,
                                section_number=n.group(1) if n else None,
                                heading=n.group(2) if n else txt, source_file=path.name))
        else:
            blocks.append(Block(kind="paragraph", text=txt, source_file=path.name))
    return blocks


def _load_pdf(path: Path) -> list[Block]:
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        raise LoaderUnavailable("PDF loading needs 'docling' (not installed); scanned PDFs are never silently ingested")
    md = DocumentConverter().convert(str(path)).document.export_to_markdown()
    if not md.strip():
        raise LoaderUnavailable(f"{path.name}: no extractable text (scanned PDF?)")
    return parse_markdown(md, path.name)


def load_document(path: Path) -> list[Block]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".md", ".txt", ".markdown"):
        return parse_markdown(path.read_text(encoding="utf-8"), path.name)
    if ext == ".csv":
        return _load_csv(path)
    if ext in (".html", ".htm"):
        return _load_html(path)
    if ext == ".docx":
        return _load_docx(path)
    if ext == ".pdf":
        return _load_pdf(path)
    raise LoaderUnavailable(f"unsupported file type: {ext}")
