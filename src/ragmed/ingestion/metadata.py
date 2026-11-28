"""Tolerant metadata extraction. Missing values are None, never guessed."""
from __future__ import annotations

import re
from pathlib import Path

_KEYS = [
    "title", "document_type", "medicine_name", "generic_name", "brand_names",
    "version", "publication_date", "source_type", "study_identifier_convention",
]
_KEY_RE = re.compile(r"(?<![\w])(" + "|".join(_KEYS) + r"):[ \t]*")
_APPENDIX_ID = re.compile(r"\|\s*Document ID\s*\|\s*([^|]+?)\s*\|")


def _front_matter(text: str) -> str:
    t = text.lstrip()
    if not t.startswith("---"):
        return ""
    end = t.find("\n---", 3)
    return t[3:end] if end != -1 else ""


def _parse_fields(fm: str) -> dict[str, str]:
    found = list(_KEY_RE.finditer(fm))
    out: dict[str, str] = {}
    for i, m in enumerate(found):
        stop = found[i + 1].start() if i + 1 < len(found) else len(fm)
        out[m.group(1)] = fm[m.end():stop].strip()
    return out


def _as_list(value: str) -> list[str]:
    if not value:
        return []
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
        return [v.strip().strip("'\"") for v in value.split(",") if v.strip()]
    if "\n" in value or value.startswith("-"):
        return [re.sub(r"^-\s*", "", ln.strip()) for ln in value.splitlines() if ln.strip()]
    return [v.strip() for v in value.split(",") if v.strip()]


def _doc_type(document_type: str | None, filename: str) -> str:
    if filename.lower().endswith(".csv"):
        return "csv"
    dt = (document_type or "").lower()
    if "prescribing" in dt or "leaflet" in dt:
        return "label"
    if "faq" in dt:
        return "faq"
    if "glossary" in dt:
        return "glossary"
    return "document"


def extract_metadata(text: str, filename: str) -> dict:
    fields = _parse_fields(_front_matter(text))
    m = _APPENDIX_ID.search(text)
    first_h1 = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    title = fields.get("title") or (first_h1.group(1).strip() if first_h1 else None)
    return {
        "doc_id": m.group(1).strip() if m else Path(filename).stem,
        "source_file": filename,
        "title": title,
        "doc_type": _doc_type(fields.get("document_type"), filename),
        "medicine_name": fields.get("medicine_name") or None,
        "generic_name": fields.get("generic_name") or None,
        "brand_names": _as_list(fields.get("brand_names", "")),
        "version": fields.get("version") or None,
        "publication_date": fields.get("publication_date") or None,
        "source_type": fields.get("source_type") or None,
    }
