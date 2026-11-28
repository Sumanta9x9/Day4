"""Regex PII scrub for outbound prompts and logs.

LIMITATION: regex cannot detect personal names or free-text identifiers; this
reduces but does not remove PHI risk. Synthetic data only until reviewed."""
from __future__ import annotations

import re

_RULES: list[tuple[str, re.Pattern]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("mrn", re.compile(r"\b(?:MRN|medical record(?: number)?|patient id)\s*[:#]?\s*\d{4,}\b", re.IGNORECASE)),
    ("dob", re.compile(r"\b(?:dob|date of birth|born(?: on)?)\b[^0-9\n]{0,15}(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})",
                       re.IGNORECASE)),
    ("phone", re.compile(r"(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\b\d{3})[\s.-]?\d{3}[\s.-]\d{4}\b")),
]


def scrub_pii(text: str) -> tuple[str, list[str]]:
    kinds: list[str] = []
    for kind, pat in _RULES:
        text, n = pat.subn(f"[REDACTED:{kind}]", text)
        if n:
            kinds.append(kind)
    return text, kinds
