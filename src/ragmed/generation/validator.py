"""Post-generation checks in code (not by the LLM)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..schemas import Evidence

_CITE = re.compile(r"\[([^\[\]#\n]+#[^\[\]\n]+)\]")

REFUSAL_TEMPLATE = (
    "Insufficient evidence: I could not produce an answer that is fully supported by the documents in the "
    "knowledge base. This service provides general documented information only. Please speak with a healthcare "
    "professional, such as a pharmacist or doctor, for advice about your situation."
)


@dataclass
class ValidationResult:
    ok: bool
    cited: list[Evidence] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    insufficient: bool = False


def validate_citations(answer: str, evidence: list[Evidence]) -> ValidationResult:
    by_key = {e.citation_key.lower(): e for e in evidence}
    cited: list[Evidence] = []
    invalid: list[str] = []
    for key in dict.fromkeys(m.strip() for m in _CITE.findall(answer)):
        ev = by_key.get(key.lower())
        (cited if ev else invalid).append(ev if ev else key)
    insufficient = "insufficient evidence" in answer.lower()[:200]
    ok = not invalid and (bool(cited) or insufficient)
    return ValidationResult(ok=ok, cited=cited, invalid=invalid, insufficient=insufficient)
