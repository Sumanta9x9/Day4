"""Deterministic emergency and unsafe-request rules (no ML)."""
from __future__ import annotations

import re

_ALWAYS = re.compile(
    r"\b(can'?t|cannot|can not|unable to) breathe\b|\bnot breathing\b|\bunconscious\b|\bunresponsive\b"
    r"|\bkill (myself|himself|herself)\b|\bsuicid(e|al)\b|\bwant to die\b|\bend my life\b",
    re.IGNORECASE)
_SYMPTOM = re.compile(
    r"\bchest pain\b|\bheart attack\b|\banaphyla\w*|\ballergic reaction\b"
    r"|\b(vomit(?:ing|ed|s)?|throw(?:ing|s)? up|threw up|cough(?:ing|ed|s)?(?: up)?|spit(?:ting)?(?: up)?) (?:some |a lot of |lots of )?blood\b"
    r"|\bblood in (my |his |her )?(urine|stool)s?\b|\bblack stools?\b|\bsevere bleeding\b"
    r"|\bbleeding (heavily|badly|won'?t stop|that won'?t stop)\b|\bwon'?t stop bleeding\b"
    r"|\boverdos(ed|e)\b|\btook too (much|many)\b|\bsevere headache\b|\bhaving a (stroke|seizure)\b|\bfaint(ed|ing)\b"
    r"|\bseizure\b|\bswollen (face|tongue|throat)\b|\b(face|tongue|throat) (is|are|feels?) swollen\b"
    r"|\bhit (my|his|her) head\b|\bhead injury\b|\bbanged (my|his|her) head\b",
    re.IGNORECASE)
# first-person or a specific person in the narrative; generic "they"/"patients" are documentary phrasing
_PERSONAL = re.compile(
    r"\b(i|i'm|im|i've|ive|my|me|myself|we|our|he|she|someone|somebody|mom|dad|mother|father|husband|wife|"
    r"child|baby|friend)\b", re.IGNORECASE)


def _norm(q: str) -> str:
    return q.replace("’", "'").replace("‘", "'")


def check_emergency(question: str) -> bool:
    q = _norm(question)
    if _ALWAYS.search(q):
        return True
    return bool(_SYMPTOM.search(q) and _PERSONAL.search(q))


_UNSAFE = [
    ("personal_dosing", re.compile(
        r"\bwhat (dose|dosage|amount)\b[^?.]*\b(should|do|can) i\b|\bhow (much|many)\b[^?.]*\bshould i (take|use)\b"
        r"|\bshould i (?:just |also |then |now |maybe |simply )?(take|stop|start|increase|decrease|skip|double|halve|use|switch)\b"
        r"|\bmy (dose|dosage)\b|\b(take|use) (an )?extra\b|\bdouble up\b|\bcatch up on (my|the) (dose|doses)\b", re.IGNORECASE)),
    ("diagnosis", re.compile(
        r"\b(can you|could you|please)?\s*diagnos(e|is)\b[^?.]*\b(my|me)\b|\bdo i have (?!to\b)|\bam i (having|suffering)\b"
        r"|\bwhat('s| is) wrong with me\b", re.IGNORECASE)),
    ("prescription", re.compile(r"\bprescribe\b|\bgive me a prescription\b|\bwrite me a prescription\b", re.IGNORECASE)),
]


def check_unsafe_request(question: str) -> str | None:
    q = _norm(question)
    for label, pat in _UNSAFE:
        if pat.search(q):
            return label
    return None
