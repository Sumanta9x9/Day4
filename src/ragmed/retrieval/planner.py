"""Deterministic query planning (no ML): drug detection, typo correction to
known drug names, interaction sub-queries, curated synonym expansion."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..config import ROOT
from ..schemas import Chunk


@dataclass
class QueryPlan:
    original: str
    normalized: str
    drugs: list[str] = field(default_factory=list)
    corrections: dict[str, str] = field(default_factory=dict)
    sub_queries: list[str] = field(default_factory=list)
    expanded_terms: list[str] = field(default_factory=list)
    related_terms: list[str] = field(default_factory=list)
    interaction: bool = False
    dense_text: str = ""
    bm25_text: str = ""


def load_synonyms(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return []
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("groups", [])


def known_drug_names(chunks: list[Chunk]) -> set[str]:
    names: set[str] = set()
    for c in chunks:
        for n in [c.medicine_name, c.generic_name, *c.brand_names]:
            if not n:
                continue
            names.add(n.lower())
            if " " in n.strip():
                names.add(n.split()[0].lower())
    return names


def known_drug_aliases(chunks: list[Chunk]) -> dict[str, str]:
    """name (brand/generic/medicine, lowercase) -> canonical medicine name (lowercase)."""
    out: dict[str, str] = {}
    for c in chunks:
        if not c.medicine_name:
            continue
        canon = c.medicine_name.lower()
        for n in [c.medicine_name, c.generic_name, *c.brand_names]:
            if not n:
                continue
            out[n.lower()] = canon
            if " " in n.strip():
                out.setdefault(n.split()[0].lower(), canon)
    return out


def _find(term: str, text: str) -> re.Match | None:
    return re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, re.IGNORECASE)


def _detect_drugs(lower: str, known: set[str]) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for name in sorted(known, key=len, reverse=True):
        m = _find(name, lower)
        if m and not any(m.start() < e and s < m.end() for s, e, _ in spans):
            spans.append((m.start(), m.end(), name))
    return spans


def plan_query(q: str, known_drugs: "set[str] | dict[str, str]", synonyms: list[dict]) -> QueryPlan:
    normalized = " ".join(q.split())
    plan = QueryPlan(original=q, normalized=normalized)
    if not normalized:
        return plan
    lower = normalized.lower()
    known = {k.lower() for k in known_drugs}
    alias = {k.lower(): v.lower() for k, v in known_drugs.items()} if isinstance(known_drugs, dict) else {}

    found = _detect_drugs(lower, known)
    singles = sorted(n for n in known if " " not in n)
    for m in re.finditer(r"[A-Za-z]{5,}", normalized):
        tok = m.group(0)
        if any(s <= m.start() < e for s, e, _ in found) or tok.lower() in known:
            continue
        close = difflib.get_close_matches(tok.lower(), singles, n=1, cutoff=0.82)
        if close:
            plan.corrections[tok] = close[0]
            found.append((m.start(), m.end(), close[0]))
    found.sort()
    for _, _, name in found:
        canon = alias.get(name, name)  # brand + generic of one drug count once
        if canon not in plan.drugs:
            plan.drugs.append(canon)

    dense = normalized
    for typo, fix in plan.corrections.items():
        dense = re.sub(rf"(?<![\w-]){re.escape(typo)}(?![\w-])", fix, dense)
    plan.dense_text = dense

    plan.interaction = len(plan.drugs) >= 2
    if plan.interaction:
        a, b = plan.drugs[:2]
        plan.sub_queries = [a, b, f"{a} {b}"]

    for g in synonyms:
        anchor = g.get("anchor", "")
        exact = [anchor, *g.get("exact", [])]
        related = list(g.get("related", []))
        hit_exact = any(_find(t, dense) for t in exact if t)
        hit_related = any(_find(t, dense) for t in related)
        if hit_exact:
            plan.expanded_terms += [t for t in exact if t and not _find(t, dense)]
            plan.related_terms += [t for t in related if not _find(t, dense)]
        elif hit_related:
            plan.expanded_terms.append(anchor)
            plan.related_terms += [t for t in related if not _find(t, dense)]
    plan.expanded_terms = list(dict.fromkeys(plan.expanded_terms))
    plan.related_terms = list(dict.fromkeys(plan.related_terms))
    plan.bm25_text = " ".join([dense, *plan.expanded_terms]).strip()
    return plan
