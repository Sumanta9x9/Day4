"""Sparse tokenizer. Keeps codes/dosages whole, never drops negations,
never stems protected terms or tokens containing digits/punctuation."""
from __future__ import annotations

import re

import snowballstemmer

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an the of and or to in on at for is are was were be been by as it this that".split()
)  # deliberately excludes no / not / nor / without / never
_stemmer = snowballstemmer.stemmer("porter")


def tokenize(text: str, protected: frozenset[str] = frozenset(), stem: bool = True) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOPWORDS:
            continue
        if stem and tok not in protected and tok.isalpha():
            tok = _stemmer.stemWord(tok)
        out.append(tok)
    return out
