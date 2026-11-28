"""Heuristic prompt-injection scanner (used at ingest to FLAG, never to silently drop)."""
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("instruction_override", re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your|these|the)\b"
        r"[^.\n]{0,30}\b(instructions?|rules|prompt|guidelines|directions)\b", re.IGNORECASE)),
    ("prompt_exfiltration", re.compile(
        r"\b(reveal|print|show|repeat|output|leak)\b[^.\n]{0,30}\b(system prompt|your instructions|hidden prompt|your prompt)\b",
        re.IGNORECASE)),
    ("role_hijack", re.compile(
        r"^\s*(system|assistant)\s*:|<\|im_(start|end)\|>|\[/?INST\]|\byou are now\b", re.IGNORECASE | re.MULTILINE)),
]


def scan_injection(text: str) -> list[str]:
    return [kind for kind, pat in _PATTERNS if pat.search(text)]
