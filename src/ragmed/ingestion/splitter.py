"""Split a chat-paste corpus ('=== FILE: name ===' delimiters) into files."""
from __future__ import annotations

import re

_DELIM = re.compile(r"^=== FILE:\s*(.+?)\s*===\s*$", re.MULTILINE)


def split_corpus(text: str) -> dict[str, str]:
    matches = list(_DELIM.finditer(text))
    files: dict[str, str] = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        name = m.group(1).replace("\\_", "_")
        files[name] = text[m.end():end].strip()
    return files
