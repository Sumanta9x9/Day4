"""Remove chat-paste artifacts. Never removes warning or boxed-warning text."""
from __future__ import annotations

import re

_TAGS = re.compile(r"\\?</?(?:escape|text)\\?>")
_PAGE_LINE = re.compile(r"^\s*Page \d+ of \d+\s*$", re.MULTILINE)
_REPEATED_HEADER = re.compile(r"^\s*\*\*Repeated document header:\*\*.*$", re.MULTILINE)
_LEADING_JUNK = re.compile(r"\A\s*Writing\s*\n")
_TRAILING_BACKSLASH = re.compile(r"\\[ \t]*$", re.MULTILINE)


def clean_markdown(text: str) -> str:
    text = _TAGS.sub("", text)
    text = _LEADING_JUNK.sub("", text)
    text = text.replace("\\_", "_").replace("\\<", "<").replace("\\>", ">")
    text = _TRAILING_BACKSLASH.sub("", text)
    text = _PAGE_LINE.sub("", text)
    text = _REPEATED_HEADER.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"
