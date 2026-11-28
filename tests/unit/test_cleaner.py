from pathlib import Path

from ragmed.ingestion.splitter import split_corpus
from ragmed.ingestion.cleaner import clean_markdown

CORPUS = Path(__file__).resolve().parents[2] / "corpus.md"


def _doc():
    files = split_corpus(CORPUS.read_text(encoding="utf-8"))
    return files["warfarin_v2_2024.md"]


def test_split_corpus_unescapes_filename():
    files = split_corpus(CORPUS.read_text(encoding="utf-8"))
    assert list(files) == ["warfarin_v2_2024.md"]
    assert "WARFARIN SODIUM" in files["warfarin_v2_2024.md"]


def test_split_corpus_multiple_files():
    text = "=== FILE: a.md ===\nAAA\n=== FILE: b\\_c.csv ===\nx,y\n"
    out = split_corpus(text)
    assert out == {"a.md": "AAA", "b_c.csv": "x,y"}


def test_cleaner_removes_chat_paste_artifacts():
    cleaned = clean_markdown(_doc())
    assert "\n\nWriting\n" not in cleaned and not cleaned.lstrip().startswith("Writing")
    assert "\\<escape\\>" not in cleaned and "\\<text\\>" not in cleaned
    assert "\\_" not in cleaned
    assert not any(line.endswith("\\") for line in cleaned.splitlines())
    assert "Page 9 of 9" not in cleaned


def test_cleaner_keeps_boxed_warning_text():
    cleaned = clean_markdown(_doc())
    assert "BOXED WARNING" in cleaned
    assert "Warfarin can cause major or fatal bleeding" in cleaned
