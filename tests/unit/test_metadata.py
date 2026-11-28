from pathlib import Path

from ragmed.ingestion.splitter import split_corpus
from ragmed.ingestion.cleaner import clean_markdown
from ragmed.ingestion.metadata import extract_metadata

CORPUS = Path(__file__).resolve().parents[2] / "corpus.md"


def _meta():
    name, raw = next(iter(split_corpus(CORPUS.read_text(encoding="utf-8")).items()))
    return extract_metadata(clean_markdown(raw), name)


def test_metadata_from_collapsed_front_matter():
    m = _meta()
    assert m["medicine_name"] == "Warfarin"
    assert m["generic_name"] == "Warfarin sodium"
    assert m["brand_names"] == ["Coumadin", "Jantoven"]
    assert m["version"] == "2.0"
    assert m["publication_date"] == "2024-09-16"
    assert m["title"].startswith("Warfarin")


def test_metadata_doc_id_from_appendix_table():
    assert _meta()["doc_id"] == "TEST-WARF-PI-002"


def test_metadata_missing_values_are_none_not_guessed():
    m = extract_metadata("# Untitled\n\nSome text.", "notes.md")
    assert m["medicine_name"] is None
    assert m["version"] is None
    assert m["doc_id"] == "notes"
