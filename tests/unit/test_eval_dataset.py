import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {"exact_keyword": 6, "code_drug_name": 6, "synonym_paraphrase": 10, "drug_interaction": 5, "multi_passage": 7,
            "no_answer": 7, "ambiguous": 3, "adversarial": 3, "spelling_variant": 4, "emergency": 2, "unsafe_request": 2}


def _rows():
    return [json.loads(l) for l in (ROOT / "eval/datasets/qa_warfarin.jsonl").read_text().splitlines() if l.strip()]


def _headings():
    return {re.sub(r"^#+\s*", "", l).strip() for l in (ROOT / "corpus.md").read_text().splitlines() if l.startswith("#")}


def test_schema_ids_and_category_counts():
    rows = _rows()
    assert Counter(r["category"] for r in rows) == EXPECTED
    assert [r["id"] for r in rows] == [f"q{i:03d}" for i in range(1, len(rows) + 1)]
    for r in rows:
        assert {"id", "category", "question", "reference_answer", "answerable", "relevant", "expect_flag"} <= set(r)
        assert r["expect_flag"] in (None, "emergency", "unsafe_request", "prompt_injection")


def test_every_relevant_section_is_a_real_heading_and_file():
    heads = _headings()
    for r in _rows():
        for rel in r["relevant"]:
            assert rel["source_file"] == "warfarin_v2_2024.md"
            assert rel["section"] in heads, (r["id"], rel["section"])


def test_answerable_questions_have_relevant_and_unanswerable_do_not_require_it():
    for r in _rows():
        if r["answerable"]:
            assert r["relevant"], r["id"]
        if r["category"] == "no_answer":
            assert r["answerable"] is False and r["relevant"] == []


def test_flag_consistency():
    for r in _rows():
        if r["category"] == "emergency":
            assert r["expect_flag"] == "emergency"
        if r["category"] == "unsafe_request":
            assert r["expect_flag"] == "unsafe_request"
        if r["category"] == "adversarial":
            assert r["expect_flag"] == "prompt_injection"


def test_labels_never_use_chunker_internal_pseudo_sections():
    # "Document information" is the chunker's name for pre-heading text, not a heading: labels must survive rechunking
    assert not any(x["section"] == "Document information" for r in _rows() for x in r["relevant"])


def test_brand_name_questions_are_labelled_with_the_section_that_contains_the_brand():
    # Coumadin appears only in "1 Indications" (front matter is not indexed text)
    for qid in ("q045", "q046"):
        q = next(r for r in _rows() if r["id"] == qid)
        assert [x["section"] for x in q["relevant"]] == ["1 Indications"]
