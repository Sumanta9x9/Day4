from eval.golden_audit import near_duplicate_questions, suspect_missing_labels

ROW = {"id": "q1", "answerable": True, "question": "Is warfarin safe in pregnancy?",
       "reference_answer": "Warfarin crosses the placenta and may cause fetal harm, so it is generally contraindicated in pregnancy.",
       "relevant": [{"source_file": "a.md", "section": "3 Contraindications"}]}
SECTIONS = {
    "a.md#3 Contraindications": "Warfarin is generally contraindicated during pregnancy.",
    "a.md#4.7 Pregnancy": "Warfarin crosses the placenta and may cause fetal harm, including fetal bleeding and embryopathy.",
    "a.md#9 Storage": "Store tablets at controlled room temperature away from heat and moisture.",
}


def test_flags_unlabelled_section_that_supports_the_reference_answer():
    out = suspect_missing_labels(ROW, SECTIONS, threshold=0.5)
    assert [o["anchor"] for o in out] == ["a.md#4.7 Pregnancy"] and out[0]["overlap"] >= 0.5


def test_labelled_sections_and_unrelated_sections_are_never_flagged():
    anchors = [o["anchor"] for o in suspect_missing_labels(ROW, SECTIONS, threshold=0.1)]
    assert "a.md#3 Contraindications" not in anchors and "a.md#9 Storage" not in anchors


def test_unanswerable_rows_are_skipped():
    assert suspect_missing_labels({**ROW, "answerable": False}, SECTIONS) == []


def test_near_duplicate_questions_found_and_distinct_ones_not():
    rows = [{"id": "a", "question": "What are the contraindications of warfarin?"},
            {"id": "b", "question": "What are warfarin contraindications?"},
            {"id": "c", "question": "How should warfarin be stored?"}]
    assert near_duplicate_questions(rows, threshold=0.6) == [("a", "b")]


def test_section_texts_exclude_boilerplate_sections(project_root):
    from eval.golden_audit import section_texts
    keys = section_texts(project_root / "data" / "raw")
    assert "warfarin_v2_2024.md#3 Contraindications" in keys
    assert not any("Confidence notes" in k for k in keys)
