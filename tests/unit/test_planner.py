from ragmed.retrieval.planner import plan_query, known_drug_names, known_drug_aliases, load_synonyms
from ragmed.schemas import Chunk

KNOWN = {"warfarin", "ibuprofen", "coumadin", "sertraline"}
SYN = load_synonyms("config/synonyms.yaml")


def test_interaction_question_yields_three_subqueries():
    p = plan_query("Can warfarin and ibuprofen be taken together?", KNOWN, SYN)
    assert p.interaction is True
    assert p.drugs == ["warfarin", "ibuprofen"]
    assert p.sub_queries == ["warfarin", "ibuprofen", "warfarin ibuprofen"]


def test_single_drug_has_no_subqueries():
    p = plan_query("What are the side effects of warfarin?", KNOWN, SYN)
    assert p.drugs == ["warfarin"] and p.sub_queries == [] and p.interaction is False


def test_hcp_expands_exact_and_marks_related_separately():
    p = plan_query("What is another term for HCP?", KNOWN, SYN)
    assert {"healthcare professional", "health professional"} <= set(p.expanded_terms)
    assert {"clinician", "doctor"} <= set(p.related_terms)
    assert "clinician" not in p.expanded_terms and "doctor" not in p.expanded_terms


def test_related_term_query_expands_to_anchor_only():
    p = plan_query("when should I see a doctor", KNOWN, SYN)
    assert "healthcare professional" in p.expanded_terms
    assert "doctor" not in p.expanded_terms


def test_typo_is_corrected_to_known_drug_only():
    p = plan_query("warfrin bleeding", KNOWN, SYN)
    assert p.corrections == {"warfrin": "warfarin"}
    assert "warfarin" in p.dense_text and "warfarin" in p.bm25_text
    q = plan_query("warning about bleeding", KNOWN, SYN)
    assert q.corrections == {}


def test_whitespace_normalised_and_empty_ok():
    assert plan_query("  a \n\t b  ", KNOWN, SYN).normalized == "a b"
    p = plan_query("", KNOWN, SYN)
    assert p.normalized == "" and p.sub_queries == []


def test_known_drug_names_from_chunks():
    c = Chunk(chunk_id="1", doc_id="D", text="t", medicine_name="Warfarin", generic_name="Warfarin sodium",
              brand_names=["Coumadin", "Jantoven"])
    names = known_drug_names([c])
    assert {"warfarin", "warfarin sodium", "coumadin", "jantoven"} <= names
    assert "sodium" not in names


ALIASES = {"warfarin": "warfarin", "coumadin": "warfarin", "warfarin sodium": "warfarin", "ibuprofen": "ibuprofen"}


def test_brand_and_generic_of_one_drug_are_not_an_interaction():
    p = plan_query("What is Coumadin (warfarin) used for?", ALIASES, SYN)
    assert p.drugs == ["warfarin"] and p.interaction is False and p.sub_queries == []


def test_brand_plus_other_drug_is_an_interaction_with_canonical_names():
    p = plan_query("Can Coumadin and ibuprofen be taken together?", ALIASES, SYN)
    assert p.drugs == ["warfarin", "ibuprofen"] and p.sub_queries == ["warfarin", "ibuprofen", "warfarin ibuprofen"]


def test_known_drug_aliases_map_brand_and_generic_to_medicine_name():
    c = Chunk(chunk_id="1", doc_id="D", text="t", medicine_name="Warfarin", generic_name="Warfarin sodium",
              brand_names=["Coumadin", "Jantoven"])
    a = known_drug_aliases([c])
    assert a["coumadin"] == "warfarin" and a["jantoven"] == "warfarin" and a["warfarin sodium"] == "warfarin"
    assert a["warfarin"] == "warfarin" and "sodium" not in a
