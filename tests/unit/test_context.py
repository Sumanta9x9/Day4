from ragmed.generation.context import build_context
from ragmed.schemas import Chunk

wc = lambda t: len(t.split())


def _kid(cid, text, parent="P1", section="3 Contraindications"):
    return Chunk(chunk_id=cid, doc_id="D", parent_id=parent, text=text, section_path=section,
                 breadcrumb=f"W › {section}", source_file="f.md", version="2.0", publication_date="2024-09-16",
                 token_count=wc(text))


def _parent(pid, text, section="3 Contraindications"):
    return Chunk(chunk_id=pid, doc_id="D", text=text, section_path=section, chunk_type="parent", token_count=wc(text))


def test_expands_to_parent_when_it_fits():
    kid = _kid("k1", "short child")
    chunks = {"P1": _parent("P1", "short child plus the rest of the whole section"), "k1": kid}
    ev = build_context([(kid, 0.9)], chunks, 100, wc)
    assert ev[0].text.startswith("short child plus the rest") and ev[0].chunk_id == "k1"
    assert ev[0].citation_key == "D#3 Contraindications"


def test_falls_back_to_child_when_parent_too_big():
    kid = _kid("k1", "short child")
    chunks = {"P1": _parent("P1", " ".join(["w"] * 50)), "k1": kid}
    assert build_context([(kid, 0.9)], chunks, 10, wc)[0].text == "short child"


def test_budget_never_exceeded_and_shared_parent_once():
    a, b = _kid("a", "alpha one two three"), _kid("b", "beta four five six")
    c = _kid("c", " ".join(["x"] * 30), parent="P2", section="5 Adverse reactions")
    chunks = {"P1": _parent("P1", "alpha one two three beta four five six"), "P2": _parent("P2", " ".join(["x"] * 60), "5 Adverse reactions")}
    ev = build_context([(a, 0.9), (b, 0.8), (c, 0.7)], chunks, 45, wc)
    assert sum(e.tokens for e in ev) <= 45
    assert [e.chunk_id for e in ev].count("b") == 0  # same parent as 'a', included once
    assert ev[0].doc_id == "D"


def test_oversized_first_chunk_is_truncated_not_dropped():
    kid = _kid("k1", " ".join(["w"] * 40))
    ev = build_context([(kid, 0.9)], {"k1": kid}, 10, wc)
    assert len(ev) == 1 and ev[0].tokens <= 10


def test_empty_input():
    assert build_context([], {}, 100, wc) == []
