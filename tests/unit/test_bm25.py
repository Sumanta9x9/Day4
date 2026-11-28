from ragmed.config import load_settings
from ragmed.retrieval.bm25 import BM25Index
from ragmed.schemas import Chunk


def _c(cid, text, doc="D1", medicine="Warfarin", brands=None, section="1 Indications"):
    return Chunk(chunk_id=cid, doc_id=doc, text=text, breadcrumb=f"{medicine} › {section}",
                 section_path=section, medicine_name=medicine, brand_names=brands or [], source_file="f.md")


def _index():
    idx = BM25Index(load_settings().bm25)
    idx.build([
        _c("a", "Warfarin metabolism involves CYP2C9 for the S-enantiomer."),
        _c("b", "Storage: keep tablets at room temperature away from moisture."),
        _c("c", "Reference TEST-WARF-PI-002 version 2.0 published 2024.", doc="D2"),
        _c("d", "Do not use in patients with active bleeding.", brands=["Coumadin"]),
    ])
    return idx


def test_exact_code_query_ranks_matching_chunk_first():
    assert _index().search("CYP2C9", 3)[0][0] == "a"
    assert _index().search("TEST-WARF-PI-002", 3)[0][0] == "c"


def test_brand_name_matches_even_if_absent_from_body():
    assert _index().search("Coumadin", 3)[0][0] == "d"


def test_negation_is_searchable():
    assert _index().search("not bleeding", 3)[0][0] == "d"


def test_where_filter_restricts_results():
    hits = _index().search("warfarin", 5, where={"doc_id": "D2"})
    assert [h[0] for h in hits] == ["c"]


def test_no_match_returns_empty_and_size_counts_chunks():
    idx = _index()
    assert idx.search("zzzzqqq", 3) == []
    assert idx.size == 4
