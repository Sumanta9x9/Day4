from ragmed.config import load_settings
from ragmed.ingestion.chunker import chunk_document
from ragmed.ingestion.loaders import load_document
from ragmed.schemas import Block


def _chunks(warfarin, count_tokens):
    blocks, meta = warfarin
    return chunk_document(blocks, meta, load_settings(), count_tokens)


def test_sections_become_parents_with_breadcrumb_children(warfarin, count_tokens):
    chunks = _chunks(warfarin, count_tokens)
    parents = {c.chunk_id: c for c in chunks if c.chunk_type == "parent"}
    kids = [c for c in chunks if c.chunk_type != "parent"]
    assert any("3 Contraindications" == p.section_path for p in parents.values())
    contra = [c for c in kids if c.section_path == "3 Contraindications"]
    assert contra and all(c.breadcrumb == "Warfarin › 3 Contraindications" for c in contra)
    sub = [c for c in kids if c.section_path == "4.1 Hemorrhage"]
    assert sub[0].breadcrumb == "Warfarin › 4 Warnings and precautions › 4.1 Hemorrhage"
    for c in kids:
        assert c.parent_id in parents


def test_interaction_table_is_single_intact_child(warfarin, count_tokens):
    chunks = _chunks(warfarin, count_tokens)
    tables = [c for c in chunks if c.chunk_type == "table" and "Interacting substance" in c.text]
    assert len(tables) == 1
    for drug in ["Ibuprofen", "Aspirin", "Sertraline", "Rifampin", "Metronidazole"]:
        assert drug in tables[0].text


def test_boxed_warning_is_own_warning_chunk(warfarin, count_tokens):
    chunks = _chunks(warfarin, count_tokens)
    w = [c for c in chunks if c.chunk_type == "warning"]
    assert len(w) == 1 and "major or fatal bleeding" in w[0].text


def test_confidence_notes_and_footer_are_boilerplate(warfarin, count_tokens):
    chunks = _chunks(warfarin, count_tokens)
    boiler = [c for c in chunks if c.chunk_type == "boilerplate"]
    assert boiler
    assert any("synthetic corpus categorization" in c.text or "Confidence" in c.breadcrumb for c in boiler)


def test_child_size_limits_and_min_merge(warfarin, count_tokens):
    chunks = _chunks(warfarin, count_tokens)
    for c in chunks:
        if c.chunk_type == "parent":
            continue
        assert c.token_count <= 400
        if c.chunk_type == "text":
            assert c.token_count <= 256
    by_parent = {}
    for c in chunks:
        if c.chunk_type == "text":
            by_parent.setdefault(c.parent_id, []).append(c)
    for kids in by_parent.values():
        if len(kids) > 1:
            assert all(k.token_count >= 50 for k in kids)


def test_overlap_only_inside_a_split_section(count_tokens):
    sentence = lambda i: " ".join(f"w{i}x{j}" for j in range(20)) + "."
    body = " ".join(sentence(i) for i in range(40))
    blocks = [
        Block(kind="heading", text="1 Alpha", level=2, section_number="1", heading="Alpha", source_file="t.md"),
        Block(kind="paragraph", text=body, source_file="t.md"),
        Block(kind="heading", text="2 Beta", level=2, section_number="2", heading="Beta", source_file="t.md"),
        Block(kind="paragraph", text=" ".join(sentence(100 + i) for i in range(15)), source_file="t.md"),
    ]
    meta = {"doc_id": "T-1", "title": "T", "medicine_name": "T", "source_file": "t.md"}
    chunks = chunk_document(blocks, meta, load_settings(), count_tokens)
    alpha = [c for c in chunks if c.section_path == "1 Alpha" and c.chunk_type == "text"]
    assert len(alpha) >= 3
    for a, b in zip(alpha, alpha[1:]):
        tail = set(a.text.split()[-40:])
        assert tail & set(b.text.split()[:40]), "consecutive children of a split section must overlap"
    beta = [c for c in chunks if c.section_path == "2 Beta" and c.chunk_type == "text"]
    assert not (set(alpha[-1].text.split()) & set(beta[0].text.split()))


def test_short_pieces_merge_into_neighbour(count_tokens):
    blocks = [
        Block(kind="heading", text="1 Tiny", level=2, section_number="1", heading="Tiny", source_file="t.md"),
        Block(kind="paragraph", text=" ".join(["alpha"] * 20), source_file="t.md"),
        Block(kind="paragraph", text=" ".join(["beta"] * 20), source_file="t.md"),
    ]
    meta = {"doc_id": "T-2", "title": "T", "medicine_name": "T", "source_file": "t.md"}
    chunks = chunk_document(blocks, meta, load_settings(), count_tokens)
    kids = [c for c in chunks if c.chunk_type == "text"]
    assert len(kids) == 1 and "alpha" in kids[0].text and "beta" in kids[0].text


def test_csv_rows_become_csv_row_chunks(tmp_path, count_tokens):
    p = tmp_path / "interactions.csv"
    p.write_text("drug_a,drug_b,severity\nwarfarin,ibuprofen,major\nsertraline,ibuprofen,moderate\n")
    chunks = chunk_document(load_document(p), {"doc_id": "interactions", "source_file": "interactions.csv"}, load_settings(), count_tokens)
    rows = [c for c in chunks if c.chunk_type == "csv_row"]
    assert len(rows) == 2
    assert rows[0].source_file == "interactions.csv" and rows[0].row == 1
    assert "drug_a: warfarin" in rows[0].text


def test_chunk_ids_deterministic_and_unique(warfarin, count_tokens):
    a, b = _chunks(warfarin, count_tokens), _chunks(warfarin, count_tokens)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)


def test_faq_documents_one_block_per_chunk(count_tokens):
    blocks = [
        Block(kind="heading", text="Missed dose", level=2, heading="Missed dose", source_file="faq.md"),
        Block(kind="paragraph", text="Q: What if I miss a dose? A: Ask a healthcare professional.", source_file="faq.md"),
        Block(kind="paragraph", text="Q: Can I take it with food? A: The label says with or without food.", source_file="faq.md"),
    ]
    meta = {"doc_id": "FAQ-1", "title": "FAQ", "doc_type": "faq", "source_file": "faq.md"}
    chunks = chunk_document(blocks, meta, load_settings(), count_tokens)
    faq = [c for c in chunks if c.chunk_type == "faq"]
    assert len(faq) == 2 and "miss a dose" in faq[0].text and "with food" in faq[1].text
