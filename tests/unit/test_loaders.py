from pathlib import Path

from ragmed.ingestion.splitter import split_corpus
from ragmed.ingestion.cleaner import clean_markdown
from ragmed.ingestion.loaders import load_document

CORPUS = Path(__file__).resolve().parents[2] / "corpus.md"


def _write_corpus_doc(tmp_path):
    name, raw = next(iter(split_corpus(CORPUS.read_text(encoding="utf-8")).items()))
    p = tmp_path / name
    p.write_text(clean_markdown(raw), encoding="utf-8")
    return p


def test_markdown_numbered_headings_detected(tmp_path):
    blocks = load_document(_write_corpus_doc(tmp_path))
    heads = {(b.section_number, b.heading) for b in blocks if b.kind == "heading"}
    assert ("3", "Contraindications") in heads
    assert ("4.4", "Drug interactions") in heads


def test_markdown_tables_are_single_blocks(tmp_path):
    blocks = load_document(_write_corpus_doc(tmp_path))
    tables = [b for b in blocks if b.kind == "table" and "Ibuprofen" in b.text]
    assert len(tables) == 1
    assert "Rifampin" in tables[0].text and "Metronidazole" in tables[0].text


def test_boxed_warning_becomes_warning_block(tmp_path):
    blocks = load_document(_write_corpus_doc(tmp_path))
    w = [b for b in blocks if b.kind == "warning"]
    assert len(w) == 1
    assert "major or fatal bleeding" in w[0].text and "╔" not in w[0].text


def test_csv_one_block_per_row_with_row_number(tmp_path):
    p = tmp_path / "interactions.csv"
    p.write_text("drug_a,drug_b,severity\nwarfarin,ibuprofen,major\nsertraline,ibuprofen,moderate\n")
    blocks = load_document(p)
    assert [b.kind for b in blocks] == ["csv_row", "csv_row"]
    assert blocks[0].row == 1 and blocks[1].row == 2
    assert blocks[0].text == "drug_a: warfarin | drug_b: ibuprofen | severity: major"


def test_lines_starting_with_hash_that_are_not_headings_do_not_hang():
    import signal

    from ragmed.ingestion.loaders import parse_markdown

    def _timeout(*_):
        raise TimeoutError("parse_markdown hung")

    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(5)
    try:
        blocks = parse_markdown("hello\n\n#1 priority\n#tag here\n####### seven\n\n## 3 Real heading\n\nbody text\n", "x.md")
    finally:
        signal.alarm(0)
    text = " ".join(b.text for b in blocks)
    assert "#1 priority" in text and "#tag here" in text and "####### seven" in text
    assert [b.heading for b in blocks if b.kind == "heading"] == ["Real heading"]
