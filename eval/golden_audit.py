"""Golden-set audit: label quality checks that explain 'failures' which are really label problems.

  python -m eval.golden_audit [--threshold 0.5]
Flags (1) near-duplicate questions and (2) answerable questions whose reference answer is also
supported by a section that is NOT labelled relevant (under-labelling unfairly penalises recall).
Heuristics only: every flag needs a human/agent judgement before a label is changed."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from eval.run_eval import load_dataset, relevant_anchors
from ragmed.config import ROOT, load_settings
from ragmed.retrieval.tokenize import tokenize

_FILLER = {"is", "it", "so", "can", "may", "be", "not", "with", "from", "that", "which", "should", "would", "will",
           "does", "do", "document", "documents", "says", "say", "state", "states", "stated"}


def _content(text: str) -> set[str]:
    return {t for t in tokenize(text, stem=True) if t not in _FILLER and len(t) > 2}


def suspect_missing_labels(row: dict, sections: dict[str, str], threshold: float = 0.5) -> list[dict]:
    """Unlabelled sections whose text covers >= threshold of the reference answer's content words."""
    if not row.get("answerable") or not row.get("relevant"):
        return []
    ref = _content(row["reference_answer"])
    if not ref:
        return []
    labelled = relevant_anchors(row)
    out = []
    for anchor, text in sections.items():
        if anchor in labelled:
            continue
        overlap = len(ref & _content(text)) / len(ref)
        if overlap >= threshold:
            out.append({"anchor": anchor, "overlap": round(overlap, 3)})
    return sorted(out, key=lambda o: -o["overlap"])


def near_duplicate_questions(rows: list[dict], threshold: float = 0.7) -> list[tuple[str, str]]:
    sets = [(r["id"], set(tokenize(r["question"], stem=True))) for r in rows]
    pairs = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i][1], sets[j][1]
            if a and b and len(a & b) / len(a | b) >= threshold:
                pairs.append((sets[i][0], sets[j][0]))
    return pairs


def section_texts(raw_dir: Path) -> dict[str, str]:
    from ragmed.ingestion.chunker import chunk_document
    from ragmed.ingestion.pipeline import load_blocks

    s = load_settings()
    texts: dict[str, list[str]] = {}
    searchable: set[str] = set()  # sections with at least one indexed (non-boilerplate) chunk
    for path in sorted(Path(raw_dir).iterdir()):
        if path.is_file():
            blocks, meta = load_blocks(path)
            for c in chunk_document(blocks, meta, s, lambda t: len(t.split())):
                key = f"{c.source_file}#{c.section_path}"
                if c.chunk_type == "parent":
                    texts.setdefault(key, []).append(c.text)
                elif c.chunk_type != "boilerplate":
                    searchable.add(key)
    return {k: "\n".join(v) for k, v in texts.items() if k in searchable}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args(argv)
    rows = load_dataset()
    sections = section_texts(ROOT / load_settings().paths.raw_dir)
    suspects = {r["id"]: s for r in rows if (s := suspect_missing_labels(r, sections, args.threshold))}
    report = {
        "n_questions": len(rows),
        "by_category": dict(Counter(r["category"] for r in rows)),
        "answerable": sum(r["answerable"] for r in rows),
        "label_count_distribution": dict(Counter(len(r["relevant"]) for r in rows if r["answerable"])),
        "near_duplicate_questions": near_duplicate_questions(rows),
        "possible_missing_labels": suspects,
        "labelled_sections_never_used": sorted(set(sections) - {a for r in rows for a in relevant_anchors(r)}),
    }
    d = ROOT / load_settings().paths.eval_reports
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"golden_audit_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "possible_missing_labels"}, indent=1))
    print(f"possible missing labels: {len(suspects)} question(s)")
    for qid, s in suspects.items():
        print(" ", qid, [(o['anchor'].split('#')[1], o['overlap']) for o in s])
    print("report:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
