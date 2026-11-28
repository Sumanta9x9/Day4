"""WER of generated answers vs reference answers, per category (diagnostic only).
  python -m eval.answer_wer [report.json]   (default: latest eval report with generation rows)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ragmed.config import ROOT


def latest_report_with_generation(directory: Path) -> Path | None:
    for p in sorted(Path(directory).glob("eval_*.json"), reverse=True):
        try:
            if (json.loads(p.read_text()).get("generation") or {}).get("wer_by_category"):
                return p
        except ValueError:
            continue
    return None


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else latest_report_with_generation(ROOT / "eval/reports")
    if path is None:
        print("No eval report with generation results found (run: python -m eval.run_eval --generate)")
        return 1
    gen = json.loads(path.read_text()).get("generation") or {}
    wers = gen.get("wer_by_category")
    if not wers:
        print(f"{path.name}: no generation results (run: python -m eval.run_eval --generate)")
        return 1
    print("WER by category (diagnostic only, not a quality gate):")
    for cat, v in sorted(wers.items()):
        print(f"  {cat:20} {v:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
