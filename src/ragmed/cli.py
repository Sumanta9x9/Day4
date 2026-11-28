"""CLI: python -m ragmed.cli {split-corpus,ingest}"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ROOT, load_settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ragmed")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split-corpus", help="split a '=== FILE: x ===' paste into files")
    sp.add_argument("src")
    sp.add_argument("dst")
    ig = sub.add_parser("ingest", help="ingest data/raw into the indexes")
    ig.add_argument("raw_dir", nargs="?", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "split-corpus":
        from .ingestion.splitter import split_corpus

        dst = Path(args.dst)
        dst.mkdir(parents=True, exist_ok=True)
        files = split_corpus(Path(args.src).read_text(encoding="utf-8"))
        for name, content in files.items():
            (dst / Path(name).name).write_text(content + "\n", encoding="utf-8")
            print(f"wrote {dst / Path(name).name}")
        return 0

    if args.cmd == "ingest":
        from .indexing.embedder import STEmbedder
        from .ingestion.pipeline import ingest

        s = load_settings()
        emb = STEmbedder(s.dense.model, s.dense.batch_size, s.dense.query_instruction)
        scan = None
        try:
            from .safety.injection import scan_injection as scan
        except ImportError:
            pass
        rep = ingest(args.raw_dir or ROOT / s.paths.raw_dir, s, emb, scan=scan)
        print(f"documents={rep.documents} chunks={rep.chunks} indexed={rep.indexed}")
        for w in rep.warnings:
            print("WARNING:", w)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
