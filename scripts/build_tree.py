#!/usr/bin/env python3
"""Build corpus/tree.json from the pinned omp.sh/docs .mdx corpus."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import build_tree  # noqa: E402


def main():
    corpus_dir = ROOT / "corpus"
    commit = (corpus_dir / "COMMIT").read_text().strip() if (corpus_dir / "COMMIT").exists() else ""
    sections = build_tree(corpus_dir)
    meta = {
        "source": "https://github.com/can1357/oh-my-pi",
        "site": "https://omp.sh/docs",
        "commit": commit,
        "pages_dir": "site/src/routes/docs/pages",
        "license": "MIT",
        "pages": len({s["page"] for s in sections}),
        "sections": len(sections),
    }
    out = {"meta": meta, "sections": sections}
    out_path = corpus_dir / "tree.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}: {meta['pages']} pages, {meta['sections']} sections")


if __name__ == "__main__":
    main()
