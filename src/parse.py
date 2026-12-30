#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from config import DATA_DIR
from pg_sgml import parse_corpus


def build_tree(corpus_dir: Path):
    return parse_corpus(corpus_dir)


def main():
    corpus_dir = DATA_DIR
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    sections = build_tree(corpus_dir)
    meta = {
        "source": manifest["repo"],
        "docs_site": manifest["docs_site"],
        "tag": manifest["tag"],
        "commit": manifest["commit"],
        "corpus": manifest["source"],
        "pages": len({s["page"] for s in sections}),
        "sections": len(sections),
        "out_links": sum(len(s["out_links"]) for s in sections),
    }
    out = {"meta": meta, "sections": sections}
    out_path = corpus_dir / "tree.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}: {meta['pages']} pages, {meta['sections']} sections")


if __name__ == "__main__":
    main()
