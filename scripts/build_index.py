#!/usr/bin/env python3
"""Build chunk indexes and E5 embeddings for both retrieval modes."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import (  # noqa: E402
    CHUNK_WORDS,
    OVERLAP_WORDS,
    chunk_baseline,
    chunk_tree,
    load_tree,
)

MODEL_NAME = "intfloat/multilingual-e5-small"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "index"))
    args = ap.parse_args()

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    tree = load_tree(ROOT / "corpus" / "tree.json")
    sections = tree["sections"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    baseline = chunk_baseline(sections)
    tree_chunks = chunk_tree(sections)
    (out / "baseline_chunks.json").write_text(
        json.dumps(baseline, ensure_ascii=False), encoding="utf-8")
    (out / "tree_chunks.json").write_text(
        json.dumps(tree_chunks, ensure_ascii=False), encoding="utf-8")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"model={args.model} device={device} baseline_chunks={len(baseline)} "
          f"tree_chunks={len(tree_chunks)}", flush=True)
    model = SentenceTransformer(args.model, device=device)

    for name, chunks in (("baseline", baseline), ("tree", tree_chunks)):
        t0 = time.time()
        texts = ["passage: " + c["text"] for c in chunks]
        emb = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        np.save(out / f"{name}_emb.npy", emb.astype("float32"))
        print(f"{name}: shape={emb.shape} time={time.time() - t0:.1f}s", flush=True)

    meta = {
        "model": args.model,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "commit": tree["meta"]["commit"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("index built in", out)


if __name__ == "__main__":
    main()
