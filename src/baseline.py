#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config import (
    CHUNK_WORDS,
    DATA_DIR,
    INDEX_DIR,
    MODEL_NAME,
    MRR_K,
    OVERLAP_WORDS,
    encode,
    load_model,
    load_tree,
    rank_sections,
    windows,
    words,
)


def chunk_baseline(sections, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    chunks = []
    by_page = {}
    for sec in sections:
        by_page.setdefault(sec["page"], []).append(sec)
    for page in sorted(by_page):
        tokens = []
        for sec in by_page[page]:
            if sec["level"] > 0:
                for w in words("## " + sec["title"]):
                    tokens.append((w, sec["id"]))
            for w in words(sec["text"]):
                tokens.append((w, sec["id"]))
        for idx, win in enumerate(windows(tokens, chunk_words, overlap_words)):
            counts = {}
            first_pos = {}
            for pos, (_, sid) in enumerate(win):
                counts[sid] = counts.get(sid, 0) + 1
                first_pos.setdefault(sid, pos)
            best = max(counts, key=lambda sid: (counts[sid], -first_pos[sid]))
            chunks.append({
                "chunk_id": f"baseline:{page}:{idx}",
                "section_id": best,
                "text": " ".join(w for w, _ in win),
            })
    return chunks


def rank_baseline(scores, chunk_section_ids, sections_by_id_map, top_k=MRR_K):
    best = {}
    for score, sid in zip(scores, chunk_section_ids):
        if sid not in best or score > best[sid]:
            best[sid] = float(score)
    return rank_sections(best, sections_by_id_map, top_k=top_k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(INDEX_DIR))
    args = ap.parse_args()

    import numpy as np

    tree = load_tree(DATA_DIR / "tree.json")
    sections = tree["sections"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    chunks = chunk_baseline(sections)
    (out / "baseline_chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

    model, device = load_model(args.model, args.device)
    print(f"model={args.model} device={device} baseline_chunks={len(chunks)}",
          flush=True)
    t0 = time.time()
    emb = encode(model, ["passage: " + c["text"] for c in chunks],
                 show_progress_bar=True)
    np.save(out / "baseline_emb.npy", emb.astype("float32"))

    meta = {
        "model": args.model,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "commit": tree["meta"]["commit"],
    }
    (out / "baseline_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"baseline: shape={emb.shape} time={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
