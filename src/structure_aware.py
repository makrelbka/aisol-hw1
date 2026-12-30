#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from config import (
    CHUNK_WORDS,
    DATA_DIR,
    DECAY_WEIGHTS,
    INDEX_DIR,
    MODEL_NAME,
    MRR_K,
    OVERLAP_WORDS,
    PROMOTE_MIN_CHILDREN,
    PROMOTE_MIN_FRACTION,
    PROMOTE_OTHER_WEIGHT,
    PROMOTE_TOP_N,
    encode,
    load_model,
    load_tree,
    rank_sections,
    windows,
    words,
)


def chunk_tree(sections, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    chunks = []
    by_id = {s["id"]: s for s in sections}
    for sec in sections:
        if not words(sec["text"]):
            continue
        path = [sec["title"]]
        cur = sec
        while cur["parent"]:
            cur = by_id[cur["parent"]]
            path.append(cur["title"])
        prefix = " / ".join(reversed(path))
        full_words = words(prefix + "\n" + sec["text"])
        for idx, win in enumerate(windows(full_words, chunk_words, overlap_words)):
            chunks.append({
                "chunk_id": f"tree:{sec['id']}:{idx}",
                "section_id": sec["id"],
                "text": " ".join(win),
            })
    return chunks


def normalize_chunk_scores(chunk_scores, mode="z"):
    xs = [float(x) for x in chunk_scores]
    if mode == "raw":
        return xs
    if mode != "z":
        raise ValueError(f"unknown score normalization mode: {mode}")
    if not xs:
        return []
    mu = sum(xs) / len(xs)
    var = sum((x - mu) ** 2 for x in xs) / len(xs)
    sd = var ** 0.5
    if sd == 0:
        return [0.0] * len(xs)
    return [max(0.0, (x - mu) / sd) for x in xs]


def aggregate_section_scores(chunk_scores, chunk_section_ids,
                             weights=DECAY_WEIGHTS):
    per = defaultdict(list)
    for score, sid in zip(chunk_scores, chunk_section_ids):
        per[sid].append(float(score))
    scores = {}
    for sid, vals in per.items():
        vals.sort(reverse=True)
        scores[sid] = sum(w * v for w, v in zip(weights, vals))
    return scores


def promote_parents(section_scores, sections_by_id_map,
                    top_n=PROMOTE_TOP_N,
                    min_children=PROMOTE_MIN_CHILDREN,
                    min_fraction=PROMOTE_MIN_FRACTION,
                    other_weight=PROMOTE_OTHER_WEIGHT,
                    require_own_chunks=False,
                    min_own_words=0,
                    allow_root=False):
    ranked = sorted(section_scores.items(),
                    key=lambda kv: (-kv[1], sections_by_id_map[kv[0]]["order"]))
    ranked = ranked[:top_n]
    by_parent = defaultdict(lambda: {})
    for sid, score in ranked:
        parent = sections_by_id_map[sid]["parent"]
        if parent is None:
            continue
        by_parent[parent][sid] = score
    new_scores = dict(section_scores)
    for pid, kids in by_parent.items():
        parent = sections_by_id_map[pid]
        if parent["level"] == 0 and not allow_root:
            continue
        own_text = parent.get("text", "")
        if require_own_chunks and not own_text.strip():
            continue
        if len(own_text.split()) < min_own_words:
            continue
        total_children = len(parent["children"])
        if total_children == 0:
            continue
        if len(kids) >= min_children and len(kids) >= min_fraction * total_children:
            vals = sorted(kids.values(), reverse=True)
            promoted = vals[0] + other_weight * sum(vals[1:])
            new_scores[pid] = max(new_scores.get(pid, 0.0), promoted)
    return new_scores


def expand_cross_references(section_scores, sections_by_id_map,
                            top_n=PROMOTE_TOP_N, mode="max", weight=0.25):
    if mode not in ("max", "mean"):
        raise ValueError(f"unknown cross-reference mode: {mode}")
    ranked = sorted(section_scores.items(),
                    key=lambda kv: (-kv[1], sections_by_id_map[kv[0]]["order"]))
    per_target = defaultdict(list)
    for sid, score in ranked[:top_n]:
        for target in sections_by_id_map[sid].get("out_links", []):
            if target in sections_by_id_map and target != sid:
                per_target[target].append(float(score))
    new_scores = dict(section_scores)
    for target, vals in per_target.items():
        agg = max(vals) if mode == "max" else sum(vals) / len(vals)
        new_scores[target] = new_scores.get(target, 0.0) + weight * agg
    return new_scores


def rank_tree_query(qvec, tree_emb, chunk_section_ids, sections_by_id_map,
                    norm="z", promote_kwargs=None, crossref_mode="off",
                    crossref_weight=0.25,
                    crossref_top_n=PROMOTE_TOP_N, top_k=MRR_K):
    sims = tree_emb @ qvec
    scores_arr = normalize_chunk_scores(sims, mode=norm)
    scores = aggregate_section_scores(scores_arr, chunk_section_ids)
    if crossref_mode != "off":
        scores = expand_cross_references(
            scores, sections_by_id_map, top_n=crossref_top_n,
            mode=crossref_mode, weight=crossref_weight)
    scores = promote_parents(scores, sections_by_id_map, **(promote_kwargs or {}))
    return rank_sections(scores, sections_by_id_map, top_k=top_k)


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

    chunks = chunk_tree(sections)
    (out / "tree_chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

    model, device = load_model(args.model, args.device)
    print(f"model={args.model} device={device} tree_chunks={len(chunks)}",
          flush=True)
    t0 = time.time()
    emb = encode(model, ["passage: " + c["text"] for c in chunks],
                 show_progress_bar=True)
    np.save(out / "tree_emb.npy", emb.astype("float32"))

    meta = {
        "model": args.model,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "commit": tree["meta"]["commit"],
    }
    (out / "tree_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"tree: shape={emb.shape} time={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
