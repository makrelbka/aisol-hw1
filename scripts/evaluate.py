#!/usr/bin/env python3
"""Evaluate baseline vs structure-aware retrieval on questions.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import (  # noqa: E402
    HIT_K,
    MRR_K,
    aggregate_section_scores,
    evaluate_rankings,
    load_questions,
    load_tree,
    normalize_chunk_scores,
    promote_parents,
    rank_baseline,
    rank_sections,
    sections_by_id,
)

MODEL_NAME = "intfloat/multilingual-e5-small"
TYPES = ("local", "hierarchical", "cross-reference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default=None)
    ap.add_argument("--index", default=str(ROOT / "results" / "index"))
    ap.add_argument("--questions", default=str(ROOT / "questions.json"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    index_dir = Path(args.index)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tree = load_tree(ROOT / "corpus" / "tree.json")
    by_id = sections_by_id(tree["sections"])
    questions = load_questions(args.questions)["questions"]

    chunks = {}
    emb = {}
    for name in ("baseline", "tree"):
        chunks[name] = json.loads((index_dir / f"{name}_chunks.json").read_text(encoding="utf-8"))
        emb[name] = np.load(index_dir / f"{name}_emb.npy")
        if emb[name].shape[0] != len(chunks[name]):
            raise SystemExit(f"{name}: embedding/chunk count mismatch")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(args.model, device=device)
    qtexts = ["query: " + q["question"] for q in questions]
    qemb = model.encode(qtexts, batch_size=32, normalize_embeddings=True,
                        convert_to_numpy=True)

    rankings = {"baseline": {}, "tree": {}}
    for i, q in enumerate(questions):
        sims = emb["baseline"] @ qemb[i]
        b_sids = [c["section_id"] for c in chunks["baseline"]]
        rankings["baseline"][q["id"]] = rank_baseline(
            sims, b_sids, by_id, top_k=MRR_K)

        t_sims = emb["tree"] @ qemb[i]
        t_sids = [c["section_id"] for c in chunks["tree"]]
        t_sims = normalize_chunk_scores(t_sims)
        per_sec = aggregate_section_scores(t_sims, t_sids)
        per_sec = promote_parents(per_sec, by_id)
        rankings["tree"][q["id"]] = rank_sections(per_sec, by_id, top_k=MRR_K)

    metrics = evaluate_rankings(questions, rankings, k_hit=HIT_K, k_mrr=MRR_K)
    (out_dir / "rankings.json").write_text(
        json.dumps({"questions": questions, "rankings": rankings},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps({"model": args.model, "metrics": metrics,
                    "commit": tree["meta"]["commit"]},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def fmt(v):
        return "—" if v is None else f"{v:.3f}"

    rows = []
    header = ["Method"] + [f"Hit@5 {t}" for t in ("all",) + TYPES] + \
             [f"MRR@10 {t}" for t in ("all",) + TYPES]
    for method in ("baseline", "tree"):
        m = metrics[method]
        row = [method, fmt(m["overall"]["hit@5"])]
        row += [fmt(m["by_type"].get(t, {}).get("hit@5")) for t in TYPES]
        row.append(fmt(m["overall"]["mrr@10"]))
        row += [fmt(m["by_type"].get(t, {}).get("mrr@10")) for t in TYPES]
        rows.append(row)
    widths = [max(len(str(r[c])) for r in ([header] + rows)) for c in range(len(header))]
    def line(r):
        return "| " + " | ".join(str(r[c]).ljust(widths[c]) for c in range(len(header))) + " |"
    print(line(header))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        print(line(r))


if __name__ == "__main__":
    main()
