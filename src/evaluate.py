#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from baseline import rank_baseline
from config import (
    DATA_DIR,
    HIT_K,
    INDEX_DIR,
    MODEL_NAME,
    MRR_K,
    QUESTIONS_FILE,
    RESULTS_DIR,
    encode,
    load_model,
    load_questions,
    load_tree,
    sections_by_id,
)
from metrics import evaluate_rankings
from structure_aware import rank_tree_query

TYPES = ("local", "hierarchical", "cross-reference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default=None)
    ap.add_argument("--index", default=str(INDEX_DIR))
    ap.add_argument("--questions", default=str(QUESTIONS_FILE))
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--norm", choices=("z", "raw"), default="z")
    ap.add_argument("--promote-require-own-chunks", action="store_true")
    ap.add_argument("--promote-min-own-words", type=int, default=0)
    ap.add_argument("--promote-allow-root", action="store_true")
    ap.add_argument("--crossref-mode", choices=("off", "max", "mean"), default="off")
    ap.add_argument("--crossref-weight", type=float, default=0.25)
    args = ap.parse_args()

    import numpy as np

    index_dir = Path(args.index)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tree = load_tree(DATA_DIR / "tree.json")
    by_id = sections_by_id(tree["sections"])
    questions = load_questions(args.questions)["questions"]

    chunks = {}
    emb = {}
    for name in ("baseline", "tree"):
        chunks[name] = json.loads((index_dir / f"{name}_chunks.json").read_text(encoding="utf-8"))
        emb[name] = np.load(index_dir / f"{name}_emb.npy")
        if emb[name].shape[0] != len(chunks[name]):
            raise SystemExit(f"{name}: embedding/chunk count mismatch")

    model, _device = load_model(args.model, args.device)
    qtexts = ["query: " + q["question"] for q in questions]
    qemb = encode(model, qtexts)

    promote_kwargs = {
        "require_own_chunks": args.promote_require_own_chunks,
        "min_own_words": args.promote_min_own_words,
        "allow_root": args.promote_allow_root,
    }
    config = {
        "norm": args.norm,
        "promote": promote_kwargs,
        "crossref_mode": args.crossref_mode,
        "crossref_weight": args.crossref_weight,
    }
    rankings = {"baseline": {}, "tree": {}}
    for i, q in enumerate(questions):
        sims = emb["baseline"] @ qemb[i]
        b_sids = [c["section_id"] for c in chunks["baseline"]]
        rankings["baseline"][q["id"]] = rank_baseline(
            sims, b_sids, by_id, top_k=MRR_K)

        t_sids = [c["section_id"] for c in chunks["tree"]]
        rankings["tree"][q["id"]] = rank_tree_query(
            qemb[i], emb["tree"], t_sids, by_id,
            norm=args.norm, promote_kwargs=promote_kwargs,
            crossref_mode=args.crossref_mode,
            crossref_weight=args.crossref_weight,
            top_k=MRR_K)

    metrics = evaluate_rankings(questions, rankings, k_hit=HIT_K, k_mrr=MRR_K)
    (out_dir / "rankings.json").write_text(
        json.dumps({"questions": questions, "rankings": rankings},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps({"model": args.model, "metrics": metrics,
                    "commit": tree["meta"]["commit"],
                    "questions_file": str(args.questions),
                    "config": config},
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
