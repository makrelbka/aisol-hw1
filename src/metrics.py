from config import HIT_K, MRR_K


def hit_at_k(ranked, gold, k=HIT_K):
    return int(any(sid in gold for sid in ranked[:k]))


def rr_at_k(ranked, gold, k=MRR_K):
    for i, sid in enumerate(ranked[:k], 1):
        if sid in gold:
            return 1.0 / i
    return 0.0


def evaluate_rankings(questions, rankings_by_method, k_hit=HIT_K, k_mrr=MRR_K):
    types = sorted({q["type"] for q in questions})
    result = {}
    for method, rankings in rankings_by_method.items():
        per_type = {}
        for qtype in types:
            qs = [q for q in questions if q["type"] == qtype]
            hits = [hit_at_k(rankings[q["id"]], q["gold"], k_hit) for q in qs]
            rrs = [rr_at_k(rankings[q["id"]], q["gold"], k_mrr) for q in qs]
            per_type[qtype] = {
                "n": len(qs),
                "hit@5": sum(hits) / len(hits) if hits else None,
                "mrr@10": sum(rrs) / len(rrs) if rrs else None,
            }
        all_hits = [hit_at_k(rankings[q["id"]], q["gold"], k_hit) for q in questions]
        all_rrs = [rr_at_k(rankings[q["id"]], q["gold"], k_mrr) for q in questions]
        result[method] = {
            "overall": {
                "n": len(questions),
                "hit@5": sum(all_hits) / len(all_hits),
                "mrr@10": sum(all_rrs) / len(all_rrs),
            },
            "by_type": per_type,
        }
    return result
