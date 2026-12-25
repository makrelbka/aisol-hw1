import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import evaluate_rankings, hit_at_k, rr_at_k  # noqa: E402


def test_hit_and_rr():
    ranked = ["X", "A", "Y", "B", "Z"]
    gold = ["A", "B", "C"]
    assert hit_at_k(ranked, gold, k=5) == 1
    assert abs(rr_at_k(ranked, gold, k=10) - 0.5) < 1e-9
    assert hit_at_k(["X", "Y"], gold, k=5) == 0
    assert rr_at_k(["X", "Y"], gold, k=10) == 0.0


def test_rr_zero_outside_top10():
    ranked = ["X"] * 10 + ["A"]
    assert rr_at_k(ranked, ["A"], k=10) == 0.0
    assert hit_at_k(ranked, ["A"], k=5) == 0


def test_evaluate_rankings_by_type():
    questions = [
        {"id": "q1", "type": "local", "gold": ["a"]},
        {"id": "q2", "type": "local", "gold": ["b"]},
        {"id": "q3", "type": "cross-reference", "gold": ["c"]},
    ]
    rankings = {
        "m": {
            "q1": ["a", "x"],       # hit@5, rr=1
            "q2": ["x", "b"],       # hit@5, rr=0.5
            "q3": ["x", "y"],       # miss
        }
    }
    res = evaluate_rankings(questions, rankings)
    m = res["m"]
    assert abs(m["overall"]["hit@5"] - 2 / 3) < 1e-9
    assert abs(m["overall"]["mrr@10"] - (1 + 0.5 + 0) / 3) < 1e-9
    assert abs(m["by_type"]["local"]["hit@5"] - 1.0) < 1e-9
    assert abs(m["by_type"]["local"]["mrr@10"] - 0.75) < 1e-9
    assert m["by_type"]["cross-reference"]["hit@5"] == 0.0
