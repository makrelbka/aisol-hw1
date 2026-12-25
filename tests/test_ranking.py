import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import (  # noqa: E402
    aggregate_section_scores,
    normalize_chunk_scores,
    promote_parents,
    rank_baseline,
    rank_sections,
)


def make_tree():
    """root r -> parent p -> children c1..c4; plus sibling s."""
    def sec(sid, level, parent, children, order):
        return {"id": sid, "level": level, "parent": parent,
                "children": children, "order": order}
    secs = [
        sec("r", 0, None, ["p", "s"], 0),
        sec("p", 2, "r", ["c1", "c2", "c3", "c4"], 1),
        sec("c1", 3, "p", [], 2),
        sec("c2", 3, "p", [], 3),
        sec("c3", 3, "p", [], 4),
        sec("c4", 3, "p", [], 5),
        sec("s", 2, "r", [], 6),
    ]
    return {x["id"]: x for x in secs}


def test_aggregate_decay_weights():
    scores = aggregate_section_scores([0.9, 0.5, 0.8], ["a", "a", "a"])
    assert abs(scores["a"] - (0.9 + 0.5 * 0.8 + 0.25 * 0.5)) < 1e-9


def test_normalize_chunk_scores_makes_scores_comparable():
    # narrow high band: a 4-chunk at-mean section must not beat one strong chunk
    raw = [0.80] * 4 + [0.85] + [0.78] * 5
    z = normalize_chunk_scores(raw)
    assert min(z) == 0.0
    agg = aggregate_section_scores(z, ["long"] * 4 + ["one"] + ["other"] * 5)
    assert agg["one"] > agg["long"]


def test_promote_parent_conditions():
    by_id = make_tree()
    # 3 of 4 children matched -> >= 2 and >= half (2)
    sc = {"c1": 0.85, "c2": 0.80, "c3": 0.10, "s": 0.9}
    out = promote_parents(sc, by_id)
    expected = 0.85 + 0.3 * (0.80 + 0.10)
    assert abs(out["p"] - expected) < 1e-9
    # root must not be promoted
    assert out.get("r", 0.0) == 0.0


def test_promote_fraction_threshold():
    by_id = make_tree()
    # 2 of 4 matched = half: allowed (>=)
    out = promote_parents({"c1": 0.8, "c2": 0.7}, by_id)
    assert abs(out["p"] - (0.8 + 0.3 * 0.7)) < 1e-9
    # 1 of 4: not allowed
    out = promote_parents({"c1": 0.8}, by_id)
    assert "p" not in out


def test_promote_keeps_parent_own_score():
    by_id = make_tree()
    out = promote_parents({"p": 1.5, "c1": 0.8, "c2": 0.7}, by_id)
    assert out["p"] == 1.5


def test_rank_baseline_unique_and_order():
    by_id = {"a": {"order": 0}, "b": {"order": 1}, "c": {"order": 2}}
    ranked = rank_baseline(
        [0.9, 0.8, 0.8, 0.5],
        ["a", "b", "a", "c"],
        by_id,
        top_k=10,
    )
    assert ranked == ["a", "b", "c"]
    assert len(ranked) == len(set(ranked))


def test_rank_sections_tie_break_by_order():
    by_id = {"b": {"order": 1}, "a": {"order": 0}}
    ranked = rank_sections({"b": 0.5, "a": 0.5}, by_id, top_k=10)
    assert ranked == ["a", "b"]
