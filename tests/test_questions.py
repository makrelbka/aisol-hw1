import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load():
    tree = json.loads((ROOT / "corpus" / "tree.json").read_text(encoding="utf-8"))
    q = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    return tree, q


def test_question_counts_and_ids():
    _, data = load()
    qs = data["questions"]
    assert len(qs) == 30
    assert len({q["id"] for q in qs}) == 30
    assert Counter(q["type"] for q in qs) == {
        "local": 10, "hierarchical": 10, "cross-reference": 10}


def test_gold_and_evidence_resolve():
    tree, data = load()
    by_id = {s["id"]: s for s in tree["sections"]}
    for q in data["questions"]:
        assert q["gold"], q["id"]
        for gid in q["gold"]:
            assert gid in by_id, (q["id"], gid)
        for ev in q["evidence"]:
            sid = ev["section_id"]
            assert sid in by_id, (q["id"], sid)
            text = norm(by_id[sid]["text"])
            quote = norm(ev["quote"])
            assert quote in text, f"{q['id']}: quote not in {sid}: {quote[:80]}"


def test_cross_reference_links_exist():
    tree, data = load()
    by_id = {s["id"]: s for s in tree["sections"]}
    for q in data["questions"]:
        if q["type"] != "cross-reference":
            continue
        src = by_id[q["link_from"]]
        linked_pages = {by_id[t]["page"] for t in src["out_links"]}
        gold_pages = {by_id[g]["page"] for g in q["gold"]}
        assert gold_pages <= linked_pages, (q["id"], gold_pages, linked_pages)
        assert gold_pages != {src["page"]}, (q["id"], "cross-reference must leave its page")
