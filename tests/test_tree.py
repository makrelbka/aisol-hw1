import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import build_tree  # noqa: E402


def load():
    return json.loads((ROOT / "corpus" / "tree.json").read_text(encoding="utf-8"))


def test_tree_counts_and_uniqueness():
    tree = load()
    secs = tree["sections"]
    ids = [s["id"] for s in secs]
    assert len(ids) == len(set(ids))
    roots = [s for s in secs if s["level"] == 0]
    assert len(roots) == 59
    assert len({s["page"] for s in roots}) == 59


def test_parent_children_consistency():
    tree = load()
    by_id = {s["id"]: s for s in tree["sections"]}
    for s in tree["sections"]:
        if s["parent"] is not None:
            assert s["parent"] in by_id
            assert s["id"] in by_id[s["parent"]]["children"]
        for child in s["children"]:
            assert by_id[child]["parent"] == s["id"]


def test_no_fenced_code_headings_leak():
    tree = load()
    titles = {s["title"] for s in tree["sections"]}
    for leaked in ("Interactive session", "Review priorities", "~/.omp/agent/config.yml"):
        assert leaked not in titles


def test_sections_have_content_or_children():
    tree = load()
    for s in tree["sections"]:
        assert s["text"].strip() or s["children"], s["id"]


def test_out_links_resolve():
    tree = load()
    by_id = {s["id"]: s for s in tree["sections"]}
    linked = 0
    for s in tree["sections"]:
        for target in s["out_links"]:
            assert target in by_id, (s["id"], target)
            linked += 1
    assert linked > 0


def test_tree_build_is_deterministic():
    tree = load()
    rebuilt = build_tree(ROOT / "corpus")
    assert rebuilt == tree["sections"]
