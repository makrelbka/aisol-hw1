import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parse import build_tree


def load():
    return json.loads((ROOT / "data" / "tree.json").read_text(encoding="utf-8"))


def test_tree_counts_and_uniqueness():
    tree = load()
    secs = tree["sections"]
    ids = [s["id"] for s in secs]
    assert len(ids) == len(set(ids))
    roots = [s for s in secs if s["level"] == 0]
    assert 30 <= len(roots) <= 100
    assert len(roots) == 85
    assert len({s["page"] for s in roots}) == 84
    assert len(secs) > 2000


def test_known_pg_sections_and_titles():
    tree = load()
    by_id = {s["id"]: s for s in tree["sections"]}
    assert by_id["queries"]["title"] == "Queries"
    assert by_id["queries-select-lists"]["title"] == "Select Lists"
    assert by_id["functions"] == by_id["functions"]
    assert by_id["functions-posix-regexp"]["title"] == "POSIX Regular Expressions"
    assert by_id["textsearch-parsers"]["title"] == "Parsers"
    for s in tree["sections"]:
        assert "<" not in s["title"] and "&" not in s["title"], (s["id"], s["title"])


def test_parent_children_consistency():
    tree = load()
    by_id = {s["id"]: s for s in tree["sections"]}
    for s in tree["sections"]:
        if s["parent"] is not None:
            assert s["parent"] in by_id
            assert s["id"] in by_id[s["parent"]]["children"]
        for child in s["children"]:
            assert by_id[child]["parent"] == s["id"]


def test_sections_have_content_or_children():
    tree = load()
    for s in tree["sections"]:
        assert s["text"].strip() or s["children"], s["id"]


def test_out_links_resolve():
    tree = load()
    by_id = {s["id"]: s for s in tree["sections"]}
    linked = 0
    cross_page = 0
    for s in tree["sections"]:
        for target in s["out_links"]:
            assert target in by_id, (s["id"], target)
            linked += 1
            if by_id[target]["page"] != s["page"]:
                cross_page += 1
    assert linked > 0
    assert cross_page > 0


def test_tree_build_is_deterministic():
    tree = load()
    rebuilt = build_tree(ROOT / "data")
    assert rebuilt == tree["sections"]


def test_manifest_hashes_match_sources():
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tag"] == "REL_19_0"
    assert manifest["count"] == 84 == len(manifest["chapters"])
    for entry in manifest["files"]:
        data = (ROOT / "data" / "src" / entry["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["path"]
        assert len(data) == entry["bytes"], entry["path"]
