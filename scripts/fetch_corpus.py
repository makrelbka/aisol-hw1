#!/usr/bin/env python3
"""Fetch the pinned omp.sh/docs corpus and verify it against the GitHub API.

Usage: python3 scripts/fetch_corpus.py [--commit <sha>]
Writes corpus/pages/*.mdx, corpus/LICENSE, corpus/COMMIT, corpus/manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMMIT = "3766207235cff9469925705895436938820722e6"
REPO = "can1357/oh-my-pi"
PAGES_DIR = "site/src/routes/docs/pages"
RAW_MIRRORS = (
    "https://cdn.jsdelivr.net/gh/{repo}@{commit}/{path}",
    "https://raw.githubusercontent.com/{repo}/{commit}/{path}",
)


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "hw1-corpus-fetcher"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def fetch_with_mirrors(repo: str, commit: str, path: str) -> bytes:
    last = None
    for tpl in RAW_MIRRORS:
        url = tpl.format(repo=repo, commit=commit, path=path)
        try:
            return fetch(url)
        except Exception as exc:  # try next mirror
            last = exc
    raise RuntimeError(f"failed to fetch {path}: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=DEFAULT_COMMIT)
    args = ap.parse_args()
    commit = args.commit
    corpus = ROOT / "corpus"
    pages = corpus / "pages"
    pages.mkdir(parents=True, exist_ok=True)

    api = f"https://api.github.com/repos/{REPO}/contents/{PAGES_DIR}?ref={commit}"
    listing = json.loads(fetch(api))
    files = [e for e in listing if e["type"] == "file" and e["name"].endswith(".mdx")]
    manifest = []
    for entry in sorted(files, key=lambda e: e["name"]):
        name = entry["name"]
        data = fetch_with_mirrors(REPO, commit, f"{PAGES_DIR}/{name}")
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        if blob != entry["sha"]:
            raise SystemExit(f"hash mismatch for {name}: API {entry['sha']} != {blob}")
        (pages / name).write_bytes(data)
        manifest.append({
            "name": name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob": blob,
        })
    license_data = fetch_with_mirrors(REPO, commit, "LICENSE")
    (corpus / "LICENSE").write_bytes(license_data)
    (corpus / "COMMIT").write_text(commit + "\n", encoding="utf-8")
    (corpus / "manifest.json").write_text(
        json.dumps({"commit": commit, "pages_dir": PAGES_DIR,
                    "count": len(manifest), "files": manifest},
                   indent=2) + "\n", encoding="utf-8")
    print(f"fetched {len(manifest)} pages at {commit}")


if __name__ == "__main__":
    main()
