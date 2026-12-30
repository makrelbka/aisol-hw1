#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from config import DATA_DIR

CORPUS = DATA_DIR

REPO = "postgres/postgres"
TAG = "REL_19_0"
COMMIT = "5c839a2a08b9b87a349be97371fac6c5a2873b10"
VERSION = "19.0"
MAJORVERSION = "19"
TARBALL_URL = f"https://codeload.github.com/{REPO}/tar.gz/refs/tags/{TAG}"

CHAPTERS = [
    ("start.sgml", "Tutorial"),
    ("query.sgml", "Tutorial"),
    ("advanced.sgml", "Tutorial"),
    ("syntax.sgml", "The SQL Language"),
    ("ddl.sgml", "The SQL Language"),
    ("dml.sgml", "The SQL Language"),
    ("queries.sgml", "The SQL Language"),
    ("datatype.sgml", "The SQL Language"),
    ("func/func.sgml", "The SQL Language"),
    ("typeconv.sgml", "The SQL Language"),
    ("indices.sgml", "The SQL Language"),
    ("textsearch.sgml", "The SQL Language"),
    ("mvcc.sgml", "The SQL Language"),
    ("perform.sgml", "The SQL Language"),
    ("parallel.sgml", "The SQL Language"),
    ("install-binaries.sgml", "Server Administration"),
    ("installation.sgml", "Server Administration"),
    ("runtime.sgml", "Server Administration"),
    ("config.sgml", "Server Administration"),
    ("client-auth.sgml", "Server Administration"),
    ("user-manag.sgml", "Server Administration"),
    ("manage-ag.sgml", "Server Administration"),
    ("charset.sgml", "Server Administration"),
    ("maintenance.sgml", "Server Administration"),
    ("backup.sgml", "Server Administration"),
    ("high-availability.sgml", "Server Administration"),
    ("monitoring.sgml", "Server Administration"),
    ("wal.sgml", "Server Administration"),
    ("logical-replication.sgml", "Server Administration"),
    ("jit.sgml", "Server Administration"),
    ("regress.sgml", "Server Administration"),
    ("libpq.sgml", "Client Interfaces"),
    ("lobj.sgml", "Client Interfaces"),
    ("ecpg.sgml", "Client Interfaces"),
    ("information_schema.sgml", "Client Interfaces"),
    ("extend.sgml", "Server Programming"),
    ("trigger.sgml", "Server Programming"),
    ("event-trigger.sgml", "Server Programming"),
    ("rules.sgml", "Server Programming"),
    ("xplang.sgml", "Server Programming"),
    ("plpgsql.sgml", "Server Programming"),
    ("pltcl.sgml", "Server Programming"),
    ("plperl.sgml", "Server Programming"),
    ("plpython.sgml", "Server Programming"),
    ("spi.sgml", "Server Programming"),
    ("bgworker.sgml", "Server Programming"),
    ("logicaldecoding.sgml", "Server Programming"),
    ("replication-origins.sgml", "Server Programming"),
    ("archive-modules.sgml", "Server Programming"),
    ("oauth-validators.sgml", "Server Programming"),
    ("arch-dev.sgml", "Internals"),
    ("catalogs.sgml", "Internals"),
    ("system-views.sgml", "Internals"),
    ("protocol.sgml", "Internals"),
    ("sources.sgml", "Internals"),
    ("nls.sgml", "Internals"),
    ("plhandler.sgml", "Internals"),
    ("fdwhandler.sgml", "Internals"),
    ("tablesample-method.sgml", "Internals"),
    ("custom-scan.sgml", "Internals"),
    ("geqo.sgml", "Internals"),
    ("tableam.sgml", "Internals"),
    ("indexam.sgml", "Internals"),
    ("wal-for-extensions.sgml", "Internals"),
    ("indextypes.sgml", "Internals"),
    ("storage.sgml", "Internals"),
    ("xact.sgml", "Internals"),
    ("bki.sgml", "Internals"),
    ("planstats.sgml", "Internals"),
    ("backup-manifest.sgml", "Internals"),
    ("errcodes.sgml", "Appendixes"),
    ("datetime.sgml", "Appendixes"),
    ("keywords.sgml", "Appendixes"),
    ("features.sgml", "Appendixes"),
    ("release.sgml", "Appendixes"),
    ("contrib.sgml", "Appendixes"),
    ("external-projects.sgml", "Appendixes"),
    ("sourcerepo.sgml", "Appendixes"),
    ("docguide.sgml", "Appendixes"),
    ("limits.sgml", "Appendixes"),
    ("acronyms.sgml", "Appendixes"),
    ("glossary.sgml", "Appendixes"),
    ("color.sgml", "Appendixes"),
    ("appendix-obsolete.sgml", "Appendixes"),
]

GENERATED_FILES = [
    "version.sgml",
    "features-supported.sgml",
    "features-unsupported.sgml",
    "errcodes-table.sgml",
    "keywords-table.sgml",
    "targets-meson.sgml",
    "wait_event_types.sgml",
]

GEN_INPUTS = [
    "src/backend/catalog/sql_feature_packages.txt",
    "src/backend/catalog/sql_features.txt",
    "src/backend/utils/errcodes.txt",
    "src/include/parser/kwlist.h",
    "src/backend/utils/activity/wait_event_names.txt",
    "src/backend/utils/activity/generate-wait_event_types.pl",
]


def download_tarball(dest: Path):
    req = urllib.request.Request(TARBALL_URL, headers={"User-Agent": "hw1-postgres-corpus"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def _extract(tf: tarfile.TarFile, members: dict, name: str, dest: Path):
    member = members.get(name)
    if member is None:
        raise SystemExit(f"missing member {name} in tarball")
    data = tf.extractfile(member).read()
    out = dest / name.split(f"postgres-{TAG}/", 1)[1]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)


def extract_members(tarball: Path, dest_dir: Path):
    prefix = f"postgres-{TAG}/doc/src/sgml/"
    with tarfile.open(tarball, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        with tempfile.TemporaryDirectory(prefix="pgdoc-gen-") as tmp_name:
            tmp_root = Path(tmp_name)
            for name in sorted(members):
                if not name.startswith(prefix):
                    continue
                rel = name[len(prefix):]
                if rel == "reference.sgml" or rel.startswith("ref/"):
                    continue
                if not rel.endswith((".sgml", ".pl", ".txt")):
                    continue
                _extract(tf, members, name, tmp_root)
            for rel in GEN_INPUTS:
                _extract(tf, members, f"postgres-{TAG}/{rel}", tmp_root)

            raw_doc = tmp_root / "doc" / "src" / "sgml"

            (raw_doc / "version.sgml").write_text(
                f'<!ENTITY version "{VERSION}">\n'
                f'<!ENTITY majorversion "{MAJORVERSION}">\n',
                encoding="utf-8")

            def run(cmd, out_path: Path):
                result = subprocess.run(cmd, check=True, capture_output=True)
                out_path.write_bytes(result.stdout)

            run(["perl", str(raw_doc / "mk_feature_tables.pl"), "YES",
                 str(tmp_root / "src/backend/catalog/sql_feature_packages.txt"),
                 str(tmp_root / "src/backend/catalog/sql_features.txt")],
                raw_doc / "features-supported.sgml")
            run(["perl", str(raw_doc / "mk_feature_tables.pl"), "NO",
                 str(tmp_root / "src/backend/catalog/sql_feature_packages.txt"),
                 str(tmp_root / "src/backend/catalog/sql_features.txt")],
                raw_doc / "features-unsupported.sgml")
            run(["perl", str(raw_doc / "generate-errcodes-table.pl"),
                 str(tmp_root / "src/backend/utils/errcodes.txt")],
                raw_doc / "errcodes-table.sgml")
            run(["perl", str(raw_doc / "generate-keywords-table.pl"), str(raw_doc)],
                raw_doc / "keywords-table.sgml")
            run(["perl", str(raw_doc / "generate-targets-meson.pl"),
                 str(raw_doc / "targets-meson.txt")],
                raw_doc / "targets-meson.sgml")
            subprocess.run(
                ["perl", str(tmp_root / "src/backend/utils/activity/generate-wait_event_types.pl"),
                 "--docs", "--outdir", str(raw_doc),
                 str(tmp_root / "src/backend/utils/activity/wait_event_names.txt")],
                check=True, capture_output=True)

            all_written = {}
            for path in sorted(raw_doc.rglob("*.sgml")):
                rel = path.relative_to(raw_doc).as_posix()
                if rel == "reference.sgml" or rel.startswith("ref/"):
                    continue
                data = path.read_bytes()
                out = dest_dir / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
                all_written[rel] = data
            written = all_written
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarball", default=None,
                    help="path to an already downloaded postgres source tarball")
    args = ap.parse_args()

    src_dir = CORPUS / "src"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    src_dir.mkdir(parents=True, exist_ok=True)

    tmp = None
    if args.tarball:
        tarball = Path(args.tarball)
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False)
        tmp.close()
        tarball = Path(tmp.name)
        download_tarball(tarball)

    tarball_sha = hashlib.sha256(tarball.read_bytes()).hexdigest()
    written = extract_members(tarball, src_dir)

    with tarfile.open(tarball, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        copyright_member = members.get(f"postgres-{TAG}/COPYRIGHT")
        if copyright_member is None:
            raise SystemExit("missing COPYRIGHT in tarball")
        copyright_data = tf.extractfile(copyright_member).read()
        (src_dir / "COPYRIGHT").write_bytes(copyright_data)
        written["COPYRIGHT"] = copyright_data
    if tmp is not None:
        tarball.unlink(missing_ok=True)

    files = []
    for rel in sorted(written):
        data = written[rel]
        files.append({
            "path": rel,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })

    chapters = []
    for rel, group in CHAPTERS:
        chapters.append({
            "file": rel,
            "page": Path(rel).stem if rel != "func/func.sgml" else "func",
            "group": group,
        })

    manifest = {
        "source": f"PostgreSQL 19.0 Documentation (DocBook SGML sources, tag {TAG})",
        "repo": f"https://github.com/{REPO}",
        "docs_site": "https://www.postgresql.org/docs/19/",
        "tag": TAG,
        "commit": COMMIT,
        "tarball": TARBALL_URL,
        "tarball_sha256": tarball_sha,
        "parts": ["Tutorial", "The SQL Language", "Server Administration",
                  "Client Interfaces", "Server Programming", "Internals", "Appendixes"],
        "excluded_parts": ["Reference"],
        "count": len(CHAPTERS),
        "chapters": chapters,
        "files": files,
        "generated_includes": GENERATED_FILES,
        "missing_generated_includes": [],
    }
    (CORPUS / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"fetched {len(CHAPTERS)} PostgreSQL chapters, {len(files)} source files, "
          f"tarball sha256={tarball_sha[:12]}")


if __name__ == "__main__":
    main()
