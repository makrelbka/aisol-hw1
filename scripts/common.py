"""Shared logic for HW1: corpus tree parsing, chunking, tree aggregation, metrics.

All parameters below are fixed BEFORE any evaluation run and are not tuned on
the test questions (see README).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

# --- Fixed parameters (documented in README, chosen before evaluation) ---
CHUNK_WORDS = 200
OVERLAP_WORDS = 40
DECAY_WEIGHTS = (1.0, 0.5, 0.25, 0.125)
PROMOTE_TOP_N = 15
PROMOTE_MIN_CHILDREN = 2
PROMOTE_MIN_FRACTION = 0.5
PROMOTE_OTHER_WEIGHT = 0.3
HIT_K = 5
MRR_K = 10

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)
HEADING_RE = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
FENCE_RE = re.compile(r"^\s*(?:```|~~~)")


def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-") or "section"


def parse_frontmatter(text: str):
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, text[m.end():]


def _strip_fences(text: str) -> str:
    out, in_fence = [], False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def _extract_links(text: str):
    return [m.group(1) for m in LINK_RE.finditer(_strip_fences(text))]


def parse_page(path: Path, start_order: int = 0):
    """Parse one .mdx page into a root section and nested (H2/H3) sections."""
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    slug = slugify(meta.get("slug", "") or "")
    if not meta.get("slug", "").strip():
        slug = "overview"
    title = meta.get("title") or slug
    group = meta.get("group", "")
    lede = meta.get("lede", "")

    sections = []
    anchors = {}
    heading_slugs = {}

    def add_section(sid, stitle, level, parent, text):
        sec = {
            "id": sid,
            "title": stitle,
            "level": level,
            "parent": parent,
            "children": [],
            "page": slug,
            "group": group,
            "text": text,
            "raw_links": _extract_links(text),
            "out_links": [],
        }
        sections.append(sec)
        return sec

    root = add_section(slug, title, 0, None, "")
    root_lines = [lede] if lede else []
    stack = [(0, root)]
    current_lines = root_lines
    current_section = root

    in_fence = False
    for line in body.splitlines():
        stripped = line.strip()
        if FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            continue
        if not in_fence:
            hm = HEADING_RE.match(line)
            if hm:
                level = len(hm.group(1))
                if level == 1:  # treat stray H1 like a top-level section
                    level = 2
                htext = hm.group(2).strip()
                # close previous section text
                current_section["text"] = "\n".join(current_lines).strip()
                # find parent with lower level
                while len(stack) > 1 and stack[-1][0] >= level:
                    stack.pop()
                parent = stack[-1][1]
                base_slug = slugify(htext)
                # build anchor path for id and the plain anchor map
                if level == 2:
                    anchor_path = base_slug
                else:
                    p_anchor = parent.get("_anchor") or slugify(parent["title"])
                    anchor_path = f"{p_anchor}/{base_slug}"
                # ensure uniqueness of id
                sid_base = f"{slug}#{anchor_path}"
                sid = sid_base
                n = 2
                while any(s["id"] == sid for s in sections):
                    anchor_path = f"{anchor_path}-{n}"
                    sid = f"{slug}#{anchor_path}"
                    n += 1
                plain = anchor_path.split("/")[-1]
                if base_slug not in heading_slugs:
                    heading_slugs[base_slug] = sid
                section = add_section(sid, htext, level, parent["id"], "")
                section["_anchor"] = anchor_path
                parent["children"].append(sid)
                stack.append((level, section))
                current_section = section
                current_lines = []
                continue
        current_lines.append(line)

    current_section["text"] = "\n".join(current_lines).strip()

    # links are extracted from the finalized section text
    for sec in sections:
        sec["raw_links"] = _extract_links(sec["text"])

    # global order and cleanup of internal keys
    for i, sec in enumerate(sections):
        sec["order"] = start_order + i
        sec.pop("_anchor", None)

    return sections, heading_slugs


def build_tree(corpus_dir: Path):
    pages_dir = corpus_dir / "pages"
    all_sections = []
    page_roots = {}      # page slug -> root section id
    page_anchors = {}    # page slug -> {heading slug -> section id}
    order = 0
    for path in sorted(pages_dir.glob("*.mdx")):
        secs, anchors = parse_page(path, start_order=order)
        order += len(secs)
        all_sections.extend(secs)
        root = secs[0]
        page_roots[root["page"]] = root["id"]
        page_anchors[root["page"]] = anchors

    # resolve cross links now that all pages are parsed
    for sec in all_sections:
        targets = []
        for raw in sec["raw_links"]:
            if raw.startswith("http"):
                continue
            if raw.startswith("/docs"):
                rest = raw[len("/docs"):].lstrip("/")
                page, _, anchor = rest.partition("#")
                page = page or "overview"
                if page == "":
                    page = "overview"
                target = page_roots.get(page)
                if target is None:
                    continue
                if anchor:
                    resolved = page_anchors.get(page, {}).get(anchor)
                    if resolved:
                        target = resolved
                targets.append(target)
            elif raw.startswith("#"):
                anchor = raw[1:]
                resolved = page_anchors.get(sec["page"], {}).get(anchor)
                if resolved:
                    targets.append(resolved)
                else:
                    targets.append(page_roots[sec["page"]])
            # other relative links are absent in this corpus
        deduped = []
        for t in targets:
            if t != sec["id"] and t not in deduped:
                deduped.append(t)
        sec["out_links"] = deduped
        sec.pop("raw_links", None)
    return all_sections


def sections_by_id(sections):
    return {s["id"]: s for s in sections}


def _words(text: str):
    return text.split()


def _windows(tokens, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    if size <= overlap:
        raise ValueError("overlap must be < size")
    if not tokens:
        return []
    step = size - overlap
    out = []
    i = 0
    n = len(tokens)
    while i < n:
        w = tokens[i:i + size]
        out.append(w)
        if i + size >= n:
            break
        i += step
    return out


def chunk_baseline(sections):
    """Fixed-size chunks over each page's linear text stream.

    Every chunk is assigned to the section that contributes the most words to it
    (tie -> section that appears first in the chunk).
    """
    chunks = []
    by_page = defaultdict(list)
    for sec in sections:
        by_page[sec["page"]].append(sec)
    for page in sorted(by_page):
        secs = by_page[page]
        tokens = []  # list of (word, section_id)
        for sec in secs:
            if sec["level"] > 0:
                for w in _words("## " + sec["title"]):
                    tokens.append((w, sec["id"]))
            for w in _words(sec["text"]):
                tokens.append((w, sec["id"]))
        for idx, win in enumerate(_windows(tokens)):
            counts = defaultdict(int)
            first_pos = {}
            for pos, (_, sid) in enumerate(win):
                counts[sid] += 1
                first_pos.setdefault(sid, pos)
            best = max(counts, key=lambda sid: (counts[sid], -first_pos[sid]))
            chunks.append({
                "chunk_id": f"baseline:{page}:{idx}",
                "section_id": best,
                "text": " ".join(w for w, _ in win),
            })
    return chunks


def chunk_tree(sections):
    """Structure-aware chunks: fixed-size windows inside each section only."""
    chunks = []
    by_id = {s["id"]: s for s in sections}
    for sec in sections:
        if not _words(sec["text"]):
            continue
        path = [sec["title"]]
        cur = sec
        while cur["parent"]:
            cur = by_id[cur["parent"]]
            path.append(cur["title"])
        prefix = " / ".join(reversed(path))
        full_words = _words(prefix + "\n" + sec["text"])
        for idx, win in enumerate(_windows(full_words)):
            chunks.append({
                "chunk_id": f"tree:{sec['id']}:{idx}",
                "section_id": sec["id"],
                "text": " ".join(win),
            })
    return chunks


def normalize_chunk_scores(chunk_scores):
    """Standardize chunk similarities per query (negative excess clipped to 0).

    E5 cosine similarities occupy a narrow high band (e.g. 0.77..0.91), so a
    raw decayed sum makes long sections win purely by chunk count. We convert
    each chunk score to excess over the query mean in standard deviations.
    """
    xs = [float(x) for x in chunk_scores]
    if not xs:
        return []
    mu = sum(xs) / len(xs)
    var = sum((x - mu) ** 2 for x in xs) / len(xs)
    sd = var ** 0.5
    if sd == 0:
        return [0.0] * len(xs)
    return [max(0.0, (x - mu) / sd) for x in xs]


def aggregate_section_scores(chunk_scores, chunk_section_ids,
                             weights=DECAY_WEIGHTS):
    """Per-section score: decayed sum of its top chunk similarities"""
    per = defaultdict(list)
    for score, sid in zip(chunk_scores, chunk_section_ids):
        per[sid].append(float(score))
    scores = {}
    for sid, vals in per.items():
        vals.sort(reverse=True)
        scores[sid] = sum(w * v for w, v in zip(weights, vals))
    return scores


def promote_parents(section_scores, sections_by_id_map,
                    top_n=PROMOTE_TOP_N,
                    min_children=PROMOTE_MIN_CHILDREN,
                    min_fraction=PROMOTE_MIN_FRACTION,
                    other_weight=PROMOTE_OTHER_WEIGHT):
    """Lift child matches to their common parent (rules from the lecture)."""
    ranked = sorted(section_scores.items(),
                    key=lambda kv: (-kv[1], sections_by_id_map[kv[0]]["order"]))
    ranked = ranked[:top_n]
    by_parent = defaultdict(lambda: {})
    for sid, score in ranked:
        parent = sections_by_id_map[sid]["parent"]
        if parent is None:
            continue
        by_parent[parent][sid] = score  # dict dedupes the same child
    new_scores = dict(section_scores)
    for pid, kids in by_parent.items():
        parent = sections_by_id_map[pid]
        if parent["level"] == 0:  # never promote document roots
            continue
        total_children = len(parent["children"])
        if total_children == 0:
            continue
        if len(kids) >= min_children and len(kids) >= min_fraction * total_children:
            vals = sorted(kids.values(), reverse=True)
            promoted = vals[0] + other_weight * sum(vals[1:])
            new_scores[pid] = max(new_scores.get(pid, 0.0), promoted)
    return new_scores


def rank_sections(scores, sections_by_id_map, top_k=10):
    items = sorted(scores.items(),
                   key=lambda kv: (-kv[1], sections_by_id_map[kv[0]]["order"]))
    return [sid for sid, _ in items[:top_k]]


def rank_baseline(scores, chunk_section_ids, sections_by_id_map, top_k=10):
    """Unique section_ids in order of their best-scoring chunk."""
    best = {}
    for score, sid in zip(scores, chunk_section_ids):
        if sid not in best or score > best[sid]:
            best[sid] = float(score)
    return rank_sections(best, sections_by_id_map, top_k=top_k)


def hit_at_k(ranked, gold, k=HIT_K):
    return int(any(sid in gold for sid in ranked[:k]))


def rr_at_k(ranked, gold, k=MRR_K):
    for i, sid in enumerate(ranked[:k], 1):
        if sid in gold:
            return 1.0 / i
    return 0.0


def evaluate_rankings(questions, rankings_by_method, k_hit=HIT_K, k_mrr=MRR_K):
    """rankings_by_method: {method: {qid: [section_id, ...]}}."""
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


def load_tree(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_questions(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
