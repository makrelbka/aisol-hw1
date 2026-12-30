from __future__ import annotations

import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path

ENTITY_DEF_RE = re.compile(
    r'<!ENTITY\s+([A-Za-z0-9_.-]+)\s+SYSTEM\s+"([^"]+)"\s*>')
ENTITY_REF_RE = re.compile(r"&([A-Za-z][A-Za-z0-9_.-]*);")
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
CDATA_RE = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.S)
TITLE_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")


def _clean_title(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TITLE_TAG_RE.sub("", raw))).strip()

SECTION_LEVELS = {
    "chapter": 0,
    "preface": 0,
    "appendix": 0,
    "sect1": 2,
    "sect2": 3,
    "sect3": 4,
    "sect4": 5,
    "sect5": 6,
}

SYMBOL_ENTITIES = {
    "version": "19.0",
    "zwsp": "",
}

BLOCK_TAGS = {
    "para", "simpara", "title", "term", "listitem", "entry", "row",
    "varlistentry", "itemizedlist", "orderedlist", "variablelist", "step",
    "programlisting", "screen", "synopsis", "literallayout", "table",
    "informaltable", "tgroup", "thead", "tbody", "example", "figure",
    "note", "tip", "warning", "caution", "important", "blockquote",
    "sect1", "sect2", "sect3", "sect4", "sect5", "chapter",
}

UNRESOLVED = set()


def _load_entity_map(src_dir: Path):
    entity_map = {}
    candidates = [src_dir / "filelist.sgml", src_dir / "func" / "allfiles.sgml"]
    for path in candidates:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, target in ENTITY_DEF_RE.findall(text):
            entity_map.setdefault(name, (path.parent / target).resolve())
    return entity_map


def _expand_file(path: Path, entity_map, stack=(), cdata_store=None):
    if cdata_store is None:
        cdata_store = []
    if path in stack:
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    text = COMMENT_RE.sub("", text)

    def protect_cdata(m):
        cdata_store.append(m.group(1))
        return f"\x00CD{len(cdata_store) - 1}\x00"

    text = CDATA_RE.sub(protect_cdata, text)

    def expand_ref(m):
        name = m.group(1)
        if name in SYMBOL_ENTITIES:
            return SYMBOL_ENTITIES[name]
        target = entity_map.get(name)
        if target is not None:
            if target.exists():
                return _expand_file(target, entity_map, stack + (path,), cdata_store)
            UNRESOLVED.add(name)
            return " "
        return m.group(0)

    text = ENTITY_REF_RE.sub(expand_ref, text)
    for i, content in enumerate(cdata_store):
        token = f"\x00CD{i}\x00"
        if token in text:
            text = text.replace(token, html.escape(content, quote=False))
    return text


class _SectionParser(HTMLParser):
    def __init__(self, page_key: str, group: str, order_start: int = 0):
        super().__init__(convert_charrefs=True)
        self.page_key = page_key
        self.group = group
        self.order_start = order_start
        self.sections = []
        self.section_stack = []
        self.elem_stack = []
        self.anchors = {}
        self.skip_depth = 0
        self.title_target = None
        self.title_parts = []
        self._id_counter = 0

    @property
    def current(self):
        return self.section_stack[-1] if self.section_stack else None

    def _add_block_sep(self):
        if self.current is not None and self.title_target is None:
            self.current["_parts"].append(" ")

    def _new_section(self, tag, attrs):
        attr = {k.lower(): v for k, v in attrs if k}
        sid = attr.get("id")
        parent = self.current
        level = SECTION_LEVELS[tag]
        if sid is None:
            self._id_counter += 1
            sid = f"{self.page_key}-s{self._id_counter}"
        if parent is None and level != 0:
            level = 0
        base_sid = sid
        n = 2
        while any(s["id"] == sid for s in self.sections):
            sid = f"{base_sid}-{n}"
            n += 1
        sec = {
            "id": sid,
            "title": "",
            "level": level,
            "parent": parent["id"] if parent is not None else None,
            "children": [],
            "page": "",
            "group": self.group,
            "text": "",
            "out_links": [],
            "raw_links": [],
            "_parts": [],
        }
        if parent is not None:
            parent["children"].append(sid)
        self.sections.append(sec)
        self.anchors.setdefault(sid, sid)
        self.section_stack.append(sec)
        return sec

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attrs_d = {k.lower(): v for k, v in attrs if k}
        parent_tag = self.elem_stack[-1] if self.elem_stack else None

        if tag in SECTION_LEVELS:
            self._new_section(tag, attrs)
        elif tag == "title" and parent_tag in SECTION_LEVELS:
            self.title_target = self.current
            self.title_parts = []
            self._add_block_sep()
            self.elem_stack.append(tag)
            return
        elif tag == "indexterm":
            self.skip_depth += 1
        else:
            aid = attrs_d.get("id")
            if aid and self.current is not None:
                self.anchors.setdefault(aid, self.current["id"])
            linkend = attrs_d.get("linkend")
            if linkend and self.current is not None:
                self.current["raw_links"].append(linkend)

        if tag in BLOCK_TAGS:
            self._add_block_sep()
        self.elem_stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.title_target is not None:
            self.title_parts.append(data)
            return
        if self.current is not None:
            self.current["_parts"].append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "title" and self.title_target is not None:
            title = _clean_title("".join(self.title_parts))
            if title:
                self.title_target["title"] = title
            self.title_target = None
            self.title_parts = []
        elif tag == "indexterm":
            self.skip_depth = max(0, self.skip_depth - 1)

        if tag in SECTION_LEVELS:
            if self.section_stack:
                self.section_stack.pop()
        if tag in BLOCK_TAGS:
            self._add_block_sep()

        for i in range(len(self.elem_stack) - 1, -1, -1):
            if self.elem_stack[i] == tag:
                del self.elem_stack[i:]
                break

    def finalize(self):
        for i, sec in enumerate(self.sections):
            text = re.sub(r"\s+", " ", "".join(sec.pop("_parts"))).strip()
            title = _clean_title(sec.get("title", ""))
            if not title:
                title = "(untitled)"
            sec["text"] = text
            sec["title"] = title
            sec["order"] = self.order_start + i
            seen = set()
            raw = []
            for link in sec.get("raw_links", []):
                if link not in seen:
                    seen.add(link)
                    raw.append(link)
            sec["raw_links"] = raw
        root = self.sections[0] if self.sections else None
        if root is not None:
            page = root["id"]
            for sec in self.sections:
                sec["page"] = page
        return self.sections


def parse_corpus(corpus_dir: Path):
    manifest_path = corpus_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    src_dir = corpus_dir / "src"
    entity_map = _load_entity_map(src_dir)

    all_sections = []
    anchors = {}
    order = 0
    for chapter in manifest["chapters"]:
        file_path = src_dir / chapter["file"]
        expanded = _expand_file(file_path, entity_map)
        parser = _SectionParser(chapter.get("page", file_path.stem),
                                chapter.get("group", ""), order_start=order)
        parser.feed(expanded)
        parser.close()
        secs = parser.finalize()
        if not secs:
            raise ValueError(f"no sections parsed from {chapter['file']}")
        for sec in secs:
            if sec["id"] in anchors and anchors[sec["id"]] != sec["id"]:
                raise ValueError(f"duplicate section id {sec['id']}")
            anchors[sec["id"]] = sec["id"]
        all_sections.extend(secs)
        order += len(secs)

    for sec in all_sections:
        targets = []
        for linkend in sec.pop("raw_links", []):
            target = anchors.get(linkend)
            if target and target != sec["id"] and target not in targets:
                targets.append(target)
        sec["out_links"] = targets
    return all_sections
