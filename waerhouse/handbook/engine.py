"""Generic, self-contained encyclopedia engine (loader, TOC, paging, BM25 search).

Pure Python standard library; zero Waerhouse-specific dependencies so another harness
(e.g. Eche) can drop in its own markdown directory and dynamic section providers.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
DEFAULT_PAGE_SIZE = 3200
MAX_PAGE_SIZE = 8000
MIN_PAGE_SIZE = 400
_BT = chr(96)


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    summary: str
    body: str
    category: str = "Architecture"
    order: int = 100
    tags: tuple[str, ...] = ()
    source: str = ""


@dataclass(frozen=True)
class SearchHit:
    section_id: str
    title: str
    category: str
    score: float
    snippet: str


def _tokenize(text: str) -> list[str]:
    raw = _TOKEN_RE.findall((text or "").lower())
    out: list[str] = []
    for tok in raw:
        out.append(tok)
        if "_" in tok:
            for part in tok.split("_"):
                if part and part != tok:
                    out.append(part)
    return out


def parse_markdown_section(text: str, *, default_id: str, source: str = "") -> Section:
    """Parse a markdown file with optional lightweight YAML-like --- frontmatter."""
    meta: dict[str, str] = {}
    body = text
    stripped = text.lstrip("\ufeff")
    if stripped.startswith("---\n") or stripped.startswith("---\r\n"):
        lines = stripped.splitlines()
        end_idx = None
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                end_idx = i
                break
        if end_idx is not None:
            for line in lines[1:end_idx]:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip().strip('"').strip("'")
            body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")

    sec_id = (meta.get("id") or default_id).strip()
    title = (meta.get("title") or "").strip()
    if not title:
        for line in body.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
    if not title:
        title = sec_id.replace("-", " ").replace("_", " ").title()

    summary = (meta.get("summary") or "").strip()
    if not summary:
        for line in body.splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                summary = s[:140]
                break

    category = (meta.get("category") or "Architecture").strip()
    try:
        order = int(meta.get("order") or 100)
    except ValueError:
        order = 100

    raw_tags = meta.get("tags") or ""
    tags = tuple(t.strip() for t in re.split(r"[,;]", raw_tags) if t.strip())
    return Section(
        id=sec_id,
        title=title,
        summary=summary,
        body=body.strip(),
        category=category,
        order=order,
        tags=tags,
        source=source,
    )


def load_markdown_file(path: Path) -> Section:
    text = path.read_text(encoding="utf-8")
    return parse_markdown_section(text, default_id=path.stem, source=str(path))


def load_markdown_dir(directory: Path) -> list[Section]:
    root = Path(directory)
    if not root.is_dir():
        return []
    sections: list[Section] = []
    for md in sorted(root.glob("*.md")):
        sections.append(load_markdown_file(md))
    return sections


def paginate_text(text: str, page_size: int = DEFAULT_PAGE_SIZE) -> list[str]:
    """Split text into pages near paragraph boundaries without breaking short sections."""
    limit = max(MIN_PAGE_SIZE, min(MAX_PAGE_SIZE, int(page_size or DEFAULT_PAGE_SIZE)))
    clean = (text or "").strip()
    if not clean:
        return [""]
    if len(clean) <= limit:
        return [clean]

    paragraphs = re.split(r"\n\n+", clean)
    pages: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for para in paragraphs:
        p = para.strip()
        if not p:
            continue
        add_len = len(p) + (2 if cur else 0)
        if cur and cur_len + add_len > limit:
            pages.append("\n\n".join(cur))
            cur = []
            cur_len = 0
        if len(p) > limit:
            lines = p.splitlines()
            chunk: list[str] = []
            chunk_len = 0
            for ln in lines:
                ln_add = len(ln) + (1 if chunk else 0)
                if chunk and chunk_len + ln_add > limit:
                    pages.append("\n".join(chunk))
                    chunk = []
                    chunk_len = 0
                if len(ln) > limit:
                    for i in range(0, len(ln), limit):
                        pages.append(ln[i : i + limit])
                else:
                    chunk.append(ln)
                    chunk_len += ln_add
            if chunk:
                cur = ["\n".join(chunk)]
                cur_len = len(cur[0])
        else:
            cur.append(p)
            cur_len += add_len

    if cur:
        pages.append("\n\n".join(cur))
    return pages or [clean]


class Handbook:
    """Self-contained handbook with static markdown sections + dynamic section providers."""

    def __init__(
        self,
        name: str = "Handbook",
        *,
        category_order: tuple[str, ...] = ("Architecture", "Tool Reference"),
    ) -> None:
        self.name = name
        self.category_order = category_order
        self._static: list[Section] = []
        self._providers: list[Callable[[], Iterable[Section]]] = []
        self._resolvers: list[Callable[[str], Section | None]] = []

    @classmethod
    def from_markdown_dir(
        cls,
        directory: Path,
        *,
        name: str = "Handbook",
        category_order: tuple[str, ...] = ("Architecture", "Tool Reference"),
    ) -> "Handbook":
        book = cls(name=name, category_order=category_order)
        for sec in load_markdown_dir(directory):
            book.add_section(sec)
        return book

    def add_section(self, section: Section) -> None:
        self._static = [s for s in self._static if s.id != section.id]
        self._static.append(section)

    def register_provider(self, provider: Callable[[], Iterable[Section]]) -> None:
        """Register a callable returning dynamic sections (re-evaluated on each read/search)."""
        self._providers.append(provider)

    def register_resolver(self, resolver: Callable[[str], Section | None]) -> None:
        """Register a dynamic single-section resolver (e.g. tool:<name>)."""
        self._resolvers.append(resolver)

    def sections(self) -> list[Section]:
        by_id: dict[str, Section] = {s.id: s for s in self._static}
        for provider in self._providers:
            for sec in provider():
                by_id[sec.id] = sec

        cat_rank = {c: i for i, c in enumerate(self.category_order)}
        return sorted(
            by_id.values(),
            key=lambda s: (cat_rank.get(s.category, len(cat_rank)), s.order, s.id),
        )

    def get(self, section_id: str) -> Section | None:
        key = (section_id or "").strip()
        if not key:
            return None
        low = key.lower()
        for sec in self.sections():
            if sec.id == key or sec.id.lower() == low:
                return sec
        for resolver in self._resolvers:
            found = resolver(key)
            if found is not None:
                return found
        return None

    def toc(self, *, category: str | None = None) -> str:
        secs = self.sections()
        if category:
            cat_low = category.strip().lower()
            secs = [s for s in secs if s.category.lower() == cat_low]
        lines = [f"# {self.name} — Table of Contents ({len(secs)} sections)", ""]
        by_cat: dict[str, list[Section]] = {}
        for sec in secs:
            by_cat.setdefault(sec.category, []).append(sec)
        for cat, items in by_cat.items():
            lines.append(f"## {cat}")
            for sec in items:
                lines.append(f"- {_BT}{sec.id}{_BT} — **{sec.title}**: {sec.summary}")
            lines.append("")
        lines.append(
            f'Read a section: {_BT}handbook(section="<id>"){_BT} or a single tool: {_BT}handbook(section="tool:<name>"){_BT}.'
        )
        lines.append(f'Search: {_BT}handbook_search(query="<keywords>"){_BT}.')
        return "\n".join(lines).strip()

    def read(self, section_id: str, *, page: int = 1, page_size: int = DEFAULT_PAGE_SIZE) -> str:
        key = (section_id or "").strip()
        if not key:
            return self.toc()
        sec = self.get(key)
        if sec is None:
            all_ids = [s.id for s in self.sections()]
            close = difflib.get_close_matches(key, all_ids, n=5, cutoff=0.35)
            hint = f" Did you mean: {', '.join(close)}?" if close else " Call handbook() with no arguments for the TOC."
            return f"Section '{key}' not found.{hint}"

        pages = paginate_text(sec.body, page_size=page_size)
        total = len(pages)
        p = max(1, int(page or 1))
        if p > total:
            return f"Section '{sec.id}' has {total} page(s); requested page {p} is out of range."

        header = f"# {sec.title} [{_BT}{sec.id}{_BT}]"
        if total > 1:
            header += f" — Page {p}/{total}"
        parts = [header, "", pages[p - 1]]
        if total > 1:
            nav = []
            if p < total:
                nav.append(f'next: handbook(section="{sec.id}", page={p + 1})')
            if p > 1:
                nav.append(f'prev: handbook(section="{sec.id}", page={p - 1})')
            parts.extend(["", f"--- Page {p}/{total} ({'; '.join(nav)}) ---"])
        return "\n".join(parts).strip()

    def search(self, query: str, *, limit: int = 8) -> list[SearchHit]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        secs = self.sections()
        if not secs:
            return []

        docs_tokens: list[list[str]] = []
        title_tokens: list[set[str]] = []
        df: Counter[str] = Counter()

        for sec in secs:
            toks = _tokenize(f"{sec.id} {sec.title} {sec.summary} {' '.join(sec.tags)} {sec.body}")
            docs_tokens.append(toks)
            title_tokens.append(set(_tokenize(f"{sec.id} {sec.title} {' '.join(sec.tags)}")))
            for t in set(toks):
                df[t] += 1

        n_docs = len(secs)
        avgdl = sum(len(d) for d in docs_tokens) / max(1, n_docs)
        k1 = 1.5
        b = 0.75
        q_unique = list(dict.fromkeys(q_tokens))
        q_phrase = (query or "").strip().lower()

        scored: list[tuple[float, Section]] = []
        for idx, sec in enumerate(secs):
            toks = docs_tokens[idx]
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for qt in q_unique:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avgdl))
                if qt in title_tokens[idx]:
                    score += idf * 1.4
            if q_phrase and len(q_phrase) >= 3:
                low_all = f"{sec.id} {sec.title} {sec.body}".lower()
                if q_phrase in low_all:
                    score += 2.5
            if score > 0:
                scored.append((score, sec))

        scored.sort(key=lambda item: (-item[0], item[1].order, item[1].id))
        cap = max(1, min(20, int(limit or 8)))
        hits: list[SearchHit] = []
        for score, sec in scored[:cap]:
            hits.append(SearchHit(
                section_id=sec.id,
                title=sec.title,
                category=sec.category,
                score=round(score, 2),
                snippet=_make_snippet(sec, q_unique, q_phrase),
            ))
        return hits

    def format_search(self, query: str, *, limit: int = 8) -> str:
        clean = (query or "").strip()
        if not clean:
            return 'Provide a non-empty query string, e.g. handbook_search(query="llama-server").'
        hits = self.search(clean, limit=limit)
        if not hits:
            return f"No handbook matches for '{clean}'. Call handbook() for the Table of Contents."
        lines = [f"# Handbook Search: {clean!r} ({len(hits)} hit{'s' if len(hits) != 1 else ''})", ""]
        for i, hit in enumerate(hits, 1):
            lines.append(f"{i}. {_BT}{hit.section_id}{_BT} — **{hit.title}** [{hit.category}, score {hit.score}]")
            if hit.snippet:
                lines.append(f"   {hit.snippet}")
        lines.append("")
        lines.append(f'Read a hit: {_BT}handbook(section="<id>"){_BT}.')
        return "\n".join(lines).strip()


def _make_snippet(sec: Section, q_tokens: list[str], q_phrase: str, max_len: int = 180) -> str:
    best_line = sec.summary
    best_hits = -1
    for raw_line in sec.body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        hits = sum(1 for qt in q_tokens if qt in low)
        if q_phrase and q_phrase in low:
            hits += 3
        if hits > best_hits:
            best_hits = hits
            best_line = line
    if len(best_line) > max_len:
        return best_line[: max_len - 1].rstrip() + "…"
    return best_line
