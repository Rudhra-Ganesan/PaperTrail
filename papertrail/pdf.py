"""PDF reading with PyMuPDF: per-page text plus detected tables, and chunking for retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pymupdf as fitz

from . import config


@dataclass
class Paper:
    paper_id: str
    path: Path
    pages: list[str]  # page text, 1-indexed via pages[i-1]
    tables: dict[int, list[str]] = field(default_factory=dict)  # page -> markdown tables

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    def page_text(self, page: int) -> str:
        if 1 <= page <= len(self.pages):
            return self.pages[page - 1] + "\n" + "\n".join(self.tables.get(page, []))
        return ""

    def full_text(self, with_markers: bool = True, max_chars: int | None = None) -> str:
        parts = []
        for i in range(1, self.n_pages + 1):
            body = self.page_text(i)
            parts.append(f"[PAGE {i}]\n{body}" if with_markers else body)
        text = "\n\n".join(parts)
        return text[:max_chars] if max_chars else text


def clean(text: str) -> str:
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@lru_cache(maxsize=64)
def load_paper(paper_id: str) -> Paper:
    path = config.PAPERS_DIR / f"{paper_id}.pdf"
    doc = fitz.open(path)
    pages, tables = [], {}
    for i, page in enumerate(doc, start=1):
        pages.append(clean(page.get_text("text")))
        try:
            found = page.find_tables()
            md = [t.to_markdown() for t in found.tables if t.row_count >= 2]
            if md:
                tables[i] = md
        except Exception:
            pass
    doc.close()
    return Paper(paper_id, path, pages, tables)


def chunk(paper: Paper, size: int = 1400, overlap: int = 200) -> list[dict]:
    chunks = []
    for p in range(1, paper.n_pages + 1):
        text = paper.pages[p - 1]
        start, k = 0, 0
        while start < len(text):
            piece = text[start : start + size]
            chunks.append({"id": f"{paper.paper_id}:p{p}:t{k}", "text": piece, "page": p, "kind": "text"})
            k += 1
            start += size - overlap
        for j, tbl in enumerate(paper.tables.get(p, [])):
            chunks.append({"id": f"{paper.paper_id}:p{p}:tab{j}", "text": tbl[:4000], "page": p, "kind": "table"})
    return chunks


def list_paper_ids() -> list[str]:
    return sorted(p.stem for p in config.PAPERS_DIR.glob("*.pdf"))
