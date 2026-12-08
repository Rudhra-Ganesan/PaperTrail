"""Chroma vector store holding chunks for every paper (local MiniLM embeddings, no API cost)."""
from __future__ import annotations

from functools import lru_cache

import chromadb

from . import config
from .pdf import Paper, chunk


@lru_cache(maxsize=1)
def collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_or_create_collection("chunks", metadata={"hnsw:space": "cosine"})


def is_indexed(paper_id: str) -> bool:
    r = collection().get(where={"paper_id": paper_id}, limit=1)
    return bool(r["ids"])


def index_paper(paper: Paper) -> int:
    if is_indexed(paper.paper_id):
        return 0
    chunks = chunk(paper)
    col = collection()
    for i in range(0, len(chunks), 64):
        batch = chunks[i : i + 64]
        col.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[{"paper_id": paper.paper_id, "page": c["page"], "kind": c["kind"]} for c in batch],
        )
    return len(chunks)


def search(query: str, k: int = 5, paper_id: str | None = None) -> list[dict]:
    where = {"paper_id": paper_id} if paper_id else None
    r = collection().query(query_texts=[query], n_results=k, where=where)
    out = []
    for cid, doc, meta, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0]):
        out.append({"id": cid, "text": doc, "score": 1 - dist, **meta})
    return out


def tables_for(paper_id: str) -> list[dict]:
    r = collection().get(where={"$and": [{"paper_id": paper_id}, {"kind": "table"}]})
    return [{"id": i, "text": d, **m} for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]
