"""Literature-review Q&A over verified claims, with a post-hoc number check on the answer."""
from __future__ import annotations

import json
import time

import pandas as pd

from . import runs, store
from .llm import LLM, Usage
from .prompts import ASK_SYSTEM
from .verify import check_answer_numbers


def claims_table(method: str = "agent", statuses=("verified", "weak")) -> pd.DataFrame:
    rows = []
    for r in runs.all_runs(method):
        for c in r["claims"]:
            st = c.get("check", {}).get("status", "")
            if st in statuses:
                rows.append({"paper_id": r["paper_id"], "title": r.get("title", ""), **{k: c.get(k, "") for k in ("metric", "value", "unit", "dataset", "model", "condition", "page", "quote")}, "status": st})
    return pd.DataFrame(rows)


def ask(question: str, llm: LLM | None = None, k: int = 8) -> dict:
    llm = llm or LLM()
    usage = Usage()
    t0 = time.perf_counter()
    table = claims_table()
    table_txt = table.drop(columns=["quote"]).to_csv(index=False) if not table.empty else "(no claims yet)"
    hits = store.search(question, k=k)
    passages = "\n\n".join(f"[{h['paper_id']} p.{h['page']}]\n{h['text']}" for h in hits)
    user = f"Question: {question}\n\nVerified claims table (CSV):\n{table_txt[:60000]}\n\nPassages:\n{passages}"
    answer = llm.complete(ASK_SYSTEM, user, usage, json_mode=False)
    unsupported = check_answer_numbers(answer, table_txt + "\n" + passages)
    return {"answer": answer, "unsupported_numbers": unsupported, "sources": hits, "seconds": round(time.perf_counter() - t0, 2), **usage.summary()}
