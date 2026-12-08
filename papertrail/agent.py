"""PaperTrail agent: a LangGraph loop that extracts results and then checks its own claims.

    ingest -> plan -> retrieve -> extract -> verify --(problems & rounds left)--> repair -> verify
                                                   \--(clean or out of rounds)--> finalize
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from . import store
from .llm import LLM, Usage, parse_json
from .pdf import load_paper
from .prompts import EXTRACT_SYSTEM, PLAN_SYSTEM, REPAIR_SYSTEM
from .verify import check_all

MAX_ROUNDS = 2
CONTEXT_CHARS = 40_000
FIXED_QUERIES = [
    "main results table comparison with baselines",
    "our method achieves outperforms state of the art",
    "experimental results evaluation metric dataset",
]


class State(TypedDict, total=False):
    paper_id: str
    plan: dict
    passages: list[dict]
    claims: list[dict]
    dropped: list[dict]
    round: int
    log: list[str]


def _fmt(passages: list[dict]) -> str:
    return "\n\n".join(f"[PAGE {p['page']}] ({p['kind']})\n{p['text']}" for p in passages)


def build_graph(llm: LLM, usage: Usage):
    def ingest(s: State) -> State:
        paper = load_paper(s["paper_id"])
        n = store.index_paper(paper)
        return {"log": [f"ingest: {paper.n_pages} pages, {sum(len(v) for v in paper.tables.values())} tables, {n} new chunks"], "round": 0, "dropped": []}

    def plan(s: State) -> State:
        paper = load_paper(s["paper_id"])
        head = paper.full_text()[:6000]
        try:
            p = parse_json(llm.complete(PLAN_SYSTEM, head, usage))
        except Exception:
            p = {"queries": []}
        return {"plan": p, "log": s["log"] + [f"plan: datasets={p.get('datasets')} metrics={p.get('metrics')}"]}

    def retrieve(s: State) -> State:
        pid = s["paper_id"]
        queries = list(s["plan"].get("queries", []))[:6] + FIXED_QUERIES
        seen, passages = set(), []
        for t in store.tables_for(pid):  # tables are where results live; always include them
            seen.add(t["id"])
            passages.append(t)
        for q in queries:
            for h in store.search(q, k=4, paper_id=pid):
                if h["id"] not in seen:
                    seen.add(h["id"])
                    passages.append(h)
        passages.sort(key=lambda p: (p["page"], p["id"]))
        out, total = [], 0
        for p in passages:
            if total + len(p["text"]) > CONTEXT_CHARS:
                continue
            out.append(p)
            total += len(p["text"])
        return {"passages": out, "log": s["log"] + [f"retrieve: {len(queries)} queries -> {len(out)} passages ({total} chars)"]}

    def extract(s: State) -> State:
        p = s["plan"]
        hint = f"Paper: {p.get('title','')}\nKnown datasets: {p.get('datasets')}\nKnown metrics: {p.get('metrics')}\n\n"
        raw = llm.complete(EXTRACT_SYSTEM, hint + "Passages:\n\n" + _fmt(s["passages"]), usage)
        try:
            data = parse_json(raw)
        except Exception:
            data = {"claims": []}
        claims = [c for c in data.get("claims", []) if isinstance(c, dict)]
        plan_ = {**p, "title": p.get("title") or data.get("title", ""), "task": p.get("task") or data.get("task", "")}
        return {"claims": claims, "plan": plan_, "log": s["log"] + [f"extract: {len(claims)} claims"]}

    def verify(s: State) -> State:
        paper = load_paper(s["paper_id"])
        claims = check_all([{k: v for k, v in c.items() if k != "check"} for c in s["claims"]], paper)
        counts = {st: sum(c["check"]["status"] == st for c in claims) for st in ("verified", "weak", "unsupported")}
        return {"claims": claims, "log": s["log"] + [f"verify (round {s['round']}): {counts}"]}

    def route(s: State) -> str:
        bad = [c for c in s["claims"] if c["check"]["status"] != "verified"]
        return "repair" if bad and s["round"] < MAX_ROUNDS else "finalize"

    def repair(s: State) -> State:
        pid = s["paper_id"]
        paper = load_paper(pid)
        bad_idx = [i for i, c in enumerate(s["claims"]) if c["check"]["status"] != "verified"]
        seen, passages = set(), []
        for i in bad_idx:
            c = s["claims"][i]
            q = f"{c.get('metric','')} {c.get('dataset','')} {c.get('model','')} {c.get('condition','')} {c.get('value','')}"
            for h in store.search(q, k=3, paper_id=pid):
                if h["id"] not in seen:
                    seen.add(h["id"])
                    passages.append(h)
            try:
                pg = int(c.get("page") or 0)
            except (TypeError, ValueError):
                pg = 0
            if 1 <= pg <= paper.n_pages and f"page{pg}" not in seen:
                seen.add(f"page{pg}")
                passages.append({"page": pg, "kind": "page", "text": paper.page_text(pg)[:6000], "id": f"page{pg}"})
        items = []
        for i in bad_idx:
            c = s["claims"][i]
            items.append({"id": i, **{k: c.get(k) for k in ("metric", "value", "unit", "dataset", "model", "condition", "page", "quote")}, "problem": "; ".join(c["check"]["reasons"]) or c["check"]["status"]})
        import json

        user = f"Claims with problems:\n{json.dumps(items, indent=1)}\n\nPassages:\n\n{_fmt(passages)[:CONTEXT_CHARS]}"
        try:
            fixes = parse_json(llm.complete(REPAIR_SYSTEM, user, usage)).get("claims", [])
        except Exception:
            fixes = []
        claims = list(s["claims"])
        dropped = list(s["dropped"])
        by_id = {f.get("id"): f for f in fixes if isinstance(f, dict)}
        n_fix = n_drop = 0
        keep = []
        for i, c in enumerate(claims):
            f = by_id.get(i)
            if f is None:
                keep.append(c)
            elif f.get("action") == "drop":
                dropped.append({**c, "dropped_reason": "agent dropped after audit"})
                n_drop += 1
            else:
                keep.append({k: f.get(k, c.get(k)) for k in ("metric", "value", "unit", "dataset", "model", "condition", "page", "quote")})
                n_fix += 1
        return {"claims": keep, "dropped": dropped, "round": s["round"] + 1, "log": s["log"] + [f"repair: {len(bad_idx)} flagged -> {n_fix} fixed, {n_drop} dropped"]}

    def finalize(s: State) -> State:
        keep, dropped = [], list(s["dropped"])
        for c in s["claims"]:
            if c["check"]["status"] == "unsupported":
                dropped.append({**c, "dropped_reason": "number not found in paper"})
            else:
                keep.append(c)
        return {"claims": keep, "dropped": dropped, "log": s["log"] + [f"finalize: kept {len(keep)}, dropped {len(dropped)}"]}

    g = StateGraph(State)
    for name, fn in [("ingest", ingest), ("plan", plan), ("retrieve", retrieve), ("extract", extract), ("verify", verify), ("repair", repair), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.set_entry_point("ingest")
    g.add_edge("ingest", "plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "extract")
    g.add_edge("extract", "verify")
    g.add_conditional_edges("verify", route, {"repair": "repair", "finalize": "finalize"})
    g.add_edge("repair", "verify")
    g.add_edge("finalize", END)
    return g.compile()


def run_agent(paper_id: str, llm: LLM | None = None) -> dict[str, Any]:
    llm = llm or LLM()
    usage = Usage()
    t0 = time.perf_counter()
    final = build_graph(llm, usage).invoke({"paper_id": paper_id}, {"recursion_limit": 30})
    return {
        "paper_id": paper_id,
        "method": "agent",
        "model": llm.model,
        "title": final["plan"].get("title", ""),
        "task": final["plan"].get("task", ""),
        "claims": final["claims"],
        "dropped": final["dropped"],
        "seconds": round(time.perf_counter() - t0, 2),
        **usage.summary(),
        "log": final["log"],
    }
