"""Single-prompt baseline: whole paper in, claims out. No retrieval, no checking."""
from __future__ import annotations

import time

from .llm import LLM, Usage, parse_json
from .pdf import load_paper
from .prompts import EXTRACT_SYSTEM
from .verify import check_all

MAX_CHARS = 120_000  # ~30k tokens; fits all short papers on free-tier context windows


def run_baseline(paper_id: str, llm: LLM | None = None) -> dict:
    llm = llm or LLM()
    usage = Usage()
    t0 = time.perf_counter()
    paper = load_paper(paper_id)
    text = paper.full_text(max_chars=MAX_CHARS)
    raw = llm.complete(EXTRACT_SYSTEM, f"Paper text:\n\n{text}", usage)
    try:
        data = parse_json(raw)
    except Exception:
        data = {"claims": [], "error": raw[:500]}
    claims = [c for c in data.get("claims", []) if isinstance(c, dict)]
    seconds = time.perf_counter() - t0
    # The baseline keeps everything; checks are attached for *measurement* only.
    return {
        "paper_id": paper_id,
        "method": "baseline",
        "model": llm.model,
        "title": data.get("title", ""),
        "task": data.get("task", ""),
        "claims": check_all(claims, paper),
        "dropped": [],
        "seconds": round(seconds, 2),
        **usage.summary(),
        "log": ["single prompt over full text"],
    }
