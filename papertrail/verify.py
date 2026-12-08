"""Deterministic claim checker: no LLM involved, so it cannot itself hallucinate.

A claim is
  * verified     - its number appears in the paper AND its evidence quote matches the cited page
                   (±1 page) AND the quote contains the number
  * weak         - the number appears somewhere in the paper, but the evidence does not line up
  * unsupported  - the number appears nowhere in the paper (made up, or silently converted)
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from rapidfuzz import fuzz

from .pdf import Paper

NUM_RE = re.compile(r"(?<![\w.])[-−–]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-−–]?\d*\.?\d+")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("−", "-").replace("–", "-").replace("ﬁ", "fi").replace("ﬂ", "fl")
    s = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def mnorm(s: str) -> str:
    """Normalisation for quote matching: ignores table markup so '| 0.95 | 0.93 |' matches '0.95\\n0.93'."""
    s = norm(s).replace("<br>", " ")
    s = re.sub(r"[|*_`#]+|-{3,}", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def to_float(tok: str) -> float | None:
    tok = tok.replace(",", "").replace("−", "-").replace("–", "-")
    try:
        return float(tok)
    except ValueError:
        return None


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM_RE.finditer(norm(text)):
        v = to_float(m.group(0))
        if v is not None:
            out.append(v)
            out.append(abs(v))
    return out


def parse_value(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    nums = NUM_RE.findall(norm(str(value)))
    return to_float(nums[0]) if nums else None


def _eq(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 + 1e-9 * abs(b)


@lru_cache(maxsize=64)
def _doc_numbers(paper_id: str, text: str) -> frozenset:
    return frozenset(round(x, 6) for x in numbers_in(text))


def number_in_doc(v: float, paper: Paper) -> bool:
    return round(v, 6) in _doc_numbers(paper.paper_id, paper.full_text(with_markers=False))


def check_claim(claim: dict, paper: Paper) -> dict:
    reasons = []
    v = parse_value(claim.get("value"))
    if v is None:
        return {"status": "unsupported", "reasons": ["value is not a number"], "quote_score": 0, "found_page": None}

    in_doc = number_in_doc(v, paper)
    if not in_doc:
        reasons.append(f"number {claim.get('value')} does not appear anywhere in the paper")

    quote = mnorm(claim.get("quote", ""))
    try:
        cited = int(claim.get("page") or 0)
    except (TypeError, ValueError):
        cited = 0
    best, best_page = 0.0, None
    pages = [p for p in (cited, cited - 1, cited + 1) if 1 <= p <= paper.n_pages] or list(range(1, paper.n_pages + 1))
    if quote:
        for p in pages:
            s = fuzz.partial_ratio(quote, mnorm(paper.page_text(p)))
            if s > best:
                best, best_page = s, p
    quote_ok = best >= 85
    num_in_quote = any(_eq(v, x) for x in numbers_in(quote))
    if not quote:
        reasons.append("no evidence quote")
    elif not quote_ok:
        reasons.append(f"evidence quote not found on cited page {cited} (match {best:.0f}%)")
    elif not num_in_quote:
        reasons.append("evidence quote does not contain the number")

    # context fields should be grounded in the paper too
    full = norm(paper.full_text(with_markers=False))
    for fld in ("dataset", "model"):
        val = norm(str(claim.get(fld, "")))
        if val and val not in ("n/a", "overall", "unknown") and fuzz.partial_ratio(val, full) < 80:
            reasons.append(f"{fld} '{claim.get(fld)}' not found in paper")

    if in_doc and quote_ok and num_in_quote:
        status = "verified"
    elif in_doc:
        status = "weak"
    else:
        status = "unsupported"
    return {"status": status, "reasons": reasons, "quote_score": round(best, 1), "found_page": best_page}


def check_all(claims: list[dict], paper: Paper) -> list[dict]:
    return [{**c, "check": check_claim(c, paper)} for c in claims]


def check_answer_numbers(answer: str, allowed_text: str) -> list[str]:
    """Numbers in a free-text answer that do not occur in the allowed evidence (citations stripped)."""
    body = re.sub(r"\[[^\]]*\]", " ", answer)
    allowed = {round(x, 6) for x in numbers_in(allowed_text)}
    bad = []
    for m in NUM_RE.finditer(norm(body)):
        v = to_float(m.group(0))
        if v is None or (abs(v) <= 20 and float(v).is_integer()):
            continue  # ignore small integers (list numbering, "3 papers")
        if round(v, 6) not in allowed and round(abs(v), 6) not in allowed:
            bad.append(m.group(0))
    return sorted(set(bad))
