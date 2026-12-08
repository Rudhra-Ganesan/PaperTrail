"""Baseline vs agent against hand labels.

Matching: a predicted claim matches a gold claim when the numbers are equal AND the metric and dataset
names agree (fuzzy token match). Matching is one-to-one (greedy, best score first).
"""
from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz

from . import runs
from .pdf import load_paper
from .verify import norm, number_in_doc, parse_value

METRIC_T, DATASET_T, MODEL_T, COND_T = 60, 60, 60, 50


def _sim(a, b) -> float:
    a, b = norm(str(a or "")), norm(str(b or ""))
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    return max(fuzz.token_set_ratio(a, b), fuzz.partial_ratio(a, b) if min(len(a), len(b)) >= 3 else 0)


def _num_eq(a, b) -> bool:
    x, y = parse_value(a), parse_value(b)
    return x is not None and y is not None and abs(x - y) <= 1e-6 * max(1.0, abs(y))


def match(pred: list[dict], gold: list[dict]):
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if not _num_eq(p.get("value"), g.get("value")):
                continue
            ms, ds = _sim(p.get("metric"), g.get("metric")), _sim(p.get("dataset"), g.get("dataset"))
            if ms >= METRIC_T and ds >= DATASET_T:
                cands.append((ms + ds, i, j))
    cands.sort(reverse=True)
    used_p, used_g, pairs = set(), set(), []
    for _, i, j in cands:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j))
    return pairs


def score_paper(run: dict, label: dict) -> dict:
    pred, gold = run["claims"], label["claims"]
    pairs = match(pred, gold)
    tp = len(pairs)
    ctx_ok = sum(
        _sim(pred[i].get("model"), gold[j].get("model")) >= MODEL_T
        and _sim(pred[i].get("condition"), gold[j].get("condition")) >= COND_T
        for i, j in pairs
    )
    value_hits = sum(any(_num_eq(g.get("value"), p.get("value")) for p in pred) for g in gold)
    paper = load_paper(run["paper_id"])
    made_up = sum(1 for p in pred if (v := parse_value(p.get("value"))) is None or not number_in_doc(v, paper))
    unverified = sum(1 for p in pred if p.get("check", {}).get("status") != "verified")
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gold) if gold else 0.0
    return {
        "paper_id": run["paper_id"],
        "method": run["method"],
        "n_pred": len(pred),
        "n_gold": len(gold),
        "tp": tp,
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "value_recall": value_hits / len(gold) if gold else 0.0,
        "context_acc": ctx_ok / tp if tp else 0.0,
        "made_up": made_up,
        "made_up_rate": made_up / len(pred) if pred else 0.0,
        "unverified_rate": unverified / len(pred) if pred else 0.0,
        "seconds": run["seconds"],
        "cost_usd": run["cost_usd"],
        "tokens": run["input_tokens"] + run["output_tokens"],
        "manual_seconds": label.get("seconds_spent") or float("nan"),  # 0 = not timed
        "labeler": label.get("labeler", ""),
    }


def evaluate(methods=("baseline", "agent")) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for label in runs.all_labels(complete_only=True):
        for m in methods:
            run = runs.load_run(m, label["paper_id"])
            if run:
                rows.append(score_paper(run, label))
    per_paper = pd.DataFrame(rows)
    if per_paper.empty:
        return per_paper, per_paper
    g = per_paper.groupby("method")
    summary = pd.DataFrame(
        {
            "papers": g.size(),
            # micro-averaged extraction scores
            "precision": g["tp"].sum() / g["n_pred"].sum(),
            "recall": g["tp"].sum() / g["n_gold"].sum(),
            "value_recall": g.apply(lambda d: (d["value_recall"] * d["n_gold"]).sum() / d["n_gold"].sum()),
            "context_acc": g.apply(lambda d: d["tp"].sum() and (d["context_acc"] * d["tp"]).sum() / d["tp"].sum()),
            "made_up_numbers": g["made_up"].sum(),
            "made_up_rate": g["made_up"].sum() / g["n_pred"].sum(),
            "unverified_rate": g.apply(lambda d: (d["unverified_rate"] * d["n_pred"]).sum() / max(d["n_pred"].sum(), 1)),
            "sec_per_paper": g["seconds"].mean(),
            "manual_sec_per_paper": g["manual_seconds"].mean(),
            "cost_per_paper_usd": g["cost_usd"].mean(),
            "tokens_per_paper": g["tokens"].mean(),
        }
    )
    summary["f1"] = 2 * summary.precision * summary.recall / (summary.precision + summary.recall)
    summary["speedup_vs_manual"] = summary.manual_sec_per_paper / summary.sec_per_paper
    cols = ["papers", "precision", "recall", "f1", "value_recall", "context_acc", "made_up_numbers", "made_up_rate", "unverified_rate", "sec_per_paper", "manual_sec_per_paper", "speedup_vs_manual", "cost_per_paper_usd", "tokens_per_paper"]
    return per_paper, summary[cols]
