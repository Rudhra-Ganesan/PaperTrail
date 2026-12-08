"""Persist extraction runs and gold labels as JSON files."""
from __future__ import annotations

import json

from . import config


def run_path(method: str, paper_id: str):
    d = config.RUNS_DIR / method
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{paper_id}.json"


def save_run(run: dict):
    run_path(run["method"], run["paper_id"]).write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")


def load_run(method: str, paper_id: str) -> dict | None:
    p = run_path(method, paper_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def all_runs(method: str) -> list[dict]:
    d = config.RUNS_DIR / method
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))] if d.exists() else []


def label_path(paper_id: str):
    return config.LABELS_DIR / f"{paper_id}.json"


def load_label(paper_id: str) -> dict | None:
    p = label_path(paper_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_label(label: dict):
    label_path(label["paper_id"]).write_text(json.dumps(label, indent=1, ensure_ascii=False), encoding="utf-8")


def all_labels(complete_only: bool = True) -> list[dict]:
    out = []
    for p in sorted(config.LABELS_DIR.glob("*.json")):
        lab = json.loads(p.read_text(encoding="utf-8"))
        if lab.get("complete") or not complete_only:
            out.append(lab)
    return out
