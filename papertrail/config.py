"""Central configuration: provider, model, paths and the price table used for cost-per-query."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PAPERS_DIR = ROOT / "papers"
DATA_DIR = ROOT / "data"
CHROMA_DIR = DATA_DIR / "chroma"
RUNS_DIR = DATA_DIR / "runs"
LABELS_DIR = ROOT / "labels"
RESULTS_DIR = ROOT / "results"
CATALOG = DATA_DIR / "papers.csv"

for d in (PAPERS_DIR, DATA_DIR, RUNS_DIR, LABELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# "gemini" (default), "groq" or "ollama"
PROVIDER = os.getenv("PAPERTRAIL_PROVIDER", "gemini").lower()

DEFAULT_MODELS = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    "ollama": os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
}

# USD per 1M tokens (input, output). Free tiers cost $0 in practice; these are the
# *paid-tier list prices* so "cost per query" reflects what it would cost at scale.
# Edit to match the current pricing page of your provider.
PRICES = {
    "gemini-flash-lite": (0.30, 2.50),
    "gemini-flash": (0.30, 2.50),
    "llama-3.3-70b": (0.59, 0.79),
    "llama-3.1-8b": (0.05, 0.08),
    "ollama": (0.0, 0.0),
}


def default_model(provider: str) -> str:
    return DEFAULT_MODELS[provider]


def price_for(model: str) -> tuple[float, float]:
    import re

    def strip(s):  # gemini-3.5-flash-lite -> gemini-flash-lite, so version bumps keep matching
        return re.sub(r"-\d+(\.\d+)*(?=-|$)", "", s.lower().removeprefix("models/"))

    m = strip(model)
    if PROVIDER == "ollama" or ":" in m:
        return PRICES["ollama"]
    # exact key first, then longest stripped key contained in the name ("flash-lite" beats "flash")
    if model.lower() in PRICES:
        return PRICES[model.lower()]
    for key in sorted(PRICES, key=lambda k: len(strip(k)), reverse=True):
        if key in model.lower() or strip(key) in m:
            return PRICES[key]
    return (0.0, 0.0)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = price_for(model)
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout
