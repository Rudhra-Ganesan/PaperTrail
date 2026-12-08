# PaperTrail

A literature-review agent that **checks its own claims**.

LLMs misquote numbers, and a WER of 12.3 means nothing without the dataset, the model and the speaker
severity behind it. PaperTrail extracts every headline result as
`(metric, value, dataset, model, condition, page, verbatim quote)`, then a deterministic checker that cannot
hallucinate confirms each number really appears in the paper, on the cited page, inside the quoted evidence.
Claims that fail go back through a repair loop and are fixed or dropped.

## Architecture

```
            ┌──────── LangGraph agent ────────────────────────────────────────────┐
 PDF ─► ingest ─► plan ─► retrieve ─► extract ─► verify ──ok──► finalize ─► claims
 (PyMuPDF   (LLM reads   (Chroma:     (LLM, JSON   (no LLM:        (drop numbers
  text +     abstract,    planned +    claims w/    number in doc?   not in paper)
  tables)    plans        fixed        quote+page)  quote on page?
             queries)     queries +                 dataset/model
                          all tables)               in paper?)
                                                       │ problems & round < 2
                                                       ▼
                                                    repair (targeted retrieval + cited page,
                                                            LLM fixes or drops each claim) ─► verify
            └─────────────────────────────────────────────────────────────────────┘
 Baseline: whole paper ─► one prompt (same instructions) ─► claims (checked only for measurement)
```

| Piece | File |
|---|---|
| LLM wrapper (Gemini / Groq / Ollama, tokens + cost per call) | `papertrail/llm.py` |
| PDF text + table extraction, chunking | `papertrail/pdf.py` |
| Chroma store (local MiniLM embeddings, $0) | `papertrail/store.py` |
| Deterministic claim checker | `papertrail/verify.py` |
| Agent graph | `papertrail/agent.py` |
| Single-prompt baseline | `papertrail/baseline.py` |
| Evaluation vs gold labels | `papertrail/evaluate.py` |
| Literature Q&A with answer-number check | `papertrail/ask.py` |
| UI (library, claims, compare/ask, labeling with timer, evaluation) | `app.py` |

## Setup

```powershell
conda create -y -p .venv python=3.12
.venv\python.exe -m pip install -r requirements.txt
copy .env.example .env   # then paste your GEMINI_API_KEY (free key from aistudio.google.com)
```

## Workflow

```powershell
.venv\python.exe scripts\download_papers.py     # 20 varied arXiv papers -> papers/
.venv\python.exe run.py ingest                  # parse + index, no LLM
.venv\python.exe run.py extract --method both   # baseline + agent on every paper
.venv\python.exe -m streamlit run app.py        # label 20 papers in the "Label (gold)" tab
.venv\python.exe run.py eval                    # results/report.md, summary.csv, per_paper.csv
```

## Metrics

| Metric | Meaning |
|---|---|
| precision / recall / F1 | claim matches gold if the number is equal **and** metric + dataset agree (fuzzy), one-to-one |
| value_recall | share of gold numbers found at all, ignoring context |
| context_acc | among matched claims, model **and** condition (e.g. severity) also correct |
| made_up_rate | share of output claims whose number appears **nowhere** in the paper (needs no gold) |
| unverified_rate | share of output claims whose evidence quote does not line up with the cited page |
| sec_per_paper vs manual_sec_per_paper | wall-clock time vs your timed labeling in the UI |
| cost_per_paper_usd | tokens × paid-tier list price in `config.PRICES` (the free tier is $0) |

Only labels marked **complete** count. Labels with labeler `claude-demo` were made by Claude to smoke-test
the pipeline. Replace them with your own before you report numbers.
