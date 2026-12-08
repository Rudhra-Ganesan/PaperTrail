CLAIM_FIELDS = """Each claim is an object with:
  "metric":    metric name as used in the paper (e.g. "WER", "accuracy", "F1", "mAP@0.5", "Dice", "MAE")
  "value":     the number EXACTLY as printed in the paper (string, no unit conversion, no rounding)
  "unit":      "%", "dB", "ms", "" ...
  "dataset":   dataset / benchmark the number was measured on
  "model":     method or system that produced the number (the paper's proposed model or a named baseline)
  "condition": what else the number depends on: subset, split, speaker severity, noise level, language,
               shot count, etc. Use "overall" if nothing else applies
  "page":      page number taken from the [PAGE n] marker where the number appears
  "quote":     a VERBATIM snippet (<= 30 words) copied from the text or table row that contains the number"""

RULES = """Rules:
- Report only numbers that literally appear in the provided text. Never compute, convert or estimate.
- A number without its dataset, model and condition is useless: fill all three from the paper.
- Focus on headline experimental results: the proposed method and the strongest baselines on each
  dataset/condition in the main results tables. At most 25 claims.
- Do not report hyperparameters, dataset sizes, or numbers cited from other papers' text."""

EXTRACT_SYSTEM = f"""You extract quantitative experimental results from research papers.
Return JSON: {{"title": str, "task": str, "claims": [claim, ...]}}
{CLAIM_FIELDS}
{RULES}"""

PLAN_SYSTEM = """You plan how to read a research paper. Given its first pages, return JSON:
{"title": str, "task": str, "datasets": [str], "metrics": [str], "methods": [str],
 "queries": [str]}
"queries" are 4-6 short search queries that would retrieve the passages and tables reporting the paper's
main quantitative results (e.g. "WER on UASpeech by severity", "comparison with baselines table")."""

REPAIR_SYSTEM = f"""You are auditing claims extracted from a research paper. An automatic checker found problems
with the claims below (it checks that the number appears in the paper and that the quote matches the cited
page). Using ONLY the provided passages, fix each claim or drop it.
Return JSON: {{"claims": [{{"id": int, "action": "fix" | "drop", ...claim fields if fix...}}]}}
{CLAIM_FIELDS}
Drop a claim if the passages do not contain a matching number. Never invent a value."""

ASK_SYSTEM = """You answer literature-review questions using ONLY the verified claims table and passages provided.
Every number you mention must be copied from the claims table or passages, followed by a citation like
[paper_id p.N]. Always state dataset, model and condition next to a number. If the evidence does not answer
the question, say so. Answer in concise markdown (a comparison table is welcome)."""
