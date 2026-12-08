"""PaperTrail CLI.

  python run.py ingest                      # parse + index every PDF in papers/ (no LLM)
  python run.py extract --method both       # baseline and/or agent on all papers (or --papers a b)
  python run.py eval                        # compare against complete labels in labels/
  python run.py ask "Which paper reports the lowest WER on UASpeech?"
"""
import argparse
import sys
import time

from papertrail import config, runs, store
from papertrail.pdf import list_paper_ids, load_paper


def cmd_ingest(_):
    for pid in list_paper_ids():
        p = load_paper(pid)
        n = store.index_paper(p)
        print(f"{pid:28s} {p.n_pages:>2} pages  {sum(len(v) for v in p.tables.values()):>2} tables  +{n} chunks")


def cmd_extract(a):
    from papertrail.agent import run_agent
    from papertrail.baseline import run_baseline
    from papertrail.llm import LLM

    llm = LLM(a.provider, a.model)
    methods = ["baseline", "agent"] if a.method == "both" else [a.method]
    pids = a.papers or list_paper_ids()
    for pid in pids:
        for m in methods:
            if not a.force and runs.load_run(m, pid):
                print(f"{pid:28s} {m:8s} cached")
                continue
            try:
                r = (run_baseline if m == "baseline" else run_agent)(pid, llm)
            except Exception as e:
                print(f"{pid:28s} {m:8s} ERROR {type(e).__name__}: {str(e)[:200]}")
                continue
            runs.save_run(r)
            st = [c["check"]["status"] for c in r["claims"]]
            print(f"{pid:28s} {m:8s} {len(st):>2} claims (verified {st.count('verified')}, weak {st.count('weak')}, unsupported {st.count('unsupported')}) dropped {len(r['dropped'])}  {r['seconds']:.1f}s  ${r['cost_usd']:.5f}  {r['llm_calls']} calls")
            time.sleep(a.sleep)


def cmd_eval(_):
    from papertrail.evaluate import evaluate

    per, summary = evaluate()
    if per.empty:
        print("No complete labels with matching runs yet. Label papers in the Streamlit app first.")
        return
    per.to_csv(config.RESULTS_DIR / "per_paper.csv", index=False)
    summary.to_csv(config.RESULTS_DIR / "summary.csv")
    labelers = sorted(per["labeler"].unique())
    md = ["# PaperTrail evaluation", "", f"Papers with complete gold labels: {per.paper_id.nunique()}  (labelers: {', '.join(labelers)})", "", summary.T.round(4).to_markdown(), ""]
    (config.RESULTS_DIR / "report.md").write_text("\n".join(md), encoding="utf-8")
    import pandas as pd

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.T.round(4))
    print(f"\nWritten to {config.RESULTS_DIR}")


def cmd_ask(a):
    from papertrail.ask import ask

    r = ask(" ".join(a.question))
    print(r["answer"])
    print("\nUnsupported numbers in answer:", r["unsupported_numbers"] or "none")
    print(f"{r['seconds']}s  ${r['cost_usd']:.5f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    e = sub.add_parser("extract")
    e.add_argument("--method", choices=["baseline", "agent", "both"], default="both")
    e.add_argument("--papers", nargs="*")
    e.add_argument("--provider", default=None)
    e.add_argument("--model", default=None)
    e.add_argument("--force", action="store_true")
    e.add_argument("--sleep", type=float, default=2.0, help="pause between papers (free-tier rate limits)")
    sub.add_parser("eval")
    q = sub.add_parser("ask")
    q.add_argument("question", nargs="+")
    a = ap.parse_args()
    {"ingest": cmd_ingest, "extract": cmd_extract, "eval": cmd_eval, "ask": cmd_ask}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
