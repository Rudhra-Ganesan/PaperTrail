"""PaperTrail Streamlit UI.  Run:  streamlit run app.py"""
import time

import pymupdf as fitz
import pandas as pd
import streamlit as st

from papertrail import config, runs, store
from papertrail.pdf import list_paper_ids, load_paper

st.set_page_config(page_title="PaperTrail", layout="wide")

STATUS_ICON = {"verified": "✅", "weak": "⚠️", "unsupported": "❌"}
CLAIM_COLS = ["metric", "value", "unit", "dataset", "model", "condition", "page"]


@st.cache_resource
def get_llm(provider, model):
    from papertrail.llm import LLM

    return LLM(provider, model or None)


def catalog() -> pd.DataFrame:
    ids = list_paper_ids()
    cat = pd.read_csv(config.CATALOG) if config.CATALOG.exists() else pd.DataFrame(columns=["paper_id"])
    df = pd.DataFrame({"paper_id": ids}).merge(cat, on="paper_id", how="left")
    df["baseline"] = [("✓" if runs.load_run("baseline", p) else "") for p in ids]
    df["agent"] = [("✓" if runs.load_run("agent", p) else "") for p in ids]
    labs = {p: runs.load_label(p) for p in ids}
    df["label"] = [("complete" if l and l.get("complete") else "draft" if l else "") for l in labs.values()]
    return df


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("📄 PaperTrail")
    st.caption("A literature-review agent that checks its own claims.")
    provider = st.selectbox("LLM provider", ["gemini", "groq", "ollama"], index=["gemini", "groq", "ollama"].index(config.PROVIDER))
    model = st.text_input("Model", value=config.default_model(provider))
    pin, pout = config.price_for(model)
    st.caption(f"Price table: ${pin}/M in, ${pout}/M out (edit in papertrail/config.py)")
    papers = list_paper_ids()
    st.metric("Papers", len(papers))

tab_lib, tab_claims, tab_ask, tab_label, tab_eval = st.tabs(["Library", "Claims", "Ask / Compare", "Label (gold)", "Evaluation"])

# ---------------- library ----------------
with tab_lib:
    st.subheader("Library")
    up = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    for f in up or []:
        dest = config.PAPERS_DIR / f.name.replace(" ", "_")
        if not dest.exists():
            dest.write_bytes(f.getbuffer())
            st.success(f"Added {dest.name}")
    st.dataframe(catalog(), use_container_width=True, hide_index=True,
                 column_config={"url": st.column_config.LinkColumn("arXiv")})
    c1, c2, c3 = st.columns(3)
    if c1.button("Index all papers (no LLM)"):
        with st.spinner("Parsing and embedding..."):
            for pid in papers:
                store.index_paper(load_paper(pid))
        st.success("Indexed.")
    sel = c2.multiselect("Papers to process", papers)
    method = c3.radio("Method", ["agent", "baseline", "both"], horizontal=True)
    if st.button("Run extraction", type="primary", disabled=not sel):
        from papertrail.agent import run_agent
        from papertrail.baseline import run_baseline

        try:
            llm = get_llm(provider, model)
        except Exception as e:
            st.error(str(e))
            st.stop()
        ms = ["baseline", "agent"] if method == "both" else [method]
        prog = st.progress(0.0)
        for i, pid in enumerate(sel):
            for m in ms:
                with st.status(f"{m} · {pid}") as s:
                    r = (run_baseline if m == "baseline" else run_agent)(pid, llm)
                    runs.save_run(r)
                    for line in r["log"]:
                        st.write(line)
                    s.update(label=f"{m} · {pid}: {len(r['claims'])} claims, {r['seconds']}s, ${r['cost_usd']:.5f}", state="complete")
            prog.progress((i + 1) / len(sel))

# ---------------- claims ----------------
with tab_claims:
    if not papers:
        st.info("No papers yet.")
    else:
        c1, c2 = st.columns([3, 1])
        pid = c1.selectbox("Paper", papers, key="claims_pid")
        m = c2.radio("Method", ["agent", "baseline"], horizontal=True, key="claims_m")
        r = runs.load_run(m, pid)
        if not r:
            st.info("Not processed yet: run extraction in the Library tab.")
        else:
            st.markdown(f"**{r.get('title','')}** · _{r.get('task','')}_")
            k = st.columns(5)
            sts = [c["check"]["status"] for c in r["claims"]]
            k[0].metric("Claims kept", len(r["claims"]))
            k[1].metric("Verified", sts.count("verified"))
            k[2].metric("Dropped by agent", len(r["dropped"]))
            k[3].metric("Time", f"{r['seconds']:.1f}s")
            k[4].metric("Cost", f"${r['cost_usd']:.5f}")
            rows = [{"": STATUS_ICON[c["check"]["status"]], **{f: c.get(f, "") for f in CLAIM_COLS}, "evidence": c.get("quote", ""), "checker notes": "; ".join(c["check"]["reasons"])} for c in r["claims"]]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            if r["dropped"]:
                with st.expander(f"Dropped claims ({len(r['dropped'])}): what the checker caught"):
                    st.dataframe(pd.DataFrame([{**{f: c.get(f, "") for f in CLAIM_COLS}, "reason": c.get("dropped_reason", ""), "notes": "; ".join(c.get("check", {}).get("reasons", []))} for c in r["dropped"]]), use_container_width=True, hide_index=True)
            with st.expander("Agent trace"):
                for line in r["log"]:
                    st.text(line)

# ---------------- ask ----------------
with tab_ask:
    from papertrail.ask import claims_table

    st.subheader("Compare papers")
    t = claims_table()
    if t.empty:
        st.info("Run the agent on some papers first.")
    else:
        f1, f2 = st.columns(2)
        mf = f1.multiselect("Metric", sorted(t.metric.astype(str).unique()))
        df_ = f2.multiselect("Dataset", sorted(t.dataset.astype(str).unique()))
        mask = pd.Series(True, index=t.index)
        if mf:
            mask &= t.metric.isin(mf)
        if df_:
            mask &= t.dataset.isin(df_)
        v = t[mask]
        st.dataframe(v, use_container_width=True, hide_index=True)
    st.subheader("Ask")
    q = st.text_input("Question", placeholder="Which papers report results by speaker severity, and what were the numbers?")
    if st.button("Ask", disabled=not q):
        from papertrail.ask import ask

        with st.spinner("Thinking..."):
            res = ask(q, get_llm(provider, model))
        st.markdown(res["answer"])
        if res["unsupported_numbers"]:
            st.error(f"Checker: these numbers in the answer are not in any verified claim or retrieved passage: {', '.join(res['unsupported_numbers'])}")
        else:
            st.success("Checker: every number in the answer is backed by a verified claim or passage.")
        st.caption(f"{res['seconds']}s · ${res['cost_usd']:.5f} · {res['input_tokens']}+{res['output_tokens']} tokens")
        with st.expander("Retrieved passages"):
            for h in res["sources"]:
                st.markdown(f"**{h['paper_id']} p.{h['page']}**  \n{h['text'][:600]}")

# ---------------- label ----------------
with tab_label:
    st.subheader("Gold labels (hand-made)")
    with st.expander("Labeling guidelines", expanded=False):
        st.markdown(
            """
- Label the **headline results**: the main results table(s), the proposed method and the strongest baselines, every dataset/condition.
- **value**: exactly as printed. **condition**: split / subset / severity / noise / shots, or `overall`.
- Do **not** look at the model outputs while labeling (avoid anchoring).
- The timer runs while this paper is open; press **Save** when you pause. Time is the manual baseline.
- Tick **complete** when done; only complete labels are used in evaluation.
"""
        )
    if papers:
        pid = st.selectbox("Paper", papers, key="label_pid")
        lab = runs.load_label(pid) or {"paper_id": pid, "labeler": "", "seconds_spent": 0, "complete": False, "claims": []}
        starts = st.session_state.setdefault("label_start", {})
        starts.setdefault(pid, time.time())
        left, right = st.columns([1.1, 1])
        with left:
            paper = load_paper(pid)
            pg = st.number_input("Page", 1, paper.n_pages, 1, key=f"pg_{pid}")
            doc = fitz.open(paper.path)
            pix = doc[pg - 1].get_pixmap(matrix=fitz.Matrix(1.6, 1.6))
            st.image(pix.tobytes("png"), use_container_width=True)
            doc.close()
        with right:
            labeler = st.text_input("Labeler", value=lab.get("labeler") or "", key=f"lb_{pid}")
            elapsed = lab.get("seconds_spent", 0) + (time.time() - starts[pid])
            st.caption(f"Time on this paper: {elapsed/60:.1f} min")
            base = pd.DataFrame(lab["claims"] or [], columns=CLAIM_COLS)
            edited = st.data_editor(base, num_rows="dynamic", use_container_width=True, key=f"ed_{pid}",
                                    column_config={"page": st.column_config.NumberColumn(min_value=1, step=1)})
            complete = st.checkbox("Labeling complete for this paper", value=lab.get("complete", False), key=f"cp_{pid}")
            if st.button("Save", type="primary"):
                now = time.time()
                claims = [{k: ("" if pd.isna(v) else v) for k, v in row.items()} for row in edited.to_dict("records") if str(row.get("value", "")).strip() not in ("", "nan", "None")]
                for c in claims:
                    c["value"] = str(c["value"])
                    c["page"] = int(c["page"]) if str(c.get("page", "")).strip() not in ("", "nan") else None
                lab.update(labeler=labeler, claims=claims, complete=complete, seconds_spent=round(lab.get("seconds_spent", 0) + now - starts[pid], 1))
                starts[pid] = now
                runs.save_label(lab)
                st.success(f"Saved {len(claims)} gold claims ({lab['seconds_spent']/60:.1f} min total).")

# ---------------- evaluation ----------------
with tab_eval:
    st.subheader("Baseline vs agent")
    from papertrail.evaluate import evaluate

    per, summary = evaluate()
    if per.empty:
        st.info("Needs complete gold labels plus baseline and agent runs on the same papers.")
    else:
        labelers = sorted(per.labeler.unique())
        st.caption(f"{per.paper_id.nunique()} labeled papers · labelers: {', '.join(labelers)}")
        if any("demo" in l for l in labelers):
            st.warning("Includes demo labels made by Claude. Replace them with your own before reporting numbers.")
        s = summary.T
        st.dataframe(s.style.format("{:.3f}"), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.bar_chart(summary[["precision", "recall", "f1"]].T)
        c2.bar_chart(summary[["made_up_rate", "unverified_rate"]].T)
        c3.bar_chart(summary[["sec_per_paper", "manual_sec_per_paper"]].T)
        st.dataframe(per, use_container_width=True, hide_index=True)
