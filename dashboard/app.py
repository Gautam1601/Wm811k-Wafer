"""WM811K Wafer Defect Analysis Platform — executive dashboard.

Entry point. This file and every page under `pages/` are read-only
consumers of `results/<run_id>/metadata.json` and its cached artifacts —
nothing here trains a model, extracts a feature, computes an embedding,
or runs any explainability method. If a number or figure isn't already
sitting in a cached artifact, this dashboard cannot show it — that's by
design (see README §Dashboard architecture).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from components.data_loader import get_manifest_reader, load_json_cached
from components.sidebar import render_sidebar

st.set_page_config(
    page_title="WM811K Wafer Defect Platform",
    page_icon="🔬",
    layout="wide",
)

run_id = render_sidebar()

st.title("WM811K Wafer Defect Analysis Platform")
st.caption("Semiconductor wafer map defect classification — research pipeline overview")

if run_id is None:
    st.info(
        "No pipeline runs found yet.\n\n"
        "```bash\n"
        "python scripts/generate_synthetic_wm811k.py --out data/raw/LSWMD.pkl   # or use the real dataset\n"
        "python main.py --run-id my_first_run\n"
        "streamlit run dashboard/app.py\n"
        "```"
    )
    st.stop()

reader = get_manifest_reader(run_id)
statuses = reader.all_stage_statuses()

col1, col2, col3, col4 = st.columns(4)
n_complete = sum(1 for s in statuses.values() if s["status"] == "complete")
n_skipped = sum(1 for s in statuses.values() if s["status"] == "skipped")
n_failed = sum(1 for s in statuses.values() if s["status"] == "failed")
total_elapsed = sum(s.get("elapsed_seconds") or 0 for s in statuses.values())

col1.metric("Stages complete", f"{n_complete}/{len(statuses)}")
col2.metric("Stages skipped", n_skipped)
col3.metric("Stages failed", n_failed)
col4.metric("Total pipeline time", f"{total_elapsed:.1f}s")

st.markdown("---")

# -- ingestion snapshot --------------------------------------------------------
report_path = reader.artifact("W1_ingestion", "validation_report")
if report_path and report_path.exists():
    report = load_json_cached(str(report_path))
    st.subheader("Dataset overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Valid wafers", f"{report['valid_rows']:,}")
    c2.metric("Dropped (malformed)", f"{report['dropped_rows']:,}")
    c3.metric("Failure classes observed", len([k for k in report["label_counts"] if k != "unlabeled"]))

    with st.expander("Label distribution"):
        st.bar_chart(report["label_counts"])

st.markdown("---")
st.subheader("Best model so far")

comparison_path = reader.artifact("W8_evaluation", "model_comparison")
if comparison_path and comparison_path.exists():
    import pandas as pd
    comparison = pd.read_parquet(comparison_path)
    best = comparison.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", best["model"])
    c2.metric("Accuracy", f"{best['accuracy']:.3f}")
    c3.metric("F1 (macro)", f"{best['f1_macro']:.3f}")
    roc = best["roc_auc_macro"]
    c4.metric("ROC-AUC (macro)", f"{roc:.3f}" if roc is not None else "—")
else:
    st.info("Model evaluation (W8) hasn't run yet for this run.")

st.markdown("---")
st.caption(
    "Use the pages in the left sidebar to explore the dataset, preprocessing, "
    "engineered features, model zoo, explainability, and evaluation for this run."
)
