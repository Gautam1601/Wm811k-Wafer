"""Experiment Manager — compare pipeline runs, inspect exact config used, review logs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_available_runs, get_manifest_reader
from components.sidebar import render_sidebar

st.set_page_config(page_title="Experiment Manager", page_icon="🗂️", layout="wide")
run_id = render_sidebar()
st.title("🗂️ Experiment Manager")

runs = get_available_runs()
if not runs:
    st.warning("No runs found.")
    st.stop()

st.subheader("All runs")
rows = []
for rid in runs:
    reader = get_manifest_reader(rid)
    statuses = reader.all_stage_statuses()
    n_complete = sum(1 for s in statuses.values() if s["status"] == "complete")
    n_failed = sum(1 for s in statuses.values() if s["status"] == "failed")
    total_time = sum(s.get("elapsed_seconds") or 0 for s in statuses.values())
    best_acc = None
    comp_path = reader.artifact("W8_evaluation", "model_comparison")
    if comp_path and comp_path.exists():
        best_acc = pd.read_parquet(comp_path).iloc[0]["accuracy"]
    rows.append({
        "run_id": rid, "created_at": reader.manifest.get("created_at", "")[:19],
        "stages_complete": f"{n_complete}/{len(statuses)}", "stages_failed": n_failed,
        "total_time_s": round(total_time, 1), "best_accuracy": best_acc,
    })

st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader(f"Config snapshot: `{run_id}`")
if run_id:
    reader = get_manifest_reader(run_id)
    config_path = reader.run_dir / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as fh:
            st.code(fh.read(), language="yaml")
    else:
        st.info("No config.yaml snapshot found for this run.")

    st.subheader("Run log (tail)")
    log_path = reader.run_dir / "logs" / f"{run_id}.log"
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8").splitlines()
        st.code("\n".join(lines[-200:]), language="text")
    else:
        st.info("No log file found for this run.")

    st.subheader("All recorded artifacts")
    artifacts_df = pd.DataFrame(reader.manifest["artifacts"])
    st.dataframe(artifacts_df, use_container_width=True, hide_index=True)
