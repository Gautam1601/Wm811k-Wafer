"""Feature Selection — variance/correlation/mutual-info audit trail + PCA projection."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_json_cached, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Feature Selection", page_icon="🎯", layout="wide")
run_id = render_sidebar()
st.title("🎯 Feature Selection")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
report_path = reader.artifact("W4_feature_selection", "selection_report")
pca_path = reader.artifact("W4_feature_selection", "pca_projection")

if report_path is None:
    st.warning("W4_feature_selection artifacts not available for this run.")
    st.stop()

report = load_json_cached(str(report_path))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Candidate features", report["n_candidate_features"])
c2.metric("After variance filter", report["n_after_variance_filter"])
c3.metric("After correlation prune", report["n_after_correlation_prune"])
c4.metric("Final selected", report["n_selected"])

st.subheader("Mutual information ranking")
mi_df = pd.DataFrame(report["mutual_info_ranking"])
st.bar_chart(mi_df.set_index("feature").head(30))

with st.expander(f"Dropped by variance threshold ({len(report['dropped_by_variance'])})"):
    st.write(", ".join(report["dropped_by_variance"]) or "—")

with st.expander(f"Dropped by correlation pruning ({len(report['dropped_by_correlation'])})"):
    st.write(", ".join(report["dropped_by_correlation"]) or "—")

st.markdown("---")
st.subheader("PCA projection (labeled wafers)")
if pca_path and pca_path.exists():
    pca_df = load_parquet_cached(str(pca_path))
    evr = report.get("pca_explained_variance_ratio", [])
    if evr:
        st.caption(f"PC1 explains {evr[0]*100:.1f}% of variance, PC2 {evr[1]*100:.1f}% (of {len(evr)} components computed)")
    st.scatter_chart(pca_df, x="PC1", y="PC2", color="failure_type")
else:
    st.info("PCA projection not available for this run.")
