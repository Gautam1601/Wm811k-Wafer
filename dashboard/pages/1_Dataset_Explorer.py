"""Dataset Explorer — W1 ingestion results: schema, validity, label distribution."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_json_cached, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Dataset Explorer", page_icon="📊", layout="wide")
run_id = render_sidebar()
st.title("📊 Dataset Explorer")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
metadata_path = reader.artifact("W1_ingestion", "metadata")
report_path = reader.artifact("W1_ingestion", "validation_report")

if metadata_path is None or not metadata_path.exists():
    st.warning("W1_ingestion hasn't produced a metadata artifact for this run.")
    st.stop()

metadata = load_parquet_cached(str(metadata_path))
report = load_json_cached(str(report_path)) if report_path else {}

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total wafers", f"{report.get('total_rows', len(metadata)):,}")
c2.metric("Valid wafers", f"{len(metadata):,}")
c3.metric("Dropped", f"{report.get('dropped_rows', 0):,}")
c4.metric("Unlabeled", f"{int((metadata['failure_type'] == 'unlabeled').sum()):,}")

st.subheader("Label distribution")
label_counts = metadata["failure_type"].value_counts()
st.bar_chart(label_counts)

st.subheader("Wafer dimension distribution")
dim_col1, dim_col2 = st.columns(2)
with dim_col1:
    st.markdown("**Height distribution**")
    st.bar_chart(metadata["height"].value_counts().sort_index())
with dim_col2:
    st.markdown("**Width distribution**")
    st.bar_chart(metadata["width"].value_counts().sort_index())

st.subheader("Train / test split (as encoded in the source dataset)")
st.bar_chart(metadata["split"].value_counts())

if report.get("issue_counts"):
    st.subheader("Validation issues (dropped rows)")
    issues_df = pd.DataFrame(
        [{"reason": k, "count": v} for k, v in report["issue_counts"].items()]
    ).sort_values("count", ascending=False)
    st.dataframe(issues_df, use_container_width=True, hide_index=True)
else:
    st.success("No validation issues recorded — every row in the source file passed schema/integrity checks.")

st.subheader("Raw metadata sample")
st.dataframe(metadata.head(200), use_container_width=True, hide_index=True)
