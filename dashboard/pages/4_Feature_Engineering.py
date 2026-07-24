"""Feature Engineering — inspect the W3 feature matrix by group."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_json_cached, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Feature Engineering", page_icon="🧮", layout="wide")
run_id = render_sidebar()
st.title("🧮 Feature Engineering")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
features_path = reader.artifact("W3_features", "features")
names_path = reader.artifact("W3_features", "feature_names")
metadata_path = reader.artifact("W1_ingestion", "metadata")

if not all([features_path, names_path, metadata_path]):
    st.warning("W3_features artifacts not available for this run.")
    st.stop()

features = load_parquet_cached(str(features_path))
names_meta = load_json_cached(str(names_path))
metadata = load_parquet_cached(str(metadata_path))[["row_id", "failure_type"]]
merged = features.merge(metadata, on="row_id", how="left")

c1, c2 = st.columns(2)
c1.metric("Total features", len(names_meta["feature_names"]))
c2.metric("Feature groups", len(names_meta["groups"]))

st.subheader("Feature groups computed")
st.write(", ".join(f"`{g}`" for g in names_meta["groups"]))

st.markdown("---")
st.subheader("Explore a feature by class")
feature_col = st.selectbox("Feature", [c for c in features.columns if c != "row_id"])

chart_data = merged[["failure_type", feature_col]].groupby("failure_type")[feature_col].mean().sort_values(ascending=False)
st.bar_chart(chart_data)
st.caption(f"Mean `{feature_col}` per failure type — a large spread across classes indicates strong discriminative power.")

with st.expander("Feature value distribution (all wafers)"):
    st.dataframe(merged[feature_col].describe().to_frame().T, use_container_width=True)

st.markdown("---")
st.subheader("Full feature matrix (sample)")
st.dataframe(merged.head(200), use_container_width=True, hide_index=True)
