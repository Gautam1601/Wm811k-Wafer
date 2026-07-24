"""Misclassification Analysis — inspect actual wafer maps for the most-confused class pairs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_json_cached, load_npy_mmap_cached, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Misclassification Analysis", page_icon="🧭", layout="wide")
run_id = render_sidebar()
st.title("🧭 Misclassification Analysis")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
misclass_path = reader.artifact("W7_explainability", "misclassification_analysis")
metadata_path = reader.artifact("W1_ingestion", "metadata")
canonical_path = reader.artifact("W2_preprocessing", "canonical_maps")

if not all([misclass_path, metadata_path, canonical_path]):
    st.warning("Required artifacts not available for this run.")
    st.stop()

misclass = load_json_cached(str(misclass_path))
metadata = load_parquet_cached(str(metadata_path))
canonical_maps = load_npy_mmap_cached(str(canonical_path))

c1, c2 = st.columns(2)
c1.metric("Total test examples", misclass["total_test_examples"])
c2.metric("Error rate", f"{misclass['error_rate']*100:.2f}%")

if not misclass["confused_pairs"]:
    st.success("No misclassifications recorded on the test set for the reference model.")
    st.stop()

pair_labels = [f"{p['true_label']} → {p['predicted_label']} ({p['count']})" for p in misclass["confused_pairs"]]
choice = st.selectbox("Confused class pair", pair_labels)
pair = misclass["confused_pairs"][pair_labels.index(choice)]

st.subheader(f"True: {pair['true_label']} | Predicted: {pair['predicted_label']}")

row_id_to_idx = dict(zip(metadata["row_id"], metadata["cache_index"]))
example_ids = pair["example_row_ids"]

if example_ids:
    cmap = matplotlib.colors.ListedColormap(["#f5f5f5", "#a9d6a9", "#d64545"])
    n_cols = min(4, len(example_ids))
    n_rows = int(np.ceil(len(example_ids) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = np.array(axes).reshape(-1)
    for ax, row_id in zip(axes, example_ids):
        idx = row_id_to_idx[row_id]
        ax.imshow(np.array(canonical_maps[idx]), cmap=cmap, vmin=0, vmax=2)
        ax.set_title(f"row_id={row_id}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(example_ids):]:
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig)
else:
    st.info("No example row_ids recorded for this pair.")

st.markdown("---")
st.subheader("All confused pairs")
import pandas as pd
pairs_df = pd.DataFrame(misclass["confused_pairs"])[["true_label", "predicted_label", "count"]]
st.dataframe(pairs_df, use_container_width=True, hide_index=True)
