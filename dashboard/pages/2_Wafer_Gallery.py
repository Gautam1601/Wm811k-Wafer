"""Wafer Gallery — browse canonicalized wafer maps by failure type."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_npy_mmap_cached, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Wafer Gallery", page_icon="🖼️", layout="wide")
run_id = render_sidebar()
st.title("🖼️ Wafer Map Gallery")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
metadata_path = reader.artifact("W1_ingestion", "metadata")
canonical_path = reader.artifact("W2_preprocessing", "canonical_maps")

if metadata_path is None or canonical_path is None:
    st.warning("W1_ingestion / W2_preprocessing artifacts not available for this run.")
    st.stop()

metadata = load_parquet_cached(str(metadata_path))
canonical_maps = load_npy_mmap_cached(str(canonical_path))

classes = sorted(metadata["failure_type"].unique())
selected_class = st.selectbox("Failure type", classes)
subset = metadata[metadata["failure_type"] == selected_class]
st.caption(f"{len(subset)} wafers with this label in the current run")

n_show = st.slider("Number of examples to show", 4, 36, 12, step=4)
sample = subset.sample(n=min(n_show, len(subset)), random_state=42)

cmap = matplotlib.colors.ListedColormap(["#f5f5f5", "#a9d6a9", "#d64545"])
n_cols = 6
n_rows = int(np.ceil(len(sample) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.6, n_rows * 1.6))
axes = np.array(axes).reshape(-1)

for ax, (_, row) in zip(axes, sample.iterrows()):
    idx = int(row["cache_index"])
    ax.imshow(canonical_maps[idx], cmap=cmap, vmin=0, vmax=2)
    ax.set_title(f"id={row['row_id']}", fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])

for ax in axes[len(sample):]:
    ax.axis("off")

fig.tight_layout()
st.pyplot(fig)

st.markdown(
    "🟩 normal die &nbsp;&nbsp; 🟥 failed die &nbsp;&nbsp; ⬜ outside wafer footprint",
    unsafe_allow_html=True,
)
