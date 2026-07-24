"""Preprocessing Inspector — before/after canonicalization and denoising, per wafer."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import (
    get_manifest_reader, get_ragged_reader, load_npy_mmap_cached, load_parquet_cached, read_raw_wafer,
)
from components.sidebar import render_sidebar

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.W2_preprocessing.tensor_encode import encode_tensor  # noqa: E402

st.set_page_config(page_title="Preprocessing", page_icon="🧼", layout="wide")
run_id = render_sidebar()
st.title("🧼 Preprocessing Inspector")
st.caption("W2: speckle denoising -> nearest-neighbor canonicalization -> 3-channel tensor encoding")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
metadata_path = reader.artifact("W1_ingestion", "metadata")
raw_maps_path = reader.artifact("W1_ingestion", "wafer_maps")
canonical_path = reader.artifact("W2_preprocessing", "canonical_maps")

if not all([metadata_path, raw_maps_path, canonical_path]):
    st.warning("W1/W2 artifacts not available for this run.")
    st.stop()

metadata = load_parquet_cached(str(metadata_path))
# both reads below are O(1) memory regardless of dataset size — a memmap and a
# single-wafer random-access reader, never a full-dataset load (see README §Memory)
canonical_maps = load_npy_mmap_cached(str(canonical_path))
ragged_reader = get_ragged_reader(str(raw_maps_path))

row_id = st.selectbox("Wafer row_id", metadata["row_id"].tolist())
row = metadata[metadata["row_id"] == row_id].iloc[0]
idx = int(row["cache_index"])

c1, c2, c3 = st.columns(3)
c1.metric("Original size", f"{row['height']} x {row['width']}")
c2.metric("Failure type", row["failure_type"])
c3.metric("Failed die pixels", int(row["failed_die_pixels"]))

raw_wafer = read_raw_wafer(ragged_reader, row["raw_byte_offset"], row["height"], row["width"])
canonical_wafer = np.array(canonical_maps[idx])

pixel_encoding = reader.config_snapshot().get("dataset", {}).get("pixel_encoding", {"outside": 0, "normal_die": 1, "failed_die": 2})
tensor = encode_tensor(canonical_wafer, pixel_encoding)  # encoded on the fly, just for this one selected wafer

cmap = matplotlib.colors.ListedColormap(["#f5f5f5", "#a9d6a9", "#d64545"])

fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
axes[0].imshow(raw_wafer, cmap=cmap, vmin=0, vmax=2)
axes[0].set_title(f"Raw ({row['height']}x{row['width']})")
axes[1].imshow(canonical_wafer, cmap=cmap, vmin=0, vmax=2)
axes[1].set_title(f"Canonical ({canonical_wafer.shape[0]}x{canonical_wafer.shape[1]})")
axes[2].imshow(tensor[0], cmap="Greens")
axes[2].set_title("Channel: normal die")
axes[3].imshow(tensor[1], cmap="Reds")
axes[3].set_title("Channel: defect")
axes[4].imshow(tensor[2], cmap="Greys")
axes[4].set_title("Channel: footprint")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
st.pyplot(fig)

st.info(
    "Canonicalization uses nearest-neighbor resizing to preserve the categorical "
    "{outside, normal, defect} pixel encoding — no interpolation blending is applied. "
    "Denoising removes isolated 1-2 pixel components before resizing. The tensor "
    "channels shown above are encoded on the fly for this one wafer only — they are "
    "never precomputed for the whole dataset (see README §Memory & Performance)."
)
