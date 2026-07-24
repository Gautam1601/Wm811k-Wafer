"""Paper Figures — browse and download the publication-quality figures the `reports` stage produced.

This page only lists and displays files `src/reports/figure_export.py` already
wrote to `results/<run_id>/figures/` — it never calls matplotlib itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader
from components.sidebar import render_sidebar

st.set_page_config(page_title="Paper Figures", page_icon="📄", layout="wide")
run_id = render_sidebar()
st.title("📄 Paper Figures")
st.caption("Every figure below was pre-rendered by the `reports` pipeline stage at publication DPI/formats.")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
figure_artifacts = reader.artifacts_for_stage("reports")

if not figure_artifacts:
    st.warning("The `reports` stage hasn't run for this run yet.")
    st.stop()

png_artifacts = [a for a in figure_artifacts if a["name"].startswith("fig_")]

for artifact in png_artifacts:
    png_path = reader.run_dir / artifact["path"]
    # the manifest records the first written path (a dpi-tagged PNG); the
    # figures directory also holds .svg/.pdf siblings with the same stem
    stem = png_path.stem.rsplit("_", 1)[0] if png_path.stem.endswith("dpi") else png_path.stem
    figures_dir = png_path.parent

    st.subheader(artifact["description"] or artifact["name"])
    if png_path.exists():
        st.image(str(png_path), use_container_width=True)

    cols = st.columns(4)
    for i, ext in enumerate(["png", "svg", "pdf"]):
        candidates = sorted(figures_dir.glob(f"{stem}*.{ext}"))
        if candidates:
            with open(candidates[0], "rb") as fh:
                cols[i].download_button(
                    f"Download .{ext}", data=fh.read(), file_name=candidates[0].name,
                    mime=f"application/{ext}" if ext != "png" else "image/png",
                    key=f"{artifact['name']}_{ext}",
                )
    st.markdown("---")

csv_artifacts = [a for a in figure_artifacts if a["name"].startswith("table_")]
if csv_artifacts:
    st.subheader("Data tables (CSV)")
    for artifact in csv_artifacts:
        csv_path = reader.run_dir / artifact["path"]
        if csv_path.exists():
            with open(csv_path, "rb") as fh:
                st.download_button(f"Download {artifact['name']}.csv", data=fh.read(), file_name=csv_path.name, key=artifact["name"])
