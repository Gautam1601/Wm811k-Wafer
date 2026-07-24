"""Explainability — permutation importance, SHAP, embeddings, Grad-CAM (if CNN ran)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_json_cached, load_npy_cached, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Explainability", page_icon="🔍", layout="wide")
run_id = render_sidebar()
st.title("🔍 Explainability")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
if reader.stage_status("W7_explainability") is None:
    st.warning("W7_explainability did not run for this run.")
    st.stop()

perm_path = reader.artifact("W7_explainability", "permutation_importance")
shap_path = reader.artifact("W7_explainability", "shap_values")
misclass_path = reader.artifact("W7_explainability", "misclassification_analysis")
proj_classical_path = reader.artifact("W7_explainability", "embedding_projection_classical")
proj_cnn_path = reader.artifact("W7_explainability", "embedding_projection_cnn")

tab_importance, tab_embeddings, tab_gradcam = st.tabs(["Feature Importance", "Embeddings", "Grad-CAM"])

with tab_importance:
    if perm_path and perm_path.exists():
        perm_df = load_parquet_cached(str(perm_path))
        st.subheader("Permutation importance (reference model)")
        st.bar_chart(perm_df.set_index("feature")["importance_mean"].head(25))
        st.dataframe(perm_df, use_container_width=True, hide_index=True)
    else:
        st.info("Permutation importance not available for this run.")

    if shap_path and shap_path.exists():
        st.success("SHAP values were computed for this run and are cached at `explainability/shap_values.npy`.")
    else:
        st.info(
            "SHAP values not available for this run — either `shap` isn't installed, "
            "or `explainability.shap.enabled` is false in config.yaml. Permutation "
            "importance above is unaffected either way."
        )

with tab_embeddings:
    st.subheader("2D projection of the classical feature space")
    if proj_classical_path and proj_classical_path.exists():
        proj_df = load_parquet_cached(str(proj_classical_path))
        st.scatter_chart(proj_df, x="dim1", y="dim2", color="failure_type")
    else:
        st.info("Classical embedding projection not available.")

    st.subheader("2D projection of the CNN's learned embeddings")
    if proj_cnn_path and proj_cnn_path.exists():
        proj_df = load_parquet_cached(str(proj_cnn_path))
        st.scatter_chart(proj_df, x="dim1", y="dim2", color="failure_type")
    else:
        st.info("CNN embedding projection not available — requires W6 (deep learning) to have completed.")

with tab_gradcam:
    heatmaps_path = reader.artifact("W7_explainability", "gradcam_heatmaps")
    meta_path = reader.artifact("W7_explainability", "gradcam_metadata")
    if heatmaps_path and heatmaps_path.exists():
        heatmaps = load_npy_cached(str(heatmaps_path))
        gc_meta = load_json_cached(str(meta_path))
        idx = st.slider("Example", 0, len(heatmaps) - 1, 0)
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(heatmaps[idx], cmap="jet")
        ax.set_title(f"true={gc_meta['true_labels'][idx]} | pred={gc_meta['predicted_labels'][idx]}")
        ax.set_xticks([]); ax.set_yticks([])
        st.pyplot(fig)
    else:
        st.info(
            "Grad-CAM heatmaps not available — this requires W6 (CNN training) to have "
            "completed. See the Deep Learning page for why W6 may have been skipped."
        )

st.markdown("---")
st.subheader("Misclassification analysis")
if misclass_path and misclass_path.exists():
    misclass = load_json_cached(str(misclass_path))
    c1, c2 = st.columns(2)
    c1.metric("Test examples", misclass["total_test_examples"])
    c2.metric("Error rate", f"{misclass['error_rate']*100:.2f}%")
    for pair in misclass["confused_pairs"][:10]:
        st.write(
            f"**{pair['true_label']} → {pair['predicted_label']}**: {pair['count']} cases "
            f"(example row_ids: {pair['example_row_ids']})"
        )
else:
    st.info("Misclassification analysis not available for this run.")
