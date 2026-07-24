"""Model Comparison — classical models and CNN side by side."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Model Comparison", page_icon="⚖️", layout="wide")
run_id = render_sidebar()
st.title("⚖️ Model Comparison")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
comparison_path = reader.artifact("W8_evaluation", "model_comparison")

if comparison_path is None:
    st.warning("W8_evaluation artifacts not available for this run.")
    st.stop()

comparison = load_parquet_cached(str(comparison_path))
best = comparison.iloc[0]

st.success(f"**Best model: {best['model']}** — accuracy {best['accuracy']:.4f}, F1 (macro) {best['f1_macro']:.4f}")

st.dataframe(
    comparison.style.format({
        "accuracy": "{:.4f}", "precision_macro": "{:.4f}", "recall_macro": "{:.4f}",
        "f1_macro": "{:.4f}", "roc_auc_macro": "{:.4f}", "mean_inference_ms": "{:.3f}",
        "model_size_bytes": "{:,.0f}",
    }, na_rep="—"),
    use_container_width=True, hide_index=True,
)

st.subheader("Accuracy vs. F1 (macro)")
st.bar_chart(comparison.set_index("model")[["accuracy", "f1_macro"]])

st.subheader("Inference speed vs. model size")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**Mean inference time (ms)**")
    st.bar_chart(comparison.set_index("model")["mean_inference_ms"].dropna())
with col2:
    st.markdown("**Model size (bytes)**")
    st.bar_chart(comparison.set_index("model")["model_size_bytes"].dropna())

st.caption(
    "Accuracy/F1 alone rarely picks a production model — a slightly less accurate model "
    "that is 10x faster or 100x smaller may be the right deployment choice depending on "
    "where in the SMT line this classifier runs."
)
