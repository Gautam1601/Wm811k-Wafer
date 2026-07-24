"""Classical Model Zoo — W5 training summary across every classical baseline."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_json_cached, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Classical Models", page_icon="🌲", layout="wide")
run_id = render_sidebar()
st.title("🌲 Classical Machine Learning Model Zoo")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
summary_path = reader.artifact("W5_classical_ml", "training_summary")
predictions_path = reader.artifact("W5_classical_ml", "test_predictions")

if summary_path is None:
    st.warning("W5_classical_ml artifacts not available for this run.")
    st.stop()

summary = load_json_cached(str(summary_path))

st.caption(f"Trained on {summary['n_train']} wafers, evaluated on {summary['n_test']} held-out wafers.")

rows = [
    {"model": name, **metrics} for name, metrics in summary["models"].items()
]
summary_df = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False)
st.dataframe(
    summary_df.style.format({
        "train_accuracy": "{:.4f}", "test_accuracy": "{:.4f}",
        "fit_time_seconds": "{:.3f}", "predict_time_seconds": "{:.4f}",
    }),
    use_container_width=True, hide_index=True,
)

st.bar_chart(summary_df.set_index("model")[["train_accuracy", "test_accuracy"]])

st.markdown("---")
st.subheader("Per-model test predictions")
if predictions_path and predictions_path.exists():
    predictions = load_parquet_cached(str(predictions_path))
    model_choice = st.selectbox("Model", sorted(predictions["model"].unique()))
    st.dataframe(predictions[predictions["model"] == model_choice].head(200), use_container_width=True, hide_index=True)
