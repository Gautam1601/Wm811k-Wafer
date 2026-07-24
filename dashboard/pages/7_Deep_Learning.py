"""Deep Learning — W6 CNN training curves, architecture, and test performance."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_json_cached, load_parquet_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Deep Learning", page_icon="🧠", layout="wide")
run_id = render_sidebar()
st.title("🧠 Deep Learning — CNN")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
status = reader.stage_status("W6_deep_learning")

if status is None:
    st.warning("W6_deep_learning did not run as part of this pipeline run.")
    st.stop()

if status["status"] == "skipped":
    st.info(
        f"**W6 was skipped for this run:** {status.get('skip_reason', 'no reason recorded')}.\n\n"
        "Install PyTorch (`pip install torch`) and re-run `python main.py` to enable CNN training. "
        "The rest of the platform (classical ML zoo, features, evaluation) is unaffected — "
        "the CNN is one additional model in the zoo, not a dependency of anything else."
    )
    st.stop()

if status["status"] == "failed":
    st.error(f"W6 failed on this run: {status.get('error', 'no error recorded')}")
    st.stop()

summary_path = reader.artifact("W6_deep_learning", "training_summary")
history_path = reader.artifact("W6_deep_learning", "training_history")
predictions_path = reader.artifact("W6_deep_learning", "test_predictions")

summary = load_json_cached(str(summary_path))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Architecture", summary["architecture"])
c2.metric("Test accuracy", f"{summary['test_accuracy']:.4f}")
c3.metric("Parameters", f"{summary['n_params']:,}")
c4.metric("Device", summary["device"])

st.subheader("Training curves")
history = load_json_cached(str(history_path))
history_df = pd.DataFrame(history)
history_df.index.name = "epoch"
loss_col, acc_col = st.columns(2)
with loss_col:
    st.markdown("**Loss**")
    st.line_chart(history_df[["train_loss", "val_loss"]])
with acc_col:
    st.markdown("**Accuracy**")
    st.line_chart(history_df[["train_acc", "val_acc"]])

st.caption(f"Trained for {summary['epochs_run']} epochs in {summary['train_time_seconds']:.1f}s (best val loss = {summary['best_val_loss']:.4f})")

st.markdown("---")
st.subheader("Test predictions")
if predictions_path and predictions_path.exists():
    predictions = load_parquet_cached(str(predictions_path))
    st.dataframe(predictions.head(200), use_container_width=True, hide_index=True)
