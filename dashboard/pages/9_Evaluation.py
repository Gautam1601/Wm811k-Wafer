"""Evaluation — full per-model metrics: precision/recall/F1, ROC-AUC, confusion matrix, calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from components.data_loader import get_manifest_reader, load_json_cached
from components.sidebar import render_sidebar

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
run_id = render_sidebar()
st.title("📈 Evaluation")

if run_id is None:
    st.stop()

reader = get_manifest_reader(run_id)
reports_path = reader.artifact("W8_evaluation", "model_reports")

if reports_path is None:
    st.warning("W8_evaluation artifacts not available for this run.")
    st.stop()

model_reports = load_json_cached(str(reports_path))
model_name = st.selectbox("Model", sorted(model_reports.keys()))
report = model_reports[model_name]
metrics = report["metrics"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
c2.metric("Precision (macro)", f"{metrics['precision_macro']:.4f}")
c3.metric("Recall (macro)", f"{metrics['recall_macro']:.4f}")
c4.metric("F1 (macro)", f"{metrics['f1_macro']:.4f}")

if metrics.get("roc_auc_macro") is not None:
    st.metric("ROC-AUC (macro, one-vs-rest)", f"{metrics['roc_auc_macro']:.4f}")

st.subheader("Per-class metrics")
per_class_df = pd.DataFrame(metrics["per_class"]).T
st.dataframe(per_class_df.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}), use_container_width=True)

st.subheader("Confusion matrix")
cm = np.array(metrics["confusion_matrix"])
labels = metrics["confusion_matrix_labels"]
fig, ax = plt.subplots(figsize=(7, 6))
cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
fig.colorbar(im, ax=ax)
fig.tight_layout()
st.pyplot(fig)

if report.get("calibration"):
    st.subheader("Calibration")
    calibration = report["calibration"]
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    conf = calibration["bin_confidence"]
    acc = [a if a is not None else np.nan for a in calibration["bin_accuracy"]]
    ax2.plot([0, 1], [0, 1], "--", color="gray")
    ax2.plot(conf, acc, "o-")
    ax2.set_xlabel("Predicted confidence"); ax2.set_ylabel("Empirical accuracy")
    ax2.set_title(f"ECE = {calibration['expected_calibration_error']:.4f}")
    st.pyplot(fig2)

if report.get("benchmark"):
    st.subheader("Inference benchmark")
    st.json(report["benchmark"])
