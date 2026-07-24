"""Reports — publication-quality figure & table export.

Every figure here is a pure function of already-cached artifacts (W1-W8
outputs) — nothing in this module trains a model, extracts a feature, or
computes a metric that wasn't already computed upstream. This is also
exactly why the Streamlit dashboard's Paper Figures page can safely import
`export_all` directly: it only ever re-renders, never re-computes.

Every figure is saved at every configured DPI/format combination
(`reports.dpi` x `reports.formats` in config.yaml) so the same run
produces both quick-look PNGs for the dashboard and print-ready PDF/SVG
for a paper or slide deck.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.cache_io import load_json, load_npy_mmap, load_parquet, save_csv
from src.utils.config_loader import PlatformConfig
from src.utils.manifest import ManifestWriter

logger = logging.getLogger("reports")

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
    "text.color": "#222222", "xtick.color": "#333333", "ytick.color": "#333333",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
})

_PALETTE = ["#1f6feb", "#e8590c", "#2f9e44", "#e03131", "#7048e8", "#0c8599", "#f08c00", "#9c36b5", "#495057"]


def _save_figure(fig, out_dir: Path, name: str, dpi_list: list[int], formats: list[str]) -> list[Path]:
    paths = []
    for fmt in formats:
        for dpi in dpi_list:
            suffix = f"_{dpi}dpi" if fmt == "png" else ""  # vector formats don't need a dpi-tagged filename
            path = out_dir / f"{name}{suffix}.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            paths.append(path)
            if fmt != "png":
                break  # dpi is meaningless for vector formats — write it once
    return paths


def _fig_class_distribution(metadata: pd.DataFrame, out_dir: Path, dpi: list[int], fmts: list[str]) -> Path:
    counts = metadata["failure_type"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(counts.index, counts.values, color=_PALETTE[0])
    ax.set_title("Wafer Count by Failure Type")
    ax.set_ylabel("Wafer count")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "class_distribution", dpi, fmts)
    plt.close(fig)
    return paths[0]


def _fig_model_comparison(comparison: pd.DataFrame, out_dir: Path, dpi: list[int], fmts: list[str]) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(comparison))
    width = 0.25
    ax.bar(x - width, comparison["accuracy"], width, label="Accuracy", color=_PALETTE[0])
    ax.bar(x, comparison["f1_macro"], width, label="F1 (macro)", color=_PALETTE[1])
    ax.bar(x + width, comparison["roc_auc_macro"].fillna(0), width, label="ROC-AUC (macro)", color=_PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels(comparison["model"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "model_comparison", dpi, fmts)
    plt.close(fig)
    return paths[0]


def _fig_confusion_matrix(cm: list[list[int]], labels: list[str], model_name: str, out_dir: Path, dpi: list[int], fmts: list[str]) -> Path:
    cm_arr = np.array(cm)
    cm_norm = cm_arr / cm_arr.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Row-normalized fraction")
    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "confusion_matrix_best_model", dpi, fmts)
    plt.close(fig)
    return paths[0]


def _fig_feature_importance(perm_df: pd.DataFrame, out_dir: Path, dpi: list[int], fmts: list[str], top_n: int = 20) -> Path:
    top = perm_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=_PALETTE[3])
    ax.set_title(f"Top {top_n} Features by Permutation Importance")
    ax.set_xlabel("Mean accuracy drop")
    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "feature_importance", dpi, fmts)
    plt.close(fig)
    return paths[0]


def _fig_calibration(calibration: dict, model_name: str, out_dir: Path, dpi: list[int], fmts: list[str]) -> Path:
    fig, ax = plt.subplots(figsize=(6, 6))
    conf = calibration["bin_confidence"]
    acc = [a if a is not None else np.nan for a in calibration["bin_accuracy"]]
    ax.plot([0, 1], [0, 1], "--", color="#999999", label="Perfect calibration")
    ax.plot(conf, acc, "o-", color=_PALETTE[0], label=model_name)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"Calibration Curve — {model_name}\nECE = {calibration['expected_calibration_error']:.4f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "calibration_curve", dpi, fmts)
    plt.close(fig)
    return paths[0]


def _fig_wafer_gallery(canonical_maps: np.ndarray, metadata: pd.DataFrame, out_dir: Path, dpi: list[int], fmts: list[str]) -> Path:
    classes = [c for c in metadata["failure_type"].unique() if c != "unlabeled"]
    classes = sorted(classes)[:9]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    cmap = matplotlib.colors.ListedColormap(["#f5f5f5", "#a9d6a9", "#d64545"])
    for ax, cls in zip(axes.flat, classes):
        subset = metadata[metadata["failure_type"] == cls]
        if len(subset) == 0:
            ax.axis("off")
            continue
        cache_idx = int(subset.iloc[0]["cache_index"])
        ax.imshow(canonical_maps[cache_idx], cmap=cmap, vmin=0, vmax=2)
        ax.set_title(cls, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    fig.suptitle("Representative Wafer Maps by Failure Type", fontsize=13, fontweight="bold")
    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "wafer_gallery", dpi, fmts)
    plt.close(fig)
    return paths[0]


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "reports"
    manifest.start_stage(stage)
    try:
        out_dir = run_dir / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        dpi_list = config.get("reports.dpi", [150, 300])
        fmts = config.get("reports.formats", ["png", "svg", "pdf"])

        metadata_path = manifest.find_artifact("W1_ingestion", "metadata")
        canonical_path = manifest.find_artifact("W2_preprocessing", "canonical_maps")
        comparison_path = manifest.find_artifact("W8_evaluation", "model_comparison")
        reports_path = manifest.find_artifact("W8_evaluation", "model_reports")
        perm_path = manifest.find_artifact("W7_explainability", "permutation_importance")

        generated = []

        if metadata_path:
            metadata = load_parquet(metadata_path)
            p = _fig_class_distribution(metadata, out_dir, dpi_list, fmts)
            manifest.record(stage, "fig_class_distribution", p, "png", shape=None, description="Wafer count per failure type.")
            generated.append("class_distribution")

            if canonical_path:
                canonical_maps = load_npy_mmap(canonical_path)
                p = _fig_wafer_gallery(canonical_maps, metadata, out_dir, dpi_list, fmts)
                manifest.record(stage, "fig_wafer_gallery", p, "png", shape=None, description="One representative wafer map per failure class.")
                generated.append("wafer_gallery")

        if comparison_path:
            comparison = load_parquet(comparison_path)
            p = _fig_model_comparison(comparison, out_dir, dpi_list, fmts)
            manifest.record(stage, "fig_model_comparison", p, "png", shape=None, description="Accuracy / F1 / ROC-AUC across every model in the zoo.")
            generated.append("model_comparison")
            csv_path = save_csv(comparison, out_dir / "model_comparison.csv")
            manifest.record(stage, "table_model_comparison", csv_path, "csv", shape=list(comparison.shape), description="Model comparison table as CSV.")

            if reports_path:
                model_reports = load_json(reports_path)
                best_model = comparison.iloc[0]["model"]
                best_report = model_reports[best_model]
                p = _fig_confusion_matrix(
                    best_report["metrics"]["confusion_matrix"],
                    best_report["metrics"]["confusion_matrix_labels"],
                    best_model, out_dir, dpi_list, fmts,
                )
                manifest.record(stage, "fig_confusion_matrix", p, "png", shape=None, description=f"Confusion matrix for best model ({best_model}).")
                generated.append("confusion_matrix")

                if best_report.get("calibration"):
                    p = _fig_calibration(best_report["calibration"], best_model, out_dir, dpi_list, fmts)
                    manifest.record(stage, "fig_calibration", p, "png", shape=None, description=f"Reliability diagram for best model ({best_model}).")
                    generated.append("calibration_curve")

        if perm_path:
            perm_df = load_parquet(perm_path)
            p = _fig_feature_importance(perm_df, out_dir, dpi_list, fmts)
            manifest.record(stage, "fig_feature_importance", p, "png", shape=None, description="Top-20 permutation feature importances.")
            generated.append("feature_importance")

        logger.info("Figure export complete: %s", generated)
        manifest.complete_stage(stage)
        return {"figures_generated": generated}

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise
