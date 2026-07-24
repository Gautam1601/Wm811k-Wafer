"""W8 — Evaluation.

Publication-quality evaluation applied identically to every model in the
zoo — every classical model from W5, plus the CNN from W6 if it ran —
by combining their test-prediction caches (same schema, see
`W8_evaluation/metrics.py`) into one table before computing metrics. This
is what lets the dashboard's Model Comparison page show classical and
deep models side by side without special-casing either.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.cache_io import load_joblib, load_json, load_parquet, save_json
from src.utils.config_loader import PlatformConfig
from src.utils.manifest import ManifestWriter

from .metrics import calibration_curve_multiclass, classification_metrics

logger = logging.getLogger("W8_evaluation")


def _benchmark_classical_model(model_bundle_path: Path, X_sample: np.ndarray, n_warmup: int, n_timed_runs: int) -> dict:
    bundle = load_joblib(model_bundle_path)
    model, scaler = bundle["model"], bundle["scaler"]
    X_scaled = scaler.transform(X_sample)

    for _ in range(n_warmup):
        model.predict(X_scaled[:1])

    times = []
    for _ in range(n_timed_runs):
        t0 = time.perf_counter()
        model.predict(X_scaled[:1])
        times.append(time.perf_counter() - t0)

    return {
        "mean_inference_ms": float(np.mean(times) * 1000),
        "p95_inference_ms": float(np.percentile(times, 95) * 1000),
        "model_size_bytes": model_bundle_path.stat().st_size,
    }


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "W8_evaluation"
    manifest.start_stage(stage)
    try:
        classical_predictions_path = manifest.find_artifact("W5_classical_ml", "test_predictions")
        training_summary_path = manifest.find_artifact("W5_classical_ml", "training_summary")
        if classical_predictions_path is None or training_summary_path is None:
            raise RuntimeError("W5_classical_ml artifacts not found — run W5 before W8.")

        classical_predictions = load_parquet(classical_predictions_path)
        training_summary = load_json(training_summary_path)
        classes = training_summary["classes"]
        failed_models = {n for n, m in training_summary["models"].items() if "error" in m}
        if failed_models:
            logger.warning("Excluding failed-to-train models from evaluation: %s", failed_models)

        all_predictions = [classical_predictions]

        cnn_predictions_path = manifest.find_artifact("W6_deep_learning", "test_predictions")
        w6_status = manifest.stages.get("W6_deep_learning")
        cnn_ran = w6_status is not None and w6_status.status == "complete" and cnn_predictions_path is not None
        if cnn_ran:
            cnn_predictions = load_parquet(cnn_predictions_path)
            all_predictions.append(cnn_predictions)
            logger.info("Including CNN (wafer_cnn_small) in evaluation alongside %d classical models", len(training_summary["models"]))
        else:
            logger.info("W6 did not produce predictions — evaluating classical models only")

        combined = pd.concat(all_predictions, ignore_index=True, sort=False)
        model_names = combined["model"].unique().tolist()

        cache_dir = run_dir / "evaluation"
        n_bins = int(config.get("evaluation.calibration_bins", 10))
        n_warmup = int(config.get("evaluation.inference_benchmark.n_warmup", 5))
        n_timed_runs = int(config.get("evaluation.inference_benchmark.n_timed_runs", 50))

        # a small feature sample for classical-model inference benchmarking
        selected_path = manifest.find_artifact("W4_feature_selection", "selected_features")
        selected = load_parquet(selected_path) if selected_path else None

        model_reports = {}
        for name in model_names:
            df = combined[combined["model"] == name]
            metrics = classification_metrics(df, classes)
            calibration = calibration_curve_multiclass(df, classes, n_bins)

            benchmark = None
            if name in training_summary["models"]:  # classical model — benchmark it
                model_bundle_path = manifest.find_artifact("W5_classical_ml", f"model_{name}")
                if model_bundle_path is not None and selected is not None:
                    feature_cols = [c for c in selected.columns if c != "row_id"]
                    X_sample = np.nan_to_num(selected[feature_cols].to_numpy(dtype=np.float64)[:1], nan=0.0)
                    benchmark = _benchmark_classical_model(model_bundle_path, X_sample, n_warmup, n_timed_runs)
                    benchmark["fit_time_seconds"] = training_summary["models"][name]["fit_time_seconds"]
            elif cnn_ran:
                cnn_summary_path = manifest.find_artifact("W6_deep_learning", "training_summary")
                cnn_summary = load_json(cnn_summary_path)
                model_ckpt_path = manifest.find_artifact("W6_deep_learning", "model")
                benchmark = {
                    "model_size_bytes": model_ckpt_path.stat().st_size if model_ckpt_path else None,
                    "n_params": cnn_summary.get("n_params"),
                    "fit_time_seconds": cnn_summary.get("train_time_seconds"),
                    "device": cnn_summary.get("device"),
                }

            model_reports[name] = {"metrics": metrics, "calibration": calibration, "benchmark": benchmark}
            logger.info("%s: accuracy=%.4f f1_macro=%.4f roc_auc_macro=%s",
                        name, metrics["accuracy"], metrics["f1_macro"], metrics["roc_auc_macro"])

        best_model = max(model_reports, key=lambda m: model_reports[m]["metrics"]["accuracy"])
        comparison_rows = [
            {
                "model": name,
                "accuracy": r["metrics"]["accuracy"],
                "precision_macro": r["metrics"]["precision_macro"],
                "recall_macro": r["metrics"]["recall_macro"],
                "f1_macro": r["metrics"]["f1_macro"],
                "roc_auc_macro": r["metrics"]["roc_auc_macro"],
                "mean_inference_ms": (r["benchmark"] or {}).get("mean_inference_ms"),
                "model_size_bytes": (r["benchmark"] or {}).get("model_size_bytes"),
            }
            for name, r in model_reports.items()
        ]
        comparison_df = pd.DataFrame(comparison_rows).sort_values("accuracy", ascending=False).reset_index(drop=True)

        report_path = save_json(model_reports, cache_dir / "model_reports.json")
        comparison_path = cache_dir / "model_comparison.parquet"
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        comparison_df.to_parquet(comparison_path, index=False)

        manifest.record(stage, "model_reports", report_path, "json", shape=None,
                         description="Full per-model metrics, calibration, and benchmark data for every model in the zoo.")
        manifest.record(stage, "model_comparison", comparison_path, "parquet", shape=list(comparison_df.shape),
                         description="Flat model x metric comparison table, sorted by accuracy, for the dashboard's comparison page.")

        logger.info("Evaluation complete. Best model: %s (accuracy=%.4f)", best_model, model_reports[best_model]["metrics"]["accuracy"])
        manifest.complete_stage(stage)
        return {"best_model": best_model, "n_models_evaluated": len(model_names)}

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise
