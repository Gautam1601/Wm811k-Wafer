"""W7 — Explainability.

Orchestrates every explainability view for the dashboard's Explainability
page: permutation importance + SHAP + misclassification analysis for the
best classical model (always available), plus Grad-CAM examples + a
learned-embedding projection for the CNN (only if W6 actually ran).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.cache_io import load_joblib, load_json, load_npy, load_npy_mmap, load_parquet, save_json, save_npy
from src.utils.config_loader import PlatformConfig
from src.utils.manifest import ManifestWriter
from src.W2_preprocessing.tensor_encode import encode_tensor

from .classical_explain import (
    compute_permutation_importance,
    compute_shap_values,
    misclassification_analysis,
)
from .embeddings import project_2d

logger = logging.getLogger("W7_explainability")


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "W7_explainability"
    manifest.start_stage(stage)
    try:
        cache_dir = run_dir / "explainability"
        result = {}

        # -- pick the reference classical model: best test accuracy from W5 -----
        summary_path = manifest.find_artifact("W5_classical_ml", "training_summary")
        selected_path = manifest.find_artifact("W4_feature_selection", "selected_features")
        metadata_path = manifest.find_artifact("W1_ingestion", "metadata")
        split_path = manifest.find_artifact("W5_classical_ml", "train_test_split")
        predictions_path = manifest.find_artifact("W5_classical_ml", "test_predictions")

        if None in (summary_path, selected_path, metadata_path, split_path, predictions_path):
            raise RuntimeError("W5_classical_ml artifacts not found — run W5 before W7.")

        training_summary = load_json(summary_path)
        best_model_name = max(training_summary["models"], key=lambda m: training_summary["models"][m]["test_accuracy"])
        logger.info("Reference model for explainability: %s", best_model_name)

        model_path = manifest.find_artifact("W5_classical_ml", f"model_{best_model_name}")
        bundle = load_joblib(model_path)
        model, scaler, feature_cols = bundle["model"], bundle["scaler"], bundle["feature_cols"]

        selected = load_parquet(selected_path)
        metadata = load_parquet(metadata_path)[["row_id", "failure_type", "is_labeled"]]
        merged = selected.merge(metadata, on="row_id", how="left")
        labeled = merged[merged["is_labeled"]].reset_index(drop=True)

        split = load_json(split_path)
        test_mask = labeled["row_id"].isin(split["test_row_ids"])
        train_mask = labeled["row_id"].isin(split["train_row_ids"])

        X_test_raw = np.nan_to_num(labeled.loc[test_mask, feature_cols].to_numpy(dtype=np.float64), nan=0.0)
        X_train_raw = np.nan_to_num(labeled.loc[train_mask, feature_cols].to_numpy(dtype=np.float64), nan=0.0)
        y_test = labeled.loc[test_mask, "failure_type"].to_numpy()

        X_test_scaled = scaler.transform(X_test_raw)
        X_train_scaled = scaler.transform(X_train_raw)

        # need numeric labels for permutation_importance's default scorer
        classes = training_summary["classes"]
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_test_idx = np.array([class_to_idx[c] for c in y_test])

        # 1. Permutation importance
        n_repeats = int(config.get("explainability.permutation_importance.n_repeats", 10))
        perm_n_jobs = int(config.get("explainability.permutation_importance.n_jobs", 1))
        perm_max_samples = config.get("explainability.permutation_importance.max_samples", 3000)
        seed = int(config.get("project.random_seed", 42))
        perm_df = compute_permutation_importance(
            model, X_test_scaled, y_test_idx, feature_cols, n_repeats, seed,
            n_jobs=perm_n_jobs, max_samples=perm_max_samples,
        )
        perm_path = cache_dir / "permutation_importance.parquet"
        perm_path.parent.mkdir(parents=True, exist_ok=True)
        perm_df.to_parquet(perm_path, index=False)
        manifest.record(stage, "permutation_importance", perm_path, "parquet", shape=list(perm_df.shape),
                         description=f"Permutation feature importance for reference model '{best_model_name}'.")

        # 2. SHAP (optional)
        if config.get("explainability.shap.enabled", True):
            max_bg = int(config.get("explainability.shap.max_background_samples", 100))
            max_ex = int(config.get("explainability.shap.max_explain_samples", 200))
            shap_values = compute_shap_values(model, X_train_scaled, X_test_scaled, feature_cols, max_bg, max_ex)
            if shap_values is not None:
                shap_arr = np.array(shap_values)
                shap_path = save_npy(shap_arr, cache_dir / "shap_values.npy")
                manifest.record(stage, "shap_values", shap_path, "npy", shape=list(shap_arr.shape),
                                 description=f"SHAP values for reference model '{best_model_name}' on up to {max_ex} test examples.")
                result["shap_computed"] = True
            else:
                result["shap_computed"] = False
        else:
            result["shap_computed"] = False

        # 3. Misclassification analysis (reference model's own test predictions)
        predictions_df = load_parquet(predictions_path)
        ref_predictions = predictions_df[predictions_df["model"] == best_model_name]
        misclass = misclassification_analysis(ref_predictions, int(config.get("explainability.misclassification.max_examples_per_pair", 8)))
        misclass_path = save_json(misclass, cache_dir / "misclassification_analysis.json")
        manifest.record(stage, "misclassification_analysis", misclass_path, "json", shape=None,
                         description=f"Confused class pairs + example row_ids for reference model '{best_model_name}'.")

        # 4. Embedding projection of the classical feature space (always available)
        method = config.get("explainability.embedding_projection.method", "pca")
        proj_classical = project_2d(np.nan_to_num(labeled[feature_cols].to_numpy(dtype=np.float64), nan=0.0), method, seed)
        proj_df = pd.DataFrame(proj_classical, columns=["dim1", "dim2"])
        proj_df.insert(0, "row_id", labeled["row_id"].values)
        proj_df["failure_type"] = labeled["failure_type"].values
        proj_df["source"] = "classical_features"
        proj_path = cache_dir / "embedding_projection_classical.parquet"
        proj_df.to_parquet(proj_path, index=False)
        manifest.record(stage, "embedding_projection_classical", proj_path, "parquet", shape=list(proj_df.shape),
                         description=f"{method.upper()} 2D projection of the W4 selected classical feature space.")

        # 5. CNN-specific explainability (Grad-CAM examples + learned embedding projection) — only if W6 ran
        w6_status = manifest.stages.get("W6_deep_learning")
        if w6_status is not None and w6_status.status == "complete":
            _run_cnn_explainability(config, run_dir, manifest, cache_dir, method, seed)
            result["cnn_explainability"] = True
        else:
            logger.info("W6 did not complete — skipping Grad-CAM and learned-embedding projection.")
            result["cnn_explainability"] = False

        result["reference_model"] = best_model_name
        manifest.complete_stage(stage)
        return result

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise


def _run_cnn_explainability(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter, cache_dir: Path, method: str, seed: int) -> None:
    from .gradcam import compute_gradcam
    import torch

    from src.W6_deep_learning.architectures import build_architecture

    embeddings_path = manifest.find_artifact("W6_deep_learning", "embeddings")
    embeddings_row_ids_path = manifest.find_artifact("W6_deep_learning", "embeddings_row_ids")
    model_ckpt_path = manifest.find_artifact("W6_deep_learning", "model")
    canonical_path = manifest.find_artifact("W2_preprocessing", "canonical_maps")
    metadata_path = manifest.find_artifact("W1_ingestion", "metadata")
    predictions_path = manifest.find_artifact("W6_deep_learning", "test_predictions")

    embeddings = load_npy(embeddings_path)
    embeddings_row_ids = load_json(embeddings_row_ids_path)["row_ids"]
    metadata = load_parquet(metadata_path)

    proj = project_2d(embeddings, method, seed)
    proj_df = pd.DataFrame(proj, columns=["dim1", "dim2"])
    proj_df.insert(0, "row_id", embeddings_row_ids)
    proj_df = proj_df.merge(metadata[["row_id", "failure_type"]], on="row_id", how="left")
    proj_df["source"] = "cnn_learned_embeddings"
    proj_path = cache_dir / "embedding_projection_cnn.parquet"
    proj_df.to_parquet(proj_path, index=False)
    manifest.record("W7_explainability", "embedding_projection_cnn", proj_path, "parquet", shape=list(proj_df.shape),
                     description=f"{method.upper()} 2D projection of W6's learned CNN embeddings.")

    # Grad-CAM for a handful of misclassified + correctly classified test examples
    ckpt = torch.load(model_ckpt_path, map_location="cpu", weights_only=False)
    model = build_architecture(config.get("deep_learning.architecture", "wafer_cnn_small"), ckpt["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    canonical_maps = load_npy_mmap(canonical_path)  # memmapped — only the ~12 sampled rows below get materialized
    row_id_to_cache_idx = dict(zip(metadata["row_id"], metadata["cache_index"]))
    classes = ckpt["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    pixel_encoding = config.require("dataset.pixel_encoding")

    predictions_df = load_parquet(predictions_path)
    n_examples = min(12, len(predictions_df))
    sample = predictions_df.sample(n=n_examples, random_state=seed) if len(predictions_df) > n_examples else predictions_df

    heatmaps, sample_row_ids, true_labels, pred_labels = [], [], [], []
    for _, row in sample.iterrows():
        cache_idx = row_id_to_cache_idx[row["row_id"]]
        wafer_map = np.array(canonical_maps[cache_idx])
        tensor = encode_tensor(wafer_map, pixel_encoding)
        input_tensor = torch.from_numpy(tensor).unsqueeze(0).float()
        target_idx = class_to_idx[row["predicted_label"]]
        heatmap = compute_gradcam(model, input_tensor, target_idx)
        heatmaps.append(heatmap)
        sample_row_ids.append(int(row["row_id"]))
        true_labels.append(row["true_label"])
        pred_labels.append(row["predicted_label"])

    heatmaps_arr = np.stack(heatmaps)
    heatmaps_path = save_npy(heatmaps_arr, cache_dir / "gradcam_heatmaps.npy")
    gradcam_meta_path = save_json(
        {"row_ids": sample_row_ids, "true_labels": true_labels, "predicted_labels": pred_labels},
        cache_dir / "gradcam_metadata.json",
    )
    manifest.record("W7_explainability", "gradcam_heatmaps", heatmaps_path, "npy", shape=list(heatmaps_arr.shape),
                     description="Grad-CAM localization heatmaps for a sample of CNN test predictions.")
    manifest.record("W7_explainability", "gradcam_metadata", gradcam_meta_path, "json", shape=None,
                     description="row_id / true_label / predicted_label alignment for gradcam_heatmaps.npy.")
