"""W4 — Feature selection.

Three-stage filter pipeline applied to W3's feature matrix, restricted to
labeled wafers (feature selection against an unlabeled majority class
would just measure "how different is 'unlabeled' from everything else",
which is not a meaningful signal):

  1. Variance threshold — drop near-constant columns (uninformative for
     any model, and several GLCM/Fourier columns are legitimately zero
     for classes with no defect pixels).
  2. Correlation pruning — for any pair of columns correlated above
     `correlation_prune_threshold`, drop the one with lower mutual
     information against the label (computed once, after variance
     filtering, so pruning decisions use the same ranking that selects
     the final top-k).
  3. Mutual information top-k — rank surviving columns by MI against
     `failure_type` and keep the top `mutual_info_top_k`.

A separate PCA projection (unrelated to the top-k selection above) is
always cached for the dashboard's embedding visualization page.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.preprocessing import StandardScaler

from src.utils.cache_io import load_parquet, save_json, save_parquet
from src.utils.config_loader import PlatformConfig
from src.utils.manifest import ManifestWriter

logger = logging.getLogger("W4_feature_selection")


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "W4_feature_selection"
    manifest.start_stage(stage)
    try:
        features_path = manifest.find_artifact("W3_features", "features")
        metadata_path = manifest.find_artifact("W1_ingestion", "metadata")
        if features_path is None or metadata_path is None:
            raise RuntimeError("W3_features / W1_ingestion artifacts not found — run earlier stages first.")

        features_df = load_parquet(features_path)
        metadata = load_parquet(metadata_path)[["row_id", "failure_type", "is_labeled"]]
        merged = features_df.merge(metadata, on="row_id", how="left")

        labeled = merged[merged["is_labeled"]].reset_index(drop=True)
        feature_cols = [c for c in features_df.columns if c != "row_id"]
        X = labeled[feature_cols].to_numpy(dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = labeled["failure_type"].to_numpy()

        logger.info("Feature selection over %d labeled wafers, %d candidate features", X.shape[0], X.shape[1])

        # 1. Variance threshold
        var_threshold = float(config.get("feature_selection.variance_threshold", 0.0005))
        vt = VarianceThreshold(threshold=var_threshold)
        vt.fit(X)
        kept_after_variance = [c for c, keep in zip(feature_cols, vt.get_support()) if keep]
        dropped_variance = sorted(set(feature_cols) - set(kept_after_variance))
        X_var = labeled[kept_after_variance].to_numpy(dtype=np.float64)
        X_var = np.nan_to_num(X_var, nan=0.0, posinf=0.0, neginf=0.0)
        logger.info("Variance filter: kept %d / dropped %d", len(kept_after_variance), len(dropped_variance))

        # Mutual information (computed once, reused for both correlation-tiebreaking and final ranking)
        seed = int(config.get("project.random_seed", 42))
        mi_scores = mutual_info_classif(X_var, y, discrete_features=False, random_state=seed)
        mi_lookup = dict(zip(kept_after_variance, mi_scores))

        # 2. Correlation pruning
        corr_threshold = float(config.get("feature_selection.correlation_prune_threshold", 0.97))
        corr_df = pd.DataFrame(X_var, columns=kept_after_variance)
        corr_matrix = corr_df.corr().abs()
        to_drop: set[str] = set()
        cols = list(kept_after_variance)
        for i in range(len(cols)):
            if cols[i] in to_drop:
                continue
            for j in range(i + 1, len(cols)):
                if cols[j] in to_drop:
                    continue
                if corr_matrix.iloc[i, j] > corr_threshold:
                    # drop whichever of the pair has lower MI against the label
                    loser = cols[i] if mi_lookup[cols[i]] < mi_lookup[cols[j]] else cols[j]
                    to_drop.add(loser)
        kept_after_corr = [c for c in kept_after_variance if c not in to_drop]
        logger.info("Correlation pruning (>%.2f): dropped %d redundant features", corr_threshold, len(to_drop))

        # 3. Mutual information top-k
        top_k = int(config.get("feature_selection.mutual_info_top_k", 60))
        ranked = sorted(kept_after_corr, key=lambda c: mi_lookup[c], reverse=True)
        selected_features = ranked[:top_k]
        mi_ranking_table = [{"feature": c, "mutual_info": float(mi_lookup[c])} for c in ranked]

        # Build the final selected-feature matrix over ALL wafers (labeled + unlabeled),
        # so W5/W6 downstream can still score/predict on unlabeled wafers if desired.
        selected_df = features_df[["row_id"] + selected_features].copy()

        # PCA projection (separate from top-k selection; always computed over all labeled wafers for visualization)
        pca_n = int(config.get("feature_selection.pca.n_components", 20))
        pca_n = min(pca_n, X_var.shape[1], X_var.shape[0])
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_var)
        pca = PCA(n_components=pca_n, random_state=seed)
        pcs = pca.fit_transform(X_scaled)
        pca_df = pd.DataFrame(pcs, columns=[f"PC{i + 1}" for i in range(pca_n)])
        pca_df.insert(0, "row_id", labeled["row_id"].values)
        pca_df["failure_type"] = labeled["failure_type"].values

        cache_dir = run_dir / "feature_selection"
        selected_path = save_parquet(selected_df, cache_dir / "selected_features.parquet")
        pca_path = save_parquet(pca_df, cache_dir / "pca_projection.parquet")
        report = {
            "n_candidate_features": len(feature_cols),
            "n_after_variance_filter": len(kept_after_variance),
            "n_after_correlation_prune": len(kept_after_corr),
            "n_selected": len(selected_features),
            "dropped_by_variance": dropped_variance,
            "dropped_by_correlation": sorted(to_drop),
            "selected_features": selected_features,
            "mutual_info_ranking": mi_ranking_table,
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        }
        report_path = save_json(report, cache_dir / "selection_report.json")

        manifest.record(stage, "selected_features", selected_path, "parquet",
                         shape=list(selected_df.shape),
                         description=f"Top-{top_k} MI-ranked features after variance + correlation filtering, all wafers.")
        manifest.record(stage, "pca_projection", pca_path, "parquet",
                         shape=list(pca_df.shape),
                         description=f"{pca_n}-component PCA projection of variance-filtered features, labeled wafers only, for embedding visualization.")
        manifest.record(stage, "selection_report", report_path, "json", shape=None,
                         description="Variance/correlation/MI selection audit trail and PCA explained variance.")

        logger.info("Feature selection complete: %d -> %d features", len(feature_cols), len(selected_features))
        manifest.complete_stage(stage)
        return {"selected_path": selected_path, "n_selected": len(selected_features)}

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise
