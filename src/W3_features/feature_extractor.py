"""W3 — Feature engineering.

Aggregates every enabled feature family (toggled in
`config/feature_sets.yaml`) into a single per-wafer feature vector.
Reads only W2's cached `canonical_maps.npy` — never the raw PKL, never
the raw variable-dimension wafer maps.

Adding a new feature family: write `src/W3_features/my_family.py` with a
`my_family_features(wafer_map, ...) -> np.ndarray` function and a matching
list of feature names, add a call for it below, and add its toggle to
`feature_sets.yaml → groups`. Nothing else in the pipeline needs to change
— W4 feature selection, W5/W6 models, and the dashboard's Feature
Engineering page all consume the resulting matrix generically by column
name.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import kurtosis, skew

from src.utils.cache_io import load_npy_mmap, load_parquet, save_json, save_parquet
from src.utils.config_loader import PlatformConfig
from src.utils.logging_utils import current_rss_mb
from src.utils.manifest import ManifestWriter

from . import (
    cluster_features as cluster_mod,
    connected_components as cc_mod,
    distance_transform as dist_mod,
    edge_stats as edge_mod,
    fourier_descriptors as fourier_mod,
    hu_moments as hu_mod,
    radial as radial_mod,
    shape_descriptors as shape_mod,
    spatial_density as spatial_mod,
    symmetry as symmetry_mod,
    texture_glcm as glcm_mod,
)
from .geometry import center_and_radius, radial_distance_grid

logger = logging.getLogger("W3_features")

_FAILURE_DIST_NAMES = [
    "failure_defect_ratio", "failure_row_std", "failure_col_std",
    "failure_row_col_ratio", "failure_radial_skew", "failure_radial_kurtosis",
]


def _failure_distribution_features(wafer_map: np.ndarray, defect_value: int, outside_value: int) -> np.ndarray:
    dm = wafer_map == defect_value
    fp = wafer_map != outside_value
    total_defects = int(dm.sum())
    footprint_pixels = int(fp.sum())
    defect_ratio = total_defects / footprint_pixels if footprint_pixels > 0 else 0.0

    if total_defects < 2:
        return np.array([defect_ratio, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    ys, xs = np.nonzero(dm)
    row_std, col_std = float(ys.std()), float(xs.std())
    row_col_ratio = row_std / (col_std + 1e-6)

    cy, cx, _ = center_and_radius(wafer_map, outside_value)
    dist = radial_distance_grid(wafer_map.shape, cy, cx)[dm]
    radial_skew = float(skew(dist)) if len(dist) > 2 else 0.0
    radial_kurt = float(kurtosis(dist)) if len(dist) > 2 else 0.0

    return np.array([defect_ratio, row_std, col_std, row_col_ratio, radial_skew, radial_kurt], dtype=np.float64)


def build_feature_plan(config: PlatformConfig) -> list[tuple[str, callable, callable | list[str]]]:
    """Return [(group_name, feature_fn, names_or_names_fn), ...] for every enabled group."""
    feat_cfg = config.data["features"]
    plan: list[tuple[str, callable, callable | list[str]]] = []

    if config.feature_group_enabled("spatial_density"):
        plan.append(("spatial_density", lambda wm, dv, ov: spatial_mod.region_density_features(wm, dv), spatial_mod.FEATURE_NAMES))

    if config.feature_group_enabled("radial_profile"):
        n_rings = feat_cfg["radial"]["n_rings"]
        plan.append((
            "radial_profile",
            lambda wm, dv, ov: radial_mod.radial_profile_features(wm, n_rings, ov, dv),
            radial_mod.radial_profile_feature_names(n_rings),
        ))

    if config.feature_group_enabled("shape_descriptors"):
        plan.append(("shape_descriptors", lambda wm, dv, ov: shape_mod.shape_descriptor_features(wm, dv, ov), shape_mod.FEATURE_NAMES))

    if config.feature_group_enabled("hu_moments"):
        plan.append(("hu_moments", lambda wm, dv, ov: hu_mod.hu_moment_features(wm, dv), hu_mod.FEATURE_NAMES))

    if config.feature_group_enabled("connected_components"):
        plan.append(("connected_components", lambda wm, dv, ov: cc_mod.connected_component_features(wm, dv), cc_mod.FEATURE_NAMES))

    if config.feature_group_enabled("texture_glcm"):
        glcm_cfg = feat_cfg["glcm"]
        names = glcm_mod.glcm_feature_names(glcm_cfg["distances"], glcm_cfg["angles_deg"])
        plan.append((
            "texture_glcm",
            lambda wm, dv, ov: glcm_mod.glcm_features(wm, glcm_cfg["distances"], glcm_cfg["angles_deg"], glcm_cfg["levels"]),
            names,
        ))

    if config.feature_group_enabled("distance_transform"):
        plan.append(("distance_transform", lambda wm, dv, ov: dist_mod.distance_transform_features(wm, dv, ov), dist_mod.FEATURE_NAMES))

    if config.feature_group_enabled("symmetry"):
        plan.append(("symmetry", lambda wm, dv, ov: symmetry_mod.symmetry_features(wm, dv), symmetry_mod.FEATURE_NAMES))

    if config.feature_group_enabled("fourier_descriptors"):
        n_coef = feat_cfg["fourier_descriptors"]["n_coefficients"]
        plan.append((
            "fourier_descriptors",
            lambda wm, dv, ov: fourier_mod.fourier_descriptor_features(wm, n_coef, dv),
            fourier_mod.fourier_descriptor_feature_names(n_coef),
        ))

    if config.feature_group_enabled("cluster_analysis"):
        cluster_cfg = feat_cfg["cluster_analysis"]
        plan.append((
            "cluster_analysis",
            lambda wm, dv, ov: cluster_mod.cluster_features(wm, dv, cluster_cfg["eps"], cluster_cfg["min_samples"]),
            cluster_mod.FEATURE_NAMES,
        ))

    if config.feature_group_enabled("edge_statistics"):
        band_frac = feat_cfg["edge_band_fraction"]
        plan.append((
            "edge_statistics",
            lambda wm, dv, ov: edge_mod.edge_statistics_features(wm, band_frac, dv, ov),
            edge_mod.FEATURE_NAMES,
        ))

    if config.feature_group_enabled("failure_distribution"):
        plan.append(("failure_distribution", _failure_distribution_features, _FAILURE_DIST_NAMES))

    return plan


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "W3_features"
    manifest.start_stage(stage)
    try:
        canonical_path = manifest.find_artifact("W2_preprocessing", "canonical_maps")
        metadata_path = manifest.find_artifact("W1_ingestion", "metadata")
        if canonical_path is None or metadata_path is None:
            raise RuntimeError("W2_preprocessing / W1_ingestion artifacts not found — run earlier stages first.")

        canonical_maps = load_npy_mmap(canonical_path)  # memory-mapped: only the row actually sliced is paged in
        metadata = load_parquet(metadata_path)
        logger.info("Extracting features for %d wafers (peak RSS before: %.0f MB)", canonical_maps.shape[0], current_rss_mb())

        pixel_encoding = config.require("dataset.pixel_encoding")
        defect_value = pixel_encoding["failed_die"]
        outside_value = pixel_encoding["outside"]

        plan = build_feature_plan(config)
        group_names = [g for g, _, _ in plan]
        all_feature_names: list[str] = []
        for _, _, names in plan:
            all_feature_names.extend(names)

        logger.info("Enabled feature groups: %s (%d total features)", group_names, len(all_feature_names))

        n = canonical_maps.shape[0]
        feature_matrix = np.zeros((n, len(all_feature_names)), dtype=np.float64)

        for i in range(n):
            wafer_map = np.array(canonical_maps[i])  # materialize just this one row out of the memmap
            col = 0
            for _, fn, names in plan:
                width = len(names)
                feature_matrix[i, col:col + width] = fn(wafer_map, defect_value, outside_value)
                col += width
            if (i + 1) % 50_000 == 0 or (i + 1) == n:
                logger.info("  ...%d/%d wafers processed (peak RSS: %.0f MB)", i + 1, n, current_rss_mb())

        features_df = pd.DataFrame(feature_matrix, columns=all_feature_names)
        features_df.insert(0, "row_id", metadata["row_id"].values)

        cache_dir = run_dir / "features"
        features_path = save_parquet(features_df, cache_dir / "features.parquet")
        names_path = save_json(
            {"groups": group_names, "feature_names": all_feature_names},
            cache_dir / "feature_names.json",
        )

        manifest.record(stage, "features", features_path, "parquet",
                         shape=list(features_df.shape),
                         description=f"Hand-engineered feature matrix, {len(all_feature_names)} columns across {len(group_names)} feature groups.")
        manifest.record(stage, "feature_names", names_path, "json", shape=None,
                         description="Feature group -> column name mapping used to build the matrix.")

        logger.info("Feature extraction complete: %s", features_df.shape)
        manifest.complete_stage(stage)
        return {"features_path": features_path, "n_features": len(all_feature_names), "groups": group_names}

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise
