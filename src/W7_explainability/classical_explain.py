"""Explainability for classical (W5) models.

Three complementary views, all computed against one designated "reference"
classical model (the best test-accuracy model from W5's summary, typically
random_forest) so the dashboard's Explainability page tells one coherent
story rather than juggling per-model explanations:

  * Permutation importance — model-agnostic; how much test accuracy drops
    when each feature is independently shuffled. Robust but computationally
    heavier and blind to feature interactions.
  * SHAP values — optional (gracefully skipped if `shap` isn't installed,
    same pattern as the reference RUL-Platform's Boruta/UMAP handling);
    captures per-prediction, signed, interaction-aware attributions that
    permutation importance cannot.
  * Misclassification analysis — which class pairs the model confuses most,
    with example row_ids so the dashboard can render the actual wafer maps
    a process engineer would want to inspect first.

Both permutation importance and SHAP are bounded in cost regardless of
dataset size — see the `max_samples` / `n_jobs` parameters below. An
earlier version of this module called `permutation_importance(...,
n_jobs=-1)` against the *entire* test set with no size cap: `n_jobs=-1`
forks one worker process per CPU core, and each fork gets its own full
copy of the reference model. Against an unbounded-depth `random_forest`
(the default in `config.yaml` before this fix) at real WM811K scale, that
multiplied an already-large forest by the core count and reliably OOM'd —
this is what the "Killed" crash right after W6 in earlier runs was.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance

logger = logging.getLogger("W7_explainability.classical")

try:
    import shap as shap_lib
    logging.getLogger("shap").setLevel(logging.WARNING)
    SHAP_AVAILABLE = True
except Exception:  # noqa: BLE001
    SHAP_AVAILABLE = False

_TREE_MODEL_TYPES = (RandomForestClassifier, HistGradientBoostingClassifier)


def _subsample(X: np.ndarray, y: np.ndarray, max_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if max_samples is None or len(y) <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=max_samples, replace=False)
    return X[idx], y[idx]


def compute_permutation_importance(
    model, X_test, y_test, feature_names, n_repeats: int, seed: int,
    n_jobs: int = 1, max_samples: int | None = 3000,
) -> pd.DataFrame:
    """Permutation importance, bounded so it can't OOM regardless of model size or dataset scale.

    `n_jobs` is capped at a small fixed value (default 4) rather than -1 (all cores) —
    each worker holds its own copy of `model` for the duration of the call, so
    `n_jobs=-1` against a large unbounded random forest multiplies memory use by
    core count. `max_samples` bounds the evaluation set itself: permutation
    importance's cost is O(n_repeats x n_features x n_samples) forward passes,
    and a few thousand test examples give a stable importance ranking without
    needing the full test set.
    """
    n_jobs = max(1, min(n_jobs, os.cpu_count() or 1))
    X_eval, y_eval = _subsample(np.asarray(X_test), np.asarray(y_test), max_samples, seed)
    if len(y_eval) < len(y_test):
        logger.info("Permutation importance: subsampled test set %d -> %d examples (n_jobs=%d)", len(y_test), len(y_eval), n_jobs)

    result = permutation_importance(model, X_eval, y_eval, n_repeats=n_repeats, random_state=seed, n_jobs=n_jobs)
    df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return df


def compute_shap_values(model, X_background, X_explain, feature_names, max_background: int, max_explain: int):
    """Return a (n_explain, n_features, n_classes)-ish SHAP value array, or None if unavailable.

    Uses `TreeExplainer` for tree-ensemble reference models (random_forest,
    gradient_boosting) — it computes exact SHAP values in polynomial time by
    walking the trees directly, rather than the model-agnostic but much more
    expensive `KernelExplainer`, which repeatedly *calls* the model itself
    (an unbounded-depth forest under `KernelExplainer` is a slow, memory-heavy
    combination). Falls back to `KernelExplainer` for non-tree models
    (logistic regression, the calibrated SVM), with an explicit `nsamples`
    cap rather than `"auto"`, which can request very large sample counts in
    high-dimensional feature spaces.
    """
    if not SHAP_AVAILABLE:
        logger.warning("shap not installed — skipping SHAP explanations (permutation importance still computed).")
        return None
    try:
        bg = X_background[:max_background]
        ex = X_explain[:max_explain]

        if isinstance(model, _TREE_MODEL_TYPES):
            logger.info("Using TreeExplainer for %s (exact, no repeated model calls)", type(model).__name__)
            explainer = shap_lib.TreeExplainer(model)
            shap_values = explainer.shap_values(ex)
        else:
            logger.info("Using KernelExplainer for %s (model-agnostic, bounded nsamples)", type(model).__name__)
            predict_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
            explainer = shap_lib.KernelExplainer(predict_fn, bg)
            n_features = ex.shape[1]
            nsamples = min(500, 2 * n_features + 100)  # explicit cap instead of "auto", which can be very large in high-dim spaces
            shap_values = explainer.shap_values(ex, nsamples=nsamples)
        return shap_values
    except Exception as exc:  # noqa: BLE001
        logger.warning("SHAP computation failed (%s) — continuing without it.", exc)
        return None


def misclassification_analysis(predictions_df: pd.DataFrame, max_examples_per_pair: int) -> dict:
    wrong = predictions_df[predictions_df["true_label"] != predictions_df["predicted_label"]]
    pair_counts = (
        wrong.groupby(["true_label", "predicted_label"]).size().reset_index(name="count").sort_values("count", ascending=False)
    )
    pairs = []
    for _, row in pair_counts.iterrows():
        examples = wrong[
            (wrong["true_label"] == row["true_label"]) & (wrong["predicted_label"] == row["predicted_label"])
        ]["row_id"].head(max_examples_per_pair).tolist()
        pairs.append({
            "true_label": row["true_label"], "predicted_label": row["predicted_label"],
            "count": int(row["count"]), "example_row_ids": [int(r) for r in examples],
        })
    return {
        "total_test_examples": int(len(predictions_df)),
        "total_misclassified": int(len(wrong)),
        "error_rate": float(len(wrong) / len(predictions_df)) if len(predictions_df) else 0.0,
        "confused_pairs": pairs,
    }
