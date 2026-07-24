"""W5 — Classical machine learning model zoo.

Trains several classical baselines on W4's selected feature matrix and
caches every trained model plus its predictions. Comparing multiple
approaches (rather than committing to one classifier) is the point: a
linear model (logistic regression) establishes whether the feature space
is close to linearly separable at all; random forest and gradient
boosting are strong non-linear tabular baselines; the one-vs-one SVM
mirrors the approach used in the WM811K literature this project's feature
set draws from, for a direct sanity-check comparison point.

Full evaluation (ROC, calibration, per-class metrics, confusion matrices)
happens in W8 — this stage's own metrics are a quick sanity signal only,
recorded in `training_summary.json`.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsOneClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from src.utils.cache_io import load_parquet, save_joblib, save_json, save_parquet
from src.utils.config_loader import PlatformConfig
from src.utils.manifest import ManifestWriter

logger = logging.getLogger("W5_classical_ml")


def _build_model(name: str, cfg: dict, seed: int):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=seed)
    if name == "random_forest":
        rf_cfg = cfg.get("random_forest", {})
        return RandomForestClassifier(
            n_estimators=rf_cfg.get("n_estimators", 300),
            max_depth=rf_cfg.get("max_depth"),
            random_state=seed,
            n_jobs=-1,
        )
    if name == "gradient_boosting":
        gb_cfg = cfg.get("gradient_boosting", {})
        return HistGradientBoostingClassifier(
            max_iter=gb_cfg.get("max_iter", 200),
            learning_rate=gb_cfg.get("learning_rate", 0.1),
            random_state=seed,
        )
    if name == "svm_ovo":
        svm_cfg = cfg.get("svm_ovo", {})
        base = LinearSVC(C=svm_cfg.get("C", 1.0), random_state=seed, max_iter=5000, dual="auto")
        # LinearSVC has no predict_proba; calibrate so W7/W8 can still use probability-based
        # explainability and calibration analysis uniformly across every model in the zoo.
        return OneVsOneClassifier(CalibratedClassifierCV(base, cv=3))
    raise ValueError(f"Unknown classical model: {name}")


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "W5_classical_ml"
    manifest.start_stage(stage)
    try:
        selected_path = manifest.find_artifact("W4_feature_selection", "selected_features")
        metadata_path = manifest.find_artifact("W1_ingestion", "metadata")
        if selected_path is None or metadata_path is None:
            raise RuntimeError("W4_feature_selection / W1_ingestion artifacts not found — run earlier stages first.")

        selected = load_parquet(selected_path)
        metadata = load_parquet(metadata_path)[["row_id", "failure_type", "is_labeled"]]
        merged = selected.merge(metadata, on="row_id", how="left")
        labeled = merged[merged["is_labeled"]].reset_index(drop=True)

        feature_cols = [c for c in selected.columns if c != "row_id"]
        X = np.nan_to_num(labeled[feature_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_raw = labeled["failure_type"].to_numpy()
        row_ids = labeled["row_id"].to_numpy()

        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw)

        seed = int(config.get("project.random_seed", 42))
        test_size = float(config.get("classical_models.test_size", 0.2))
        class_counts = pd.Series(y).value_counts()
        min_class_count = int(class_counts.min())
        if config.get("classical_models.stratify", True) and min_class_count >= 2:
            stratify = y
        else:
            stratify = None
            if config.get("classical_models.stratify", True) and min_class_count < 2:
                logger.warning(
                    "Falling back to a non-stratified split: class '%s' has only %d example(s), "
                    "too few for stratified splitting. This is common for rare WM811K classes "
                    "like 'Near-full' — consider collecting more examples of it before drawing "
                    "conclusions about that class's metrics.",
                    label_encoder.classes_[class_counts.idxmin()], min_class_count,
                )

        X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
            X, y, row_ids, test_size=test_size, random_state=seed, stratify=stratify,
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        cache_dir = run_dir / "classical_ml"
        model_names = config.get("classical_models.models", ["logistic_regression", "random_forest"])
        model_cfg = config.data["classical_models"]

        summary = {"models": {}, "classes": label_encoder.classes_.tolist(), "n_train": len(y_train), "n_test": len(y_test)}
        all_predictions = []

        for name in model_names:
            logger.info("Training %s ...", name)
            try:
                model = _build_model(name, model_cfg, seed)

                t0 = time.perf_counter()
                model.fit(X_train_scaled, y_train)
                fit_time = time.perf_counter() - t0
            except ValueError as exc:
                # Rare classes (e.g. WM811K's 'Near-full', which can have very few
                # examples) can break internal cross-validation folds used by some
                # estimators (e.g. CalibratedClassifierCV inside the SVM). Skip this
                # one model rather than aborting the whole run — the rest of the zoo
                # is unaffected.
                logger.warning("Skipping %s: failed to fit (%s). Likely a rare-class / too-few-examples issue.", name, exc)
                summary["models"][name] = {"error": str(exc)}
                continue

            t0 = time.perf_counter()
            train_pred = model.predict(X_train_scaled)
            test_pred = model.predict(X_test_scaled)
            predict_time = time.perf_counter() - t0

            train_acc = float(np.mean(train_pred == y_train))
            test_acc = float(np.mean(test_pred == y_test))

            if hasattr(model, "predict_proba"):
                test_proba_raw = model.predict_proba(X_test_scaled)
                # model.classes_ may be a strict subset of label_encoder.classes_ if a
                # rare class (e.g. a singleton 'Near-full') landed entirely in the test
                # split and was never seen during training — pad missing columns with 0
                # rather than assuming every class the encoder knows about was trained on.
                model_classes = list(model.classes_)
                test_proba = np.zeros((test_proba_raw.shape[0], len(label_encoder.classes_)), dtype=np.float64)
                for local_idx, cls_idx in enumerate(model_classes):
                    test_proba[:, cls_idx] = test_proba_raw[:, local_idx]
            else:
                test_proba = None

            model_path = save_joblib(
                {"model": model, "scaler": scaler, "label_encoder": label_encoder, "feature_cols": feature_cols},
                cache_dir / "models" / f"{name}.joblib",
            )
            manifest.record(stage, f"model_{name}", model_path, "joblib",
                             shape=None, description=f"Trained {name} pipeline (model + scaler + label encoder).")

            summary["models"][name] = {
                "train_accuracy": train_acc, "test_accuracy": test_acc,
                "fit_time_seconds": fit_time, "predict_time_seconds": predict_time,
            }
            logger.info("%s: train_acc=%.4f test_acc=%.4f fit=%.2fs", name, train_acc, test_acc, fit_time)

            for idx, row_id in enumerate(ids_test):
                rec = {
                    "row_id": int(row_id), "model": name,
                    "true_label": label_encoder.classes_[y_test[idx]],
                    "predicted_label": label_encoder.classes_[test_pred[idx]],
                }
                if test_proba is not None:
                    for c_idx, c_name in enumerate(label_encoder.classes_):
                        rec[f"proba_{c_name}"] = float(test_proba[idx, c_idx])
                all_predictions.append(rec)

        predictions_df = pd.DataFrame(all_predictions)
        predictions_path = save_parquet(predictions_df, cache_dir / "test_predictions.parquet")
        summary_path = save_json(summary, cache_dir / "training_summary.json")
        split_path = save_json(
            {"train_row_ids": ids_train.tolist(), "test_row_ids": ids_test.tolist()},
            cache_dir / "train_test_split.json",
        )

        manifest.record(stage, "test_predictions", predictions_path, "parquet",
                         shape=list(predictions_df.shape),
                         description="Per-model predictions + class probabilities on the held-out test split.")
        manifest.record(stage, "training_summary", summary_path, "json", shape=None,
                         description="Quick train/test accuracy + timing per model (full metrics in W8).")
        manifest.record(stage, "train_test_split", split_path, "json", shape=None,
                         description="row_id lists for the train/test split, reused by W6/W7/W8 for consistency.")

        logger.info("Classical ML training complete for %d models", len(model_names))
        manifest.complete_stage(stage)
        return {"summary": summary}

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise
