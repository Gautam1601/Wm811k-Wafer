"""W6 — Deep learning.

Trains `WaferCNNSmall` directly on W2's `canonical_maps.npy`, reusing the
exact train/test row-id split W5 produced (see `train_test_split.json`)
so that classical and deep models are compared on identical held-out data
in W8 — not an artifact of two different random splits.

`canonical_maps` is opened via `mmap_mode='r'` and the 3-channel tensor
encoding happens on the fly per-sample inside `WaferTensorDataset`
(`src/W6_deep_learning/dataset.py`) rather than being precomputed for the
whole dataset — see that module's docstring for why (an earlier version
of this pipeline precomputed it and used ~9.3GB of RAM at real WM811K
scale for something a DataLoader can produce per-batch for free).

Gracefully skipped (not failed) if PyTorch isn't installed or
`deep_learning.enabled: false` in config — matching the optional-dependency
pattern used for `boruta`/`shap`/`umap-learn` elsewhere in this project.
See README §7 (Known gaps) for how to enable this stage.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.utils.cache_io import load_json, load_npy_mmap, load_parquet, save_json, save_npy, save_parquet
from src.utils.config_loader import PlatformConfig
from src.utils.logging_utils import current_rss_mb
from src.utils.manifest import ManifestWriter

from .architectures import TORCH_AVAILABLE, build_architecture

logger = logging.getLogger("W6_deep_learning")


def _resolve_device(requested: str):
    import torch
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "W6_deep_learning"
    manifest.start_stage(stage)

    if not config.get("deep_learning.enabled", True):
        manifest.skip_stage(stage, "deep_learning.enabled is false in config.yaml")
        logger.warning("W6 skipped: disabled in config")
        return {"skipped": True, "reason": "disabled_in_config"}

    if not TORCH_AVAILABLE:
        manifest.skip_stage(stage, "PyTorch is not installed")
        logger.warning("W6 skipped: PyTorch not installed. `pip install torch` to enable CNN training.")
        return {"skipped": True, "reason": "torch_not_installed"}

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from .dataset import WaferTensorDataset

    try:
        canonical_path = manifest.find_artifact("W2_preprocessing", "canonical_maps")
        metadata_path = manifest.find_artifact("W1_ingestion", "metadata")
        split_path = manifest.find_artifact("W5_classical_ml", "train_test_split")
        if canonical_path is None or metadata_path is None:
            raise RuntimeError("W2_preprocessing / W1_ingestion artifacts not found — run earlier stages first.")
        if split_path is None:
            raise RuntimeError("W5_classical_ml train/test split not found — run W5 before W6 (CNN reuses its split).")

        canonical_maps = load_npy_mmap(canonical_path)  # memmapped — never fully resident in RAM
        metadata = load_parquet(metadata_path)
        split = load_json(split_path)
        pixel_encoding = config.require("dataset.pixel_encoding")
        logger.info("CNN data source: canonical_maps shape=%s (mmap, peak RSS: %.0f MB)", canonical_maps.shape, current_rss_mb())

        labeled_meta = metadata[metadata["is_labeled"]].reset_index(drop=True)
        label_encoder = LabelEncoder()
        labeled_meta["_label_id"] = label_encoder.fit_transform(labeled_meta["failure_type"])
        row_id_to_cache_idx = dict(zip(metadata["row_id"], metadata["cache_index"]))
        row_id_to_label = dict(zip(labeled_meta["row_id"], labeled_meta["_label_id"]))

        test_ids = set(split["test_row_ids"])
        train_val_ids = [r for r in split["train_row_ids"] if r in row_id_to_label]
        test_ids = [r for r in test_ids if r in row_id_to_label]

        seed = int(config.get("project.random_seed", 42))
        rng = np.random.default_rng(seed)
        train_val_ids = np.array(train_val_ids)
        rng.shuffle(train_val_ids)
        n_val = max(1, int(0.15 * len(train_val_ids)))
        val_ids = train_val_ids[:n_val]
        train_ids = train_val_ids[n_val:]

        def build_index_label(ids):
            idxs = np.array([row_id_to_cache_idx[i] for i in ids], dtype=np.int64)
            labels = np.array([row_id_to_label[i] for i in ids], dtype=np.int64)
            return idxs, labels

        train_idxs, y_train = build_index_label(train_ids)
        val_idxs, y_val = build_index_label(val_ids)
        test_idxs, y_test = build_index_label(test_ids)
        logger.info("CNN data: train=%d val=%d test=%d", len(y_train), len(y_val), len(y_test))

        batch_size = int(config.get("deep_learning.batch_size", 64))
        train_loader = DataLoader(WaferTensorDataset(canonical_maps, train_idxs, y_train, pixel_encoding), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(WaferTensorDataset(canonical_maps, val_idxs, y_val, pixel_encoding), batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(WaferTensorDataset(canonical_maps, test_idxs, y_test, pixel_encoding), batch_size=batch_size, shuffle=False)

        device = _resolve_device(config.get("deep_learning.device", "auto"))
        n_classes = len(label_encoder.classes_)
        model = build_architecture(config.get("deep_learning.architecture", "wafer_cnn_small"), n_classes).to(device)

        lr = float(config.get("deep_learning.learning_rate", 0.001))
        weight_decay = float(config.get("deep_learning.weight_decay", 0.0001))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()

        epochs = int(config.get("deep_learning.epochs", 25))
        patience = int(config.get("deep_learning.early_stopping_patience", 5))

        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        best_val_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0
        t_start = time.perf_counter()

        for epoch in range(epochs):
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * xb.size(0)
                correct += (logits.argmax(1) == yb).sum().item()
                total += xb.size(0)
            train_loss, train_acc = running_loss / total, correct / total

            model.eval()
            val_running_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    val_running_loss += loss.item() * xb.size(0)
                    val_correct += (logits.argmax(1) == yb).sum().item()
                    val_total += xb.size(0)
            val_loss, val_acc = val_running_loss / val_total, val_correct / val_total

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            logger.info("Epoch %d/%d: train_loss=%.4f val_loss=%.4f train_acc=%.4f val_acc=%.4f (peak RSS: %.0f MB)",
                        epoch + 1, epochs, train_loss, val_loss, train_acc, val_acc, current_rss_mb())

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    logger.info("Early stopping at epoch %d (no val improvement for %d epochs)", epoch + 1, patience)
                    break

        train_time = time.perf_counter() - t_start
        if best_state is not None:
            model.load_state_dict(best_state)

        # -- test-set evaluation + embeddings ---------------------------------
        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                logits, _ = model(xb, return_embedding=True)
                all_logits.append(logits.cpu().numpy())
                all_labels.append(yb.numpy())
        test_logits = np.concatenate(all_logits)
        test_probs = torch.softmax(torch.from_numpy(test_logits), dim=1).numpy()
        test_preds = test_probs.argmax(axis=1)
        test_acc = float(np.mean(test_preds == y_test))
        logger.info("CNN test accuracy: %.4f", test_acc)

        # embeddings for ALL labeled wafers (train+val+test) — used by W7 embedding
        # visualization and the "learned_embeddings" feature group
        all_labeled_ids = np.concatenate([train_ids, val_ids, np.array(test_ids)])
        all_idxs, y_all = build_index_label(all_labeled_ids)
        all_loader = DataLoader(WaferTensorDataset(canonical_maps, all_idxs, y_all, pixel_encoding), batch_size=batch_size, shuffle=False)
        embed_chunks = []
        with torch.no_grad():
            for xb, _ in all_loader:
                _, emb = model(xb.to(device), return_embedding=True)
                embed_chunks.append(emb.cpu().numpy())
        all_embeddings = np.concatenate(embed_chunks)

        cache_dir = run_dir / "deep_learning"
        model_path = cache_dir / "wafer_cnn_small.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "n_classes": n_classes, "classes": label_encoder.classes_.tolist()}, model_path)

        history_path = save_json(history, cache_dir / "training_history.json")

        predictions_records = []
        for idx, row_id in enumerate(test_ids):
            rec = {"row_id": int(row_id), "model": "wafer_cnn_small",
                   "true_label": label_encoder.classes_[y_test[idx]],
                   "predicted_label": label_encoder.classes_[test_preds[idx]]}
            for c_idx, c_name in enumerate(label_encoder.classes_):
                rec[f"proba_{c_name}"] = float(test_probs[idx, c_idx])
            predictions_records.append(rec)
        predictions_df = pd.DataFrame(predictions_records)
        predictions_path = save_parquet(predictions_df, cache_dir / "test_predictions_cnn.parquet")

        embeddings_path = save_npy(all_embeddings, cache_dir / "embeddings.npy")
        embeddings_meta_path = save_json(
            {"row_ids": [int(r) for r in all_labeled_ids]}, cache_dir / "embeddings_row_ids.json",
        )

        summary = {
            "architecture": config.get("deep_learning.architecture", "wafer_cnn_small"),
            "device": str(device), "epochs_run": len(history["train_loss"]),
            "best_val_loss": best_val_loss, "test_accuracy": test_acc,
            "train_time_seconds": train_time, "n_params": sum(p.numel() for p in model.parameters()),
            "classes": label_encoder.classes_.tolist(),
        }
        summary_path = save_json(summary, cache_dir / "training_summary.json")

        manifest.record(stage, "model", model_path, "pt", shape=None, description="Trained WaferCNNSmall state_dict checkpoint.")
        manifest.record(stage, "training_history", history_path, "json", shape=None, description="Per-epoch train/val loss and accuracy.")
        manifest.record(stage, "test_predictions", predictions_path, "parquet",
                         shape=list(predictions_df.shape), description="CNN predictions + softmax probabilities on the shared test split.")
        manifest.record(stage, "embeddings", embeddings_path, "npy", shape=list(all_embeddings.shape),
                         description="128-d penultimate-layer CNN embeddings for all labeled wafers (learned_embeddings feature group).")
        manifest.record(stage, "embeddings_row_ids", embeddings_meta_path, "json", shape=None,
                         description="row_id order corresponding to embeddings.npy rows.")
        manifest.record(stage, "training_summary", summary_path, "json", shape=None, description="CNN architecture, timing, and test accuracy summary.")

        manifest.complete_stage(stage)
        return {"summary": summary}

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise
