"""W1 — Dataset ingestion.

Single responsibility: turn the raw `LSWMD.pkl` into validated, optimized
cached artifacts that every later stage reads instead of the PKL:

  * `metadata.parquet`   — one row per wafer: identifiers, dimensions,
                            label, train/test split, validity flags, and
                            a `raw_byte_offset` pointing into...
  * `wafer_maps.bin`      — every valid wafer's raw pixel bytes,
                            concatenated back-to-back via
                            `src/utils/ragged_array.py::RaggedArrayWriter`.

`wafer_maps.bin` is written **one wafer at a time** rather than building a
Python list of ~800K numpy arrays and pickling it in one shot — the
original implementation of this stage did exactly that, and at real
WM811K scale (~811K wafers) it meant holding the entire dataset in RAM
twice (once in the source DataFrame, once in the list) simultaneously
with W2's canonicalized/tensor-encoded copies. That is what caused
memory-constrained machines to OOM. See README §Memory & Performance for
the full explanation and the peak-RAM numbers before/after this fix.

No stage after this one ever calls `pd.read_pickle` on the raw file.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.cache_io import save_json, save_parquet
from src.utils.config_loader import PlatformConfig
from src.utils.logging_utils import current_rss_mb
from src.utils.manifest import ManifestWriter
from src.utils.ragged_array import RaggedArrayWriter

from .schema import decode_nested_label, resolve_columns, wafer_map_dims
from .validators import ValidationReport, validate_label, validate_wafer_map

logger = logging.getLogger("W1_ingestion")


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "W1_ingestion"
    manifest.start_stage(stage)
    try:
        raw_path = Path(config.require("dataset.raw_pkl_path"))
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Raw dataset not found at {raw_path}. Download WM811K/LSWMD.pkl "
                f"and place it there, or generate a synthetic stand-in via "
                f"`python scripts/generate_synthetic_wm811k.py --out {raw_path}` "
                f"for a smoke test."
            )

        logger.info("Loading raw pickle from %s (peak RSS before load: %.0f MB)", raw_path, current_rss_mb())
        raw_df = pd.read_pickle(raw_path)
        logger.info("Loaded %d raw rows, columns=%s (peak RSS after load: %.0f MB)",
                    len(raw_df), list(raw_df.columns), current_rss_mb())

        max_wafers = config.get("dataset.max_wafers")
        if max_wafers is not None and max_wafers < len(raw_df):
            logger.info("dataset.max_wafers=%d set — sampling a subset for this run", max_wafers)
            seed = int(config.get("project.random_seed", 42))
            raw_df = raw_df.sample(n=int(max_wafers), random_state=seed).reset_index(drop=True)

        aliases = config.require("dataset.column_aliases")
        df = resolve_columns(raw_df, aliases)
        del raw_df  # `df` may share the same underlying arrays (pandas rename is a view) — dropping the extra name reference doesn't free them yet, but avoids a needless second full-frame reference existing past this point

        pixel_encoding = config.require("dataset.pixel_encoding")
        allowed_values = set(pixel_encoding.values())
        allowed_classes = config.require("dataset.label_classes")
        min_valid_pixels = int(config.get("dataset.min_valid_wafer_pixels", 25))

        cache_dir = run_dir / "ingestion"
        wafer_maps_path = cache_dir / "wafer_maps.bin"
        report = ValidationReport(total_rows=len(df))
        metadata_rows = []

        with RaggedArrayWriter(wafer_maps_path) as writer:
            for row_id, row in enumerate(df.itertuples(index=False)):
                wafer_map = getattr(row, "waferMap")
                failure_label = decode_nested_label(getattr(row, "failureType", None))
                split_label = decode_nested_label(getattr(row, "trianTestLabel", None))

                map_issue = validate_wafer_map(wafer_map, allowed_values, min_valid_pixels)
                label_issue = validate_label(failure_label, allowed_classes)

                if map_issue is not None:
                    report.add_issue(row_id, map_issue)
                    continue
                if label_issue is not None:
                    report.add_issue(row_id, label_issue)
                    continue

                arr = np.asarray(wafer_map, dtype=np.uint8)
                h, w = wafer_map_dims(arr)
                byte_offset, n_bytes = writer.write(arr)  # streamed to disk immediately — `arr` is freed at next loop iteration

                die_size = getattr(row, "dieSize", None)
                lot_name = getattr(row, "lotName", None)
                wafer_index = getattr(row, "waferIndex", None)
                resolved_label = failure_label if failure_label is not None else "unlabeled"
                is_labeled = failure_label is not None

                metadata_rows.append(
                    {
                        "row_id": row_id,
                        "lot_name": lot_name,
                        "wafer_index": wafer_index,
                        "height": h,
                        "width": w,
                        "die_size": float(die_size) if die_size is not None else float(np.count_nonzero(arr)),
                        "valid_die_pixels": int(np.isin(arr, [v for v in allowed_values if v != 0]).sum()),
                        "failed_die_pixels": int(np.sum(arr == pixel_encoding["failed_die"])),
                        "failure_type": resolved_label,
                        "split": split_label if split_label is not None else "unknown",
                        "is_labeled": is_labeled,
                        "cache_index": len(metadata_rows),
                        "raw_byte_offset": byte_offset,
                        "raw_byte_length": n_bytes,
                    }
                )
                report.label_counts[resolved_label] = report.label_counts.get(resolved_label, 0) + 1
                dim_key = f"{h}x{w}"
                report.dim_distribution[dim_key] = report.dim_distribution.get(dim_key, 0) + 1

                if (row_id + 1) % 50_000 == 0:
                    logger.info("  ...%d/%d rows processed (peak RSS: %.0f MB)", row_id + 1, len(df), current_rss_mb())

        # free the (potentially several-GB) source DataFrame as early as possible —
        # everything needed from it has already been streamed to disk above.
        del df
        gc.collect()
        logger.info("Freed source DataFrame (peak RSS after free: %.0f MB)", current_rss_mb())

        report.valid_rows = len(metadata_rows)
        report.dropped_rows = report.total_rows - report.valid_rows

        if report.valid_rows == 0:
            raise ValueError("Every row failed validation — check dataset.column_aliases / pixel_encoding in config.yaml")

        metadata_df = pd.DataFrame(metadata_rows)
        metadata_path = save_parquet(metadata_df, cache_dir / "metadata.parquet")
        report_path = save_json(report.to_dict(), cache_dir / "validation_report.json")

        manifest.record(stage, "metadata", metadata_path, "parquet",
                         shape=list(metadata_df.shape),
                         description="One row per validated wafer: identifiers, dims, label, split, and raw_byte_offset/length into wafer_maps.bin.")
        manifest.record(stage, "wafer_maps", wafer_maps_path, "bin",
                         shape=[len(metadata_rows)],
                         description="Raw uint8 wafer map bytes, concatenated back-to-back. Read via src.utils.ragged_array.RaggedArrayReader "
                                     "+ metadata's raw_byte_offset/height/width — never load this file as a whole.")
        manifest.record(stage, "validation_report", report_path, "json",
                         shape=None,
                         description="Per-reason drop counts, label distribution, wafer-dimension distribution.")

        logger.info(
            "Ingestion complete: %d/%d rows valid (%d dropped). Peak RSS: %.0f MB. Label distribution: %s",
            report.valid_rows, report.total_rows, report.dropped_rows, current_rss_mb(), report.label_counts,
        )
        manifest.complete_stage(stage)
        return {
            "metadata_path": metadata_path,
            "wafer_maps_path": wafer_maps_path,
            "report": report.to_dict(),
        }

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise
