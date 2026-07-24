"""W2 — Preprocessing.

Reads W1's `wafer_maps.bin` + `metadata.parquet` (never the raw PKL) and
produces:

  * `canonical_maps.npy` — (N, H, W) uint8, denoised + resized to a
                            common canvas, still categorical {0,1,2}.

Denoise and canonicalize are fused into a single **streaming** per-wafer
pass that writes directly into a preallocated `np.lib.format.open_memmap`
output array — never a Python list of all N wafers, and never a second
full-dataset copy sitting next to the first. Peak memory for this stage
is O(1) in the number of wafers, not O(N).

This stage **no longer precomputes a 3-channel float32 tensor for the
whole dataset** (an earlier version did — `tensor_maps.npy` — and at real
WM811K scale (~811K wafers x 64x64x3 float32) that array alone was
~9.3GB, which is what caused OOM crashes on memory-constrained machines).
The one-hot tensor encoding is cheap per-sample (~49KB), so W6's CNN
training now encodes each wafer on the fly inside its `Dataset.__getitem__`
— see `src/W6_deep_learning/dataset.py`. See README §Memory & Performance.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np

from src.utils.cache_io import load_parquet
from src.utils.config_loader import PlatformConfig
from src.utils.logging_utils import current_rss_mb
from src.utils.manifest import ManifestWriter
from src.utils.ragged_array import RaggedArrayReader

from .canonicalize import canonicalize_wafer_map
from .denoise import remove_speckle

logger = logging.getLogger("W2_preprocessing")


def run(config: PlatformConfig, run_dir: Path, manifest: ManifestWriter) -> dict:
    stage = "W2_preprocessing"
    manifest.start_stage(stage)
    try:
        wafer_maps_path = manifest.find_artifact("W1_ingestion", "wafer_maps")
        metadata_path = manifest.find_artifact("W1_ingestion", "metadata")
        if wafer_maps_path is None or metadata_path is None:
            raise RuntimeError("W1_ingestion artifacts not found — run W1 before W2.")

        metadata = load_parquet(metadata_path)
        n = len(metadata)
        logger.info("Streaming preprocessing for %d wafers (peak RSS before: %.0f MB)", n, current_rss_mb())

        pixel_encoding = config.require("dataset.pixel_encoding")
        canonical_size = tuple(config.get("preprocessing.canonical_size", [64, 64]))
        denoise_enabled = bool(config.get("preprocessing.denoise.enabled", True))
        min_component_pixels = int(config.get("preprocessing.denoise.min_component_pixels", 2))
        failed_value = pixel_encoding["failed_die"]

        cache_dir = run_dir / "preprocessing"
        cache_dir.mkdir(parents=True, exist_ok=True)
        canonical_path = cache_dir / "canonical_maps.npy"

        reader = RaggedArrayReader(wafer_maps_path)
        canonical_maps = np.lib.format.open_memmap(
            canonical_path, mode="w+", dtype=np.uint8, shape=(n, canonical_size[0], canonical_size[1]),
        )

        for i, row in enumerate(metadata.itertuples(index=False)):
            raw = reader.read(int(row.raw_byte_offset), int(row.height), int(row.width))
            if denoise_enabled:
                raw = remove_speckle(raw, failed_value, min_component_pixels)
            canonical_maps[i] = canonicalize_wafer_map(raw, canonical_size, "nearest")

            if (i + 1) % 50_000 == 0:
                canonical_maps.flush()  # periodically commit to disk so dirty pages don't pile up in memory
                logger.info("  ...%d/%d wafers processed (peak RSS: %.0f MB)", i + 1, n, current_rss_mb())

        canonical_maps.flush()
        reader.close()
        del canonical_maps  # release the memmap handle; data is safely on disk
        gc.collect()

        manifest.record(stage, "canonical_maps", canonical_path, "npy",
                         shape=[n, canonical_size[0], canonical_size[1]],
                         description=f"Denoised wafer maps resized to {canonical_size} via nearest-neighbor, still categorical {{0,1,2}}. "
                                     f"Read via mmap_mode='r' downstream — never load this array fully into RAM at real dataset scale.")

        logger.info("Preprocessing complete: canonical_maps shape=%s (peak RSS: %.0f MB)", (n, *canonical_size), current_rss_mb())
        manifest.complete_stage(stage)
        return {"canonical_maps_path": canonical_path}

    except Exception as exc:  # noqa: BLE001
        manifest.fail_stage(stage, str(exc))
        raise
