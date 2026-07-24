"""Tensor encoding: categorical wafer map -> multi-channel float tensor.

A single-channel wafer map with values {0, 1, 2} is a categorical encoding,
not a natural image — a CNN's convolutional filters implicitly assume
channel values are on a comparable, roughly-continuous scale. Feeding raw
{0,1,2} labels in one channel biases early filters toward treating
"outside wafer" (0) and "normal die" (1) as ordinally related to "failed
die" (2), which they are not. We instead one-hot-decompose into three
binary channels — normal-die mask, defect mask, wafer-footprint mask —
matching the `preprocessing.tensor_encoding.channels` order in config.yaml.
"""

from __future__ import annotations

import numpy as np


def encode_tensor(wafer_map: np.ndarray, pixel_encoding: dict[str, int]) -> np.ndarray:
    """Return a (3, H, W) float32 tensor: [normal_die_mask, defect_mask, footprint_mask]."""
    normal_val = pixel_encoding["normal_die"]
    defect_val = pixel_encoding["failed_die"]
    outside_val = pixel_encoding["outside"]

    normal_mask = (wafer_map == normal_val).astype(np.float32)
    defect_mask = (wafer_map == defect_val).astype(np.float32)
    footprint_mask = (wafer_map != outside_val).astype(np.float32)

    return np.stack([normal_mask, defect_mask, footprint_mask], axis=0)


def encode_tensor_batch(wafer_maps: np.ndarray, pixel_encoding: dict[str, int]) -> np.ndarray:
    """(N, H, W) categorical -> (N, 3, H, W) float32."""
    n = wafer_maps.shape[0]
    h, w = wafer_maps.shape[1], wafer_maps.shape[2]
    out = np.empty((n, 3, h, w), dtype=np.float32)
    for i in range(n):
        out[i] = encode_tensor(wafer_maps[i], pixel_encoding)
    return out
