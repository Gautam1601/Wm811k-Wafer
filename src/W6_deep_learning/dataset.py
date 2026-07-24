"""PyTorch Dataset wrapping W2's cached `canonical_maps.npy`.

Encodes the 3-channel one-hot tensor **on the fly, per sample**, inside
`__getitem__`, rather than reading a precomputed tensor array. A single
sample's encoded tensor is tiny (3 x 64 x 64 float32 ~= 49KB); at real
WM811K scale (~811K wafers) precomputing and caching that for the whole
dataset up front costs ~9.3GB of RAM/disk for something a DataLoader can
produce per-batch for free. `canonical_maps` is expected to be opened via
`mmap_mode='r'` (see `src/utils/cache_io.py::load_npy_mmap`) so indexing
into it doesn't pull the whole array into RAM either.
"""

from __future__ import annotations

import numpy as np

from src.W2_preprocessing.tensor_encode import encode_tensor

try:
    import torch
    from torch.utils.data import Dataset
    TORCH_AVAILABLE = True
except Exception:  # noqa: BLE001
    TORCH_AVAILABLE = False
    Dataset = object  # type: ignore


if TORCH_AVAILABLE:

    class WaferTensorDataset(Dataset):
        def __init__(self, canonical_maps: np.ndarray, indices: np.ndarray, labels: np.ndarray, pixel_encoding: dict[str, int]):
            """
            canonical_maps: (N_total, H, W) uint8 array (may be a memmap covering the whole dataset)
            indices: which rows of canonical_maps this split uses (train/val/test subset)
            labels: label ids aligned 1:1 with `indices`
            """
            self.canonical_maps = canonical_maps
            self.indices = indices
            self.labels = torch.from_numpy(labels).long()
            self.pixel_encoding = pixel_encoding

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, idx: int):
            row = np.array(self.canonical_maps[self.indices[idx]])  # pull just this one wafer out of the memmap
            tensor = encode_tensor(row, self.pixel_encoding)         # (3, H, W) float32, computed fresh each call
            return torch.from_numpy(tensor), self.labels[idx]
