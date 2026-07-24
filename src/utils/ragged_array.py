"""Streaming storage for ragged (variable-dimension) arrays.

WM811K wafer maps vary in dimension per lot (roughly 6x21 up to 300x202 in
the real dataset). The naive way to cache 800K+ of them — build a Python
list of numpy arrays, then `joblib.dump` the whole list — requires the
entire dataset resident in RAM simultaneously (once as the source
DataFrame's object column, again as the list), which is exactly what made
`W1_ingestion` and `W2_preprocessing` OOM on memory-constrained machines
at real WM811K scale (~811K wafers). See README §Memory & Performance.

`RaggedArrayWriter` writes each array's raw bytes back-to-back into a
single flat binary file, one wafer at a time, so peak memory during
writing is O(1) — never O(N). `RaggedArrayReader` opens that file as a
`numpy.memmap` (backed by the OS, not the Python heap) and slices out any
single wafer on demand without ever loading the other 810,999 wafers into
RAM. This is the same idea as HDF5 variable-length datasets, implemented
directly in numpy so the project doesn't need an extra binary dependency.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class RaggedArrayWriter:
    """Append 2D uint8 arrays to a flat binary file, one at a time.

    Usage:
        writer = RaggedArrayWriter(path)
        for wafer_map in wafers:
            offset, n_bytes = writer.write(wafer_map)
            # record (offset, n_bytes, *wafer_map.shape) in your metadata row
        writer.close()
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "wb")
        self._offset = 0

    def write(self, array: np.ndarray) -> tuple[int, int]:
        arr = np.ascontiguousarray(array, dtype=np.uint8)
        data = arr.tobytes()
        offset = self._offset
        self._fh.write(data)
        self._offset += len(data)
        return offset, len(data)

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "RaggedArrayWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class RaggedArrayReader:
    """Random-access reader for a file written by `RaggedArrayWriter`.

    Opens the file once as a memory-map — subsequent `.read(offset, h, w)`
    calls are O(1) memory, regardless of file size, because the OS pages
    in only the bytes actually sliced rather than the whole file.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._mmap = np.memmap(self.path, dtype=np.uint8, mode="r")

    def read(self, offset: int, height: int, width: int) -> np.ndarray:
        n_bytes = height * width
        flat = self._mmap[offset: offset + n_bytes]
        return np.array(flat).reshape(height, width)  # copy out of the mmap so callers can safely mutate

    def close(self) -> None:
        # np.memmap has no explicit close; dropping the reference and letting
        # the OS unmap on GC is the documented approach.
        del self._mmap
