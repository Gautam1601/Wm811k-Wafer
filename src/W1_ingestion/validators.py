"""Dataset validation and integrity checks.

Every row is checked independently so that a handful of malformed records
(a truncated wafer map, an out-of-range pixel value, a label outside the
9-class WM811K vocabulary) don't abort ingestion of the other ~800K good
rows — they're dropped, counted, and reported in `validation_report.json`
so the researcher can see exactly what was excluded and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .schema import wafer_map_dims


@dataclass
class RowIssue:
    row_index: int
    reason: str


@dataclass
class ValidationReport:
    total_rows: int = 0
    valid_rows: int = 0
    dropped_rows: int = 0
    issues: list[RowIssue] = field(default_factory=list)
    issue_counts: dict[str, int] = field(default_factory=dict)
    label_counts: dict[str, int] = field(default_factory=dict)
    dim_distribution: dict[str, int] = field(default_factory=dict)

    def add_issue(self, row_index: int, reason: str) -> None:
        self.issues.append(RowIssue(row_index, reason))
        self.issue_counts[reason] = self.issue_counts.get(reason, 0) + 1

    def to_dict(self) -> dict:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "dropped_rows": self.dropped_rows,
            "issue_counts": self.issue_counts,
            "label_counts": self.label_counts,
            "dim_distribution": self.dim_distribution,
            "sample_issues": [
                {"row_index": i.row_index, "reason": i.reason} for i in self.issues[:200]
            ],
        }


def validate_wafer_map(
    wafer_map,
    allowed_values: set[int],
    min_valid_pixels: int,
) -> str | None:
    """Return a reason string if invalid, else None."""
    try:
        arr = np.asarray(wafer_map)
    except Exception as exc:  # noqa: BLE001
        return f"unparseable_wafer_map: {exc}"

    if arr.ndim != 2:
        return f"wrong_ndim_{arr.ndim}"

    if arr.size == 0:
        return "empty_wafer_map"

    unique_vals = set(np.unique(arr).tolist())
    unexpected = unique_vals - allowed_values
    if unexpected:
        return f"unexpected_pixel_values_{sorted(unexpected)}"

    valid_die_count = int(np.isin(arr, [v for v in allowed_values if v != 0]).sum())
    if valid_die_count < min_valid_pixels:
        return f"too_few_valid_pixels_{valid_die_count}"

    return None


def validate_label(label: str | None, allowed_classes: list[str]) -> str | None:
    if label is None:
        return None  # unlabeled is allowed — tracked separately, not an error
    if label not in allowed_classes:
        return f"unknown_label_{label}"
    return None
