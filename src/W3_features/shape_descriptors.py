"""Shape descriptors of the dominant defect region.

Computed via `skimage.measure.regionprops` on the largest connected
component of the defect mask — the "main" defect blob for pattern types
that are spatially coherent (Center, Donut, Loc, Scratch). All linear
measurements are normalized by wafer size so descriptors are comparable
across the dataset's variable original wafer geometries even after
canonicalization.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from .geometry import center_and_radius

FEATURE_NAMES = [
    "shape_area_ratio", "shape_perimeter_ratio", "shape_major_axis_ratio",
    "shape_minor_axis_ratio", "shape_eccentricity", "shape_solidity",
    "shape_extent", "shape_equiv_diameter_ratio", "shape_convex_area_ratio",
    "shape_centroid_dist_from_center_ratio", "shape_orientation",
]


def _largest_component_props(defect_mask: np.ndarray) -> "measure._regionprops.RegionProperties | None":
    labeled, n = ndi.label(defect_mask, structure=np.ones((3, 3)))
    if n == 0:
        return None
    props = measure.regionprops(labeled)
    return max(props, key=lambda p: p.area)


def shape_descriptor_features(wafer_map: np.ndarray, defect_value: int = 2, outside_value: int = 0) -> np.ndarray:
    h, w = wafer_map.shape
    norm_area = h * w
    norm_perimeter = np.sqrt(h ** 2 + w ** 2)
    cy, cx, radius = center_and_radius(wafer_map, outside_value)

    dm = wafer_map == defect_value
    prop = _largest_component_props(dm)

    if prop is None:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    centroid_dist = float(np.sqrt((prop.centroid[0] - cy) ** 2 + (prop.centroid[1] - cx) ** 2))
    convex_area = getattr(prop, "area_convex", None)
    if convex_area is None:
        convex_area = prop.convex_area
    major_axis = getattr(prop, "axis_major_length", None)
    if major_axis is None:
        major_axis = prop.major_axis_length
    minor_axis = getattr(prop, "axis_minor_length", None)
    if minor_axis is None:
        minor_axis = prop.minor_axis_length
    equiv_diameter = getattr(prop, "equivalent_diameter_area", None)
    if equiv_diameter is None:
        equiv_diameter = prop.equivalent_diameter

    return np.array([
        prop.area / norm_area,
        prop.perimeter / norm_perimeter,
        major_axis / norm_perimeter,
        minor_axis / norm_perimeter,
        prop.eccentricity,
        prop.solidity,
        prop.extent,
        equiv_diameter / norm_perimeter,
        convex_area / norm_area,
        centroid_dist / (radius + 1e-6),
        prop.orientation,
    ], dtype=np.float64)
