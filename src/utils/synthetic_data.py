"""Synthetic WM811K-shaped dataset generator.

The real LSWMD.pkl is ~3.5GB and is not distributed with this repository
(see README §2 for the download instructions). To validate that every
pipeline stage actually runs end-to-end without access to the real file,
this module fabricates a dataset that is schema-identical to WM811K: the
same column names, the same quirky nested-array encoding Kaggle
distributions of this dataset are known for (`failureType` /
`trianTestLabel` stored as `array([['Center']], dtype='<U8')` rather than
a plain string), the same {0,1,2} pixel encoding, and the same variable
per-lot wafer map dimensions.

This is a smoke-testing tool ONLY. It is never used to produce a research
claim, and the pipeline output produced from it must never be presented as
a result on the real dataset — see README §8 (Validation performed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_LABEL_CLASSES = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
    "Random", "Scratch", "Near-full",
]


def _circular_footprint(size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2
    radius = size / 2 - 0.5
    dist = np.sqrt((yy - center) ** 2 + (xx - center) ** 2)
    return dist <= radius


def _base_wafer(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    footprint = _circular_footprint(size)
    wafer = np.zeros((size, size), dtype=np.uint8)
    wafer[footprint] = 1
    return wafer, footprint


def _inject_pattern(wafer: np.ndarray, footprint: np.ndarray, label: str, rng: np.random.Generator) -> np.ndarray:
    size = wafer.shape[0]
    center = (size - 1) / 2
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.sqrt((yy - center) ** 2 + (xx - center) ** 2)
    max_r = dist[footprint].max()

    defect = np.zeros_like(wafer, dtype=bool)

    if label == "none":
        pass

    elif label == "Center":
        r = rng.uniform(0.15, 0.35) * max_r
        defect = footprint & (dist <= r)

    elif label == "Donut":
        r_in = rng.uniform(0.35, 0.5) * max_r
        r_out = r_in + rng.uniform(0.12, 0.2) * max_r
        defect = footprint & (dist >= r_in) & (dist <= r_out)

    elif label == "Edge-Ring":
        r_in = rng.uniform(0.82, 0.9) * max_r
        defect = footprint & (dist >= r_in)

    elif label == "Edge-Loc":
        angle0 = rng.uniform(0, 2 * np.pi)
        angle_span = rng.uniform(0.5, 1.2)
        theta = np.arctan2(yy - center, xx - center)
        angular = np.abs(((theta - angle0 + np.pi) % (2 * np.pi)) - np.pi) < angle_span
        defect = footprint & (dist >= 0.78 * max_r) & angular

    elif label == "Loc":
        cy = center + rng.uniform(-0.5, 0.5) * max_r
        cx = center + rng.uniform(-0.5, 0.5) * max_r
        r = rng.uniform(0.1, 0.22) * max_r
        local_dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        defect = footprint & (local_dist <= r)

    elif label == "Scratch":
        n_points = rng.integers(15, 35)
        angle = rng.uniform(0, np.pi)
        length = rng.uniform(0.5, 0.9) * 2 * max_r
        cy = center + rng.uniform(-0.3, 0.3) * max_r
        cx = center + rng.uniform(-0.3, 0.3) * max_r
        t = np.linspace(-length / 2, length / 2, n_points)
        ys = (cy + t * np.sin(angle)).astype(int)
        xs = (cx + t * np.cos(angle)).astype(int)
        for y, x in zip(ys, xs):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy_i, xx_i = y + dy, x + dx
                    if 0 <= yy_i < size and 0 <= xx_i < size and footprint[yy_i, xx_i]:
                        defect[yy_i, xx_i] = True

    elif label == "Near-full":
        defect = footprint & (rng.random(wafer.shape) < 0.85)

    elif label == "Random":
        density = rng.uniform(0.03, 0.1)
        defect = footprint & (rng.random(wafer.shape) < density)

    wafer = wafer.copy()
    wafer[defect] = 2

    # background sensor speckle noise so denoising (W2) has something real to remove
    speckle = footprint & (~defect) & (rng.random(wafer.shape) < 0.004)
    wafer[speckle] = 2

    return wafer


def generate_synthetic_wm811k(
    n_wafers: int = 1500,
    size_range: tuple[tuple[int, int], tuple[int, int]] = ((26, 26), (58, 58)),
    seed: int = 42,
) -> pd.DataFrame:
    """Return a DataFrame schema-identical to LSWMD.pkl.

    Class balance intentionally mirrors the real WM811K's heavy skew toward
    'none' and 'Random'-ish rarity of 'Near-full' / 'Donut', so that stages
    downstream (class weighting, stratified splits) get exercised the same
    way they would on the real data.
    """
    rng = np.random.default_rng(seed)

    class_weights = {
        "none": 0.34, "Random": 0.05, "Center": 0.09, "Donut": 0.05,
        "Edge-Loc": 0.13, "Edge-Ring": 0.13, "Loc": 0.13,
        "Scratch": 0.06, "Near-full": 0.02,
    }
    labels_pool = list(class_weights.keys())
    probs = np.array(list(class_weights.values()))
    probs = probs / probs.sum()

    n_unlabeled = max(1, int(0.02 * n_wafers))
    n_labeled = n_wafers - n_unlabeled

    rows = []
    lot_counter = 0
    wafer_in_lot = 0
    lot_size = rng.integers(15, 25)
    lot_name = f"lot_{lot_counter:04d}"

    all_labels = list(rng.choice(labels_pool, size=n_labeled, p=probs)) + [None] * n_unlabeled
    rng.shuffle(all_labels)

    for i, label in enumerate(all_labels):
        if wafer_in_lot >= lot_size:
            lot_counter += 1
            wafer_in_lot = 0
            lot_size = rng.integers(15, 25)
            lot_name = f"lot_{lot_counter:04d}"

        size = int(rng.integers(size_range[0][0], size_range[1][0] + 1))
        wafer, footprint = _base_wafer(size, rng)

        if label is None:
            wafer[footprint] = 1  # unlabeled wafers still have a valid die footprint
            failure_type_cell = np.array([], dtype=object)   # mirrors real LSWMD's empty-array-for-unlabeled quirk
            train_test_cell = np.array([], dtype=object)
        else:
            wafer = _inject_pattern(wafer, footprint, label, rng)
            failure_type_cell = np.array([[label]], dtype=object)  # mirrors array([['Center']], dtype='<U8')
            split = "Training" if rng.random() < 0.7 else "Test"
            train_test_cell = np.array([[split]], dtype=object)

        die_size = float(footprint.sum())
        rows.append(
            {
                "waferMap": wafer,
                "dieSize": die_size,
                "lotName": lot_name,
                "waferIndex": float(wafer_in_lot + 1),
                "trianTestLabel": train_test_cell,
                "failureType": failure_type_cell,
            }
        )
        wafer_in_lot += 1

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
