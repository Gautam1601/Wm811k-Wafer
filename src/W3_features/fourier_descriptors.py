"""Fourier (boundary) descriptors of the dominant defect region.

Traces the contour of the largest defect connected component, represents
it as a complex sequence z(t) = x(t) + i*y(t), and takes the magnitude
spectrum of its discrete Fourier transform. The DC term (F0, encodes
absolute position) is dropped for translation invariance and every
coefficient is normalized by |F1| for scale invariance — what remains is
a compact, rotation-robust description of contour *shape*: smooth and
low-frequency-dominated for a near-circular blob (Center, Donut), noisy
and high-frequency for a jagged/elongated one (Scratch).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def fourier_descriptor_feature_names(n_coefficients: int) -> list[str]:
    return [f"fourier_desc_{i + 1}" for i in range(n_coefficients)]


def fourier_descriptor_features(wafer_map: np.ndarray, n_coefficients: int = 16, defect_value: int = 2) -> np.ndarray:
    mask = (wafer_map == defect_value).astype(np.uint8)
    if mask.sum() == 0:
        return np.zeros(n_coefficients, dtype=np.float64)

    labeled, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(n_coefficients, dtype=np.float64)
    sizes = ndi.sum(mask, labeled, index=np.arange(1, n + 1))
    largest_label = int(np.argmax(sizes)) + 1
    component = (labeled == largest_label).astype(np.uint8)

    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros(n_coefficients, dtype=np.float64)

    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 4:
        return np.zeros(n_coefficients, dtype=np.float64)

    z = contour[:, 0].astype(np.float64) + 1j * contour[:, 1].astype(np.float64)
    fourier = np.fft.fft(z)

    magnitudes = np.abs(fourier)
    f1 = magnitudes[1] if len(magnitudes) > 1 and magnitudes[1] > 1e-9 else 1.0
    normalized = magnitudes[1:n_coefficients + 1] / f1  # drop F0 (translation), normalize by F1 (scale)

    if len(normalized) < n_coefficients:
        normalized = np.pad(normalized, (0, n_coefficients - len(normalized)))

    return normalized.astype(np.float64)
