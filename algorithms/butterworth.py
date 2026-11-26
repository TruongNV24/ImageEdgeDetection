"""Butterworth high-pass filtering in the Fourier domain."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np

from algorithms.fourier import (
    fourier_transform,
    inverse_fourier_transform,
    shift_frequency,
)


def _validate_cutoff(D0: Real) -> float:
    if isinstance(D0, bool) or not isinstance(D0, Real):
        raise TypeError("D0 must be a real number")
    cutoff = float(D0)
    if not np.isfinite(cutoff):
        raise ValueError("D0 must be finite")
    if cutoff <= 0:
        raise ValueError("D0 must be greater than zero")
    return cutoff


def _validate_order(n: Integral) -> int:
    if isinstance(n, bool) or not isinstance(n, Integral):
        raise TypeError("n must be a positive integer")
    if n <= 0:
        raise ValueError("n must be greater than zero")
    return int(n)


def butterworth_high_pass_filter(
    image_shape: tuple[int, int],
    D0: Real,
    n: Integral,
) -> np.ndarray:
    """Create a centered Butterworth high-pass mask for an image shape."""
    if (
        not isinstance(image_shape, tuple)
        or len(image_shape) != 2
        or any(
            isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
            for size in image_shape
        )
    ):
        raise ValueError("image_shape must be a pair of positive integers")
    cutoff = _validate_cutoff(D0)
    order = _validate_order(n)

    height, width = (int(size) for size in image_shape)
    vertical_distance = np.arange(height, dtype=np.float64) - height // 2
    horizontal_distance = np.arange(width, dtype=np.float64) - width // 2
    distance = np.hypot(vertical_distance[:, np.newaxis], horizontal_distance)
    nonzero_distance = distance > 0
    log_ratio = np.log(distance[nonzero_distance]) - np.log(cutoff)

    try:
        order_value = float(order)
    except OverflowError:
        order_value = np.inf
    with np.errstate(over="ignore", invalid="ignore"):
        exponent = (2.0 * order_value) * log_ratio
    exponent[log_ratio == 0] = 0.0
    mask = np.zeros(image_shape, dtype=np.float64)
    mask[nonzero_distance] = np.exp(-np.logaddexp(0.0, -exponent))
    return mask


def apply_butterworth_filter(
    shifted_fourier: np.ndarray,
    butterworth_mask: np.ndarray,
) -> np.ndarray:
    """Apply a Butterworth mask to a centered Fourier spectrum."""
    if not isinstance(shifted_fourier, np.ndarray):
        raise TypeError("shifted_fourier must be a NumPy array")
    if shifted_fourier.size == 0:
        raise ValueError("shifted_fourier must not be empty")
    if shifted_fourier.ndim != 2:
        raise ValueError("shifted_fourier must be a 2D array")
    if not np.issubdtype(shifted_fourier.dtype, np.complexfloating):
        raise TypeError("shifted_fourier must contain complex values")
    if not np.all(np.isfinite(shifted_fourier)):
        raise ValueError("shifted_fourier must not contain NaN or Inf values")

    if not isinstance(butterworth_mask, np.ndarray):
        raise TypeError("butterworth_mask must be a NumPy array")
    if butterworth_mask.size == 0:
        raise ValueError("butterworth_mask must not be empty")
    if butterworth_mask.ndim != 2:
        raise ValueError("butterworth_mask must be a 2D array")
    if not np.issubdtype(butterworth_mask.dtype, np.number) or np.issubdtype(
        butterworth_mask.dtype, np.complexfloating
    ):
        raise TypeError("butterworth_mask must contain real numeric values")
    if not np.all(np.isfinite(butterworth_mask)):
        raise ValueError("butterworth_mask must not contain NaN or Inf values")
    if np.any((butterworth_mask < 0) | (butterworth_mask > 1)):
        raise ValueError("butterworth_mask values must be between 0 and 1")
    if butterworth_mask.shape != shifted_fourier.shape:
        raise ValueError(
            "butterworth_mask and shifted_fourier must have the same shape"
        )

    return shifted_fourier * butterworth_mask


def process_butterworth(
    image: np.ndarray,
    D0: Real,
    n: Integral,
) -> dict[str, np.ndarray]:
    """Filter a grayscale image and return the mask, spectrum, and spatial result."""
    cutoff = _validate_cutoff(D0)
    order = _validate_order(n)
    fourier = fourier_transform(image)
    shifted_fourier = shift_frequency(fourier)
    butterworth_mask = butterworth_high_pass_filter(
        shifted_fourier.shape, cutoff, order
    )
    filtered_spectrum = apply_butterworth_filter(shifted_fourier, butterworth_mask)
    result_image = inverse_fourier_transform(filtered_spectrum)
    return {
        "butterworth_mask": butterworth_mask,
        "filtered_spectrum": filtered_spectrum,
        "result_image": result_image,
    }
