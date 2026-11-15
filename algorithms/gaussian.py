"""Gaussian high-pass filtering in the Fourier domain."""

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


def gaussian_high_pass_filter(
    image_shape: tuple[int, int],
    D0: Real,
) -> np.ndarray:
    """Create a centered Gaussian high-pass mask for an image shape."""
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

    height, width = (int(size) for size in image_shape)
    vertical_distance = np.arange(height, dtype=np.float64) - height // 2
    horizontal_distance = np.arange(width, dtype=np.float64) - width // 2
    distance = np.hypot(vertical_distance[:, np.newaxis], horizontal_distance)
    with np.errstate(over="ignore", under="ignore"):
        gaussian = np.exp(-0.5 * np.square(distance / cutoff))
    return np.clip(1.0 - gaussian, 0.0, 1.0)


def apply_gaussian_filter(
    shifted_fourier: np.ndarray,
    gaussian_mask: np.ndarray,
) -> np.ndarray:
    """Apply a Gaussian mask to a centered Fourier spectrum."""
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

    if not isinstance(gaussian_mask, np.ndarray):
        raise TypeError("gaussian_mask must be a NumPy array")
    if gaussian_mask.size == 0:
        raise ValueError("gaussian_mask must not be empty")
    if gaussian_mask.ndim != 2:
        raise ValueError("gaussian_mask must be a 2D array")
    if not np.issubdtype(gaussian_mask.dtype, np.number) or np.issubdtype(
        gaussian_mask.dtype, np.complexfloating
    ):
        raise TypeError("gaussian_mask must contain real numeric values")
    if not np.all(np.isfinite(gaussian_mask)):
        raise ValueError("gaussian_mask must not contain NaN or Inf values")
    if np.any((gaussian_mask < 0) | (gaussian_mask > 1)):
        raise ValueError("gaussian_mask values must be between 0 and 1")
    if gaussian_mask.shape != shifted_fourier.shape:
        raise ValueError("gaussian_mask and shifted_fourier must have the same shape")

    return shifted_fourier * gaussian_mask


def process_gaussian(image: np.ndarray, D0: Real) -> dict[str, np.ndarray]:
    """Filter a grayscale image and return the mask, spectrum, and spatial result."""
    cutoff = _validate_cutoff(D0)
    fourier = fourier_transform(image)
    shifted_fourier = shift_frequency(fourier)
    gaussian_mask = gaussian_high_pass_filter(shifted_fourier.shape, cutoff)
    filtered_spectrum = apply_gaussian_filter(shifted_fourier, gaussian_mask)
    result_image = inverse_fourier_transform(filtered_spectrum)
    return {
        "gaussian_mask": gaussian_mask,
        "filtered_spectrum": filtered_spectrum,
        "result_image": result_image,
    }
