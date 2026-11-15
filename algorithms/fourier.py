"""NumPy-based 2D Fourier transforms for grayscale images."""

from __future__ import annotations

import numpy as np


def _validate_grayscale_image(image: np.ndarray) -> np.ndarray:
    """Validate a real-valued, finite, non-empty 2D grayscale image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.ndim != 2:
        raise ValueError("image must be a 2D grayscale array")
    if not np.issubdtype(image.dtype, np.number) or np.issubdtype(
        image.dtype, np.complexfloating
    ):
        raise TypeError("image must contain real numeric pixel values")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must not contain NaN or Inf values")
    return image


def _validate_fourier_matrix(fourier_matrix: np.ndarray) -> np.ndarray:
    """Validate a finite, non-empty 2D complex Fourier matrix."""
    if not isinstance(fourier_matrix, np.ndarray):
        raise TypeError("fourier_matrix must be a NumPy array")
    if fourier_matrix.size == 0:
        raise ValueError("fourier_matrix must not be empty")
    if fourier_matrix.ndim != 2:
        raise ValueError("fourier_matrix must be a 2D array")
    if not np.issubdtype(fourier_matrix.dtype, np.complexfloating):
        raise TypeError("fourier_matrix must contain complex values")
    if not np.all(np.isfinite(fourier_matrix)):
        raise ValueError("fourier_matrix must not contain NaN or Inf values")
    return fourier_matrix


def fourier_transform(image: np.ndarray) -> np.ndarray:
    """Compute the 2D FFT of a grayscale image.

    Args:
        image: A finite, non-empty 2D NumPy array of real pixel values.

    Returns:
        A complex Fourier matrix with the same height and width as ``image``.
    """
    source = _validate_grayscale_image(image)
    with np.errstate(over="ignore", invalid="ignore"):
        real_image = source.astype(np.float64, copy=False)
    if not np.all(np.isfinite(real_image)):
        raise ValueError("image values must be representable as finite float64 values")
    return np.fft.fft2(real_image)


def shift_frequency(fourier_matrix: np.ndarray) -> np.ndarray:
    """Shift the zero-frequency component of a Fourier matrix to its center.

    Args:
        fourier_matrix: A finite, non-empty 2D complex Fourier matrix.

    Returns:
        A new complex matrix with its zero-frequency component centered.
    """
    spectrum = _validate_fourier_matrix(fourier_matrix)
    return np.fft.fftshift(spectrum)


def calculate_magnitude_spectrum(fourier_matrix: np.ndarray) -> np.ndarray:
    """Compute a log-compressed magnitude spectrum from Fourier coefficients.

    Args:
        fourier_matrix: A finite, non-empty 2D complex Fourier matrix.

    Returns:
        A real-valued matrix calculated as ``log1p(abs(fourier_matrix))``.
    """
    spectrum = _validate_fourier_matrix(fourier_matrix)
    with np.errstate(over="ignore", invalid="ignore"):
        magnitude_spectrum = np.log1p(np.abs(spectrum))
    if not np.all(np.isfinite(magnitude_spectrum)):
        raise FloatingPointError("magnitude spectrum exceeds the supported numeric range")
    return magnitude_spectrum


def inverse_fourier_transform(shifted_fourier_matrix: np.ndarray) -> np.ndarray:
    """Reconstruct a real-valued image from a centered Fourier matrix.

    Args:
        shifted_fourier_matrix: A finite, non-empty 2D complex Fourier matrix
            whose zero-frequency component is centered.

    Returns:
        The real-valued inverse transform, with the input matrix's dimensions.
    """
    spectrum = _validate_fourier_matrix(shifted_fourier_matrix)
    spatial_image = np.fft.ifft2(np.fft.ifftshift(spectrum))
    return spatial_image.real


def process_fourier(image: np.ndarray) -> dict[str, np.ndarray]:
    """Run the forward transform, frequency shift, magnitude, and inverse.

    Args:
        image: A finite, non-empty 2D NumPy array of real grayscale pixels.

    Returns:
        A dictionary containing ``fourier``, ``shifted_fourier``,
        ``magnitude_spectrum``, and ``reconstructed_image`` matrices.
    """
    fourier_matrix = fourier_transform(image)
    shifted_fourier_matrix = shift_frequency(fourier_matrix)
    magnitude_spectrum = calculate_magnitude_spectrum(shifted_fourier_matrix)
    reconstructed_image = inverse_fourier_transform(shifted_fourier_matrix)
    return {
        "fourier": fourier_matrix,
        "shifted_fourier": shifted_fourier_matrix,
        "magnitude_spectrum": magnitude_spectrum,
        "reconstructed_image": reconstructed_image,
    }
