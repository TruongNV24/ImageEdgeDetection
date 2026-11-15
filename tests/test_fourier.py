import numpy as np
import pytest

from algorithms.fourier import (
    calculate_magnitude_spectrum,
    fourier_transform,
    inverse_fourier_transform,
    process_fourier,
    shift_frequency,
)


@pytest.mark.parametrize("shape", [(4, 4), (3, 5), (4, 5), (5, 4)])
def test_fourier_transform_matches_numpy_and_preserves_shape(shape: tuple[int, int]) -> None:
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    original = image.copy()

    result = fourier_transform(image)

    assert result.shape == image.shape
    assert np.issubdtype(result.dtype, np.complexfloating)
    np.testing.assert_allclose(result, np.fft.fft2(image.astype(np.float64)))
    np.testing.assert_array_equal(image, original)


def test_shift_frequency_centers_zero_frequency_component() -> None:
    image = np.ones((5, 6), dtype=np.float64)

    shifted = shift_frequency(fourier_transform(image))

    assert shifted.shape == image.shape
    assert shifted[2, 3] == pytest.approx(image.size)
    shifted_without_dc = shifted.copy()
    shifted_without_dc[2, 3] = 0
    np.testing.assert_allclose(shifted_without_dc, 0, atol=1e-12)


def test_calculate_magnitude_spectrum_is_finite_real_and_log_compressed() -> None:
    fourier_matrix = np.array([[0j, 3 + 4j]], dtype=np.complex128)

    result = calculate_magnitude_spectrum(fourier_matrix)

    assert result.shape == fourier_matrix.shape
    assert np.issubdtype(result.dtype, np.floating)
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, np.log1p(np.abs(fourier_matrix)))


@pytest.mark.parametrize("shape", [(4, 4), (3, 5), (4, 5), (5, 4)])
def test_inverse_fourier_transform_reconstructs_image(shape: tuple[int, int]) -> None:
    image = np.arange(np.prod(shape), dtype=np.float64).reshape(shape) / 3
    shifted_fourier_matrix = shift_frequency(fourier_transform(image))

    reconstructed = inverse_fourier_transform(shifted_fourier_matrix)

    assert reconstructed.shape == image.shape
    assert np.issubdtype(reconstructed.dtype, np.floating)
    np.testing.assert_allclose(reconstructed, image, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (None, TypeError),
        (np.array([]), ValueError),
        (np.zeros((2, 2, 3)), ValueError),
        (np.array([[np.nan]]), ValueError),
        (np.array([[np.inf]]), ValueError),
        (np.array([[1 + 2j]]), TypeError),
        (np.array([["pixel"]]), TypeError),
    ],
)
def test_fourier_transform_rejects_invalid_images(
    image: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        fourier_transform(image)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("operation", "matrix", "error"),
    [
        (shift_frequency, None, TypeError),
        (shift_frequency, np.array([]), ValueError),
        (shift_frequency, np.zeros((2, 2)), TypeError),
        (shift_frequency, np.ones((2, 2), dtype=np.complex128) * np.nan, ValueError),
        (calculate_magnitude_spectrum, np.zeros((2, 2)), TypeError),
        (inverse_fourier_transform, np.zeros((2, 2)), TypeError),
        (inverse_fourier_transform, np.zeros((1, 2, 2), dtype=np.complex128), ValueError),
    ],
)
def test_fourier_matrix_operations_reject_invalid_inputs(
    operation, matrix: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        operation(matrix)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((3, 4), dtype=np.uint8),
        np.full((3, 4), 7.5, dtype=np.float64),
    ],
)
def test_fourier_handles_zero_and_constant_images(image: np.ndarray) -> None:
    transformed = fourier_transform(image)
    reconstructed = inverse_fourier_transform(shift_frequency(transformed))

    assert np.all(np.isfinite(transformed))
    np.testing.assert_allclose(reconstructed, image, atol=1e-12)


def test_process_fourier_returns_all_results_and_reconstructs_input() -> None:
    image = np.arange(15, dtype=np.uint8).reshape(3, 5)
    original = image.copy()

    result = process_fourier(image)

    assert set(result) == {
        "fourier",
        "shifted_fourier",
        "magnitude_spectrum",
        "reconstructed_image",
    }
    assert result["fourier"].shape == image.shape
    assert result["shifted_fourier"].shape == image.shape
    assert result["magnitude_spectrum"].shape == image.shape
    assert result["reconstructed_image"].shape == image.shape
    assert np.issubdtype(result["fourier"].dtype, np.complexfloating)
    assert np.issubdtype(result["shifted_fourier"].dtype, np.complexfloating)
    assert np.issubdtype(result["magnitude_spectrum"].dtype, np.floating)
    assert np.issubdtype(result["reconstructed_image"].dtype, np.floating)
    assert np.all(np.isfinite(result["magnitude_spectrum"]))
    np.testing.assert_allclose(result["reconstructed_image"], image, atol=1e-12)
    np.testing.assert_array_equal(image, original)
