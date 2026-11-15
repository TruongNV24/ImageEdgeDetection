import numpy as np
import pytest

from algorithms.fourier import fourier_transform, shift_frequency
from algorithms.gaussian import (
    apply_gaussian_filter,
    gaussian_high_pass_filter,
    process_gaussian,
)


def test_gaussian_mask_has_requested_shape_and_bounded_values() -> None:
    mask = gaussian_high_pass_filter((7, 10), 2.5)

    assert mask.shape == (7, 10)
    assert np.all((mask >= 0) & (mask <= 1))


def test_gaussian_mask_is_zero_at_center_and_increases_with_distance() -> None:
    mask = gaussian_high_pass_filter((9, 9), 2.0)

    assert mask[4, 4] == 0
    assert mask[4, 5] < mask[4, 6] < mask[4, 8]


@pytest.mark.parametrize("shape", [(4, 7), (5, 6), (8, 8)])
def test_gaussian_mask_centers_zero_frequency_for_even_and_odd_sizes(
    shape: tuple[int, int],
) -> None:
    mask = gaussian_high_pass_filter(shape, 1.0)

    assert mask[shape[0] // 2, shape[1] // 2] == 0


def test_apply_gaussian_filter_multiplies_spectrum_without_mutation() -> None:
    shifted_fourier = np.array([[1 + 2j, 3 + 4j]], dtype=np.complex128)
    original = shifted_fourier.copy()
    mask = np.array([[0.0, 0.5]])

    result = apply_gaussian_filter(shifted_fourier, mask)

    np.testing.assert_array_equal(result, [[0j, 1.5 + 2j]])
    np.testing.assert_array_equal(shifted_fourier, original)


def test_process_gaussian_preserves_shape_and_input_and_returns_results() -> None:
    image = np.zeros((32, 48), dtype=np.float64)
    image[:, 24:] = 255
    original = image.copy()

    result = process_gaussian(image, 3.0)

    assert set(result) == {"gaussian_mask", "filtered_spectrum", "result_image"}
    for value in result.values():
        assert value.shape == image.shape
    assert np.issubdtype(result["filtered_spectrum"].dtype, np.complexfloating)
    assert np.issubdtype(result["result_image"].dtype, np.floating)
    np.testing.assert_array_equal(image, original)
    assert np.all(np.isfinite(result["result_image"]))
    assert np.max(np.abs(result["result_image"][:, 23:25])) > np.max(
        np.abs(result["result_image"][:, 8:16])
    )
    np.testing.assert_allclose(np.mean(result["result_image"]), 0, atol=1e-10)


def test_process_gaussian_uses_fourier_inverse_without_normalizing_result() -> None:
    image = np.arange(30, dtype=np.float64).reshape(5, 6)
    expected_mask = gaussian_high_pass_filter(image.shape, 2.0)
    expected_spectrum = shift_frequency(fourier_transform(image)) * expected_mask

    result = process_gaussian(image, 2.0)

    np.testing.assert_allclose(result["filtered_spectrum"], expected_spectrum)
    assert result["result_image"].min() < 0
    assert result["result_image"].max() > 0


@pytest.mark.parametrize(
    ("image_shape", "cutoff", "error"),
    [
        ((0, 4), 1.0, ValueError),
        ((4,), 1.0, ValueError),
        ((4, 4, 1), 1.0, ValueError),
        ((4, 4), 0, ValueError),
        ((4, 4), -1.0, ValueError),
        ((4, 4), np.nan, ValueError),
        ((4, 4), np.inf, ValueError),
        ((4, 4), "2", TypeError),
    ],
)
def test_gaussian_mask_rejects_invalid_shape_or_cutoff(
    image_shape: object,
    cutoff: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        gaussian_high_pass_filter(image_shape, cutoff)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("image", "cutoff", "error"),
    [
        (None, 1.0, TypeError),
        (np.array([]), 1.0, ValueError),
        (np.zeros((2, 2, 3)), 1.0, ValueError),
        (np.ones((2, 2)), 0, ValueError),
        (np.ones((2, 2)), -1.0, ValueError),
        (np.ones((2, 2)), "1", TypeError),
    ],
)
def test_process_gaussian_rejects_invalid_inputs(
    image: object,
    cutoff: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        process_gaussian(image, cutoff)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("spectrum", "mask", "error"),
    [
        (None, np.ones((2, 2)), TypeError),
        (np.array([]), np.ones((0,)), ValueError),
        (np.ones((2, 2)), np.ones((2, 2)), TypeError),
        (np.ones((2, 2), dtype=np.complex128), np.ones((2,)), ValueError),
        (np.ones((2, 2), dtype=np.complex128), np.full((2, 2), 1.1), ValueError),
        (
            np.full((2, 2), np.nan + 0j),
            np.ones((2, 2)),
            ValueError,
        ),
    ],
)
def test_apply_gaussian_filter_rejects_invalid_inputs(
    spectrum: object,
    mask: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        apply_gaussian_filter(spectrum, mask)  # type: ignore[arg-type]
