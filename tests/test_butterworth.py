import numpy as np
import pytest

from algorithms.butterworth import (
    apply_butterworth_filter,
    butterworth_high_pass_filter,
    process_butterworth,
)
from algorithms.fourier import fourier_transform, shift_frequency


def test_butterworth_mask_changes_with_cutoff_frequency() -> None:
    lower_cutoff = butterworth_high_pass_filter((9, 9), 1.0, 2)
    higher_cutoff = butterworth_high_pass_filter((9, 9), 2.0, 2)

    assert lower_cutoff[4, 5] > higher_cutoff[4, 5]
    assert lower_cutoff[4, 4] == higher_cutoff[4, 4] == 0


def test_butterworth_mask_changes_with_order_around_cutoff() -> None:
    first_order = butterworth_high_pass_filter((9, 9), 2.0, 1)
    higher_order = butterworth_high_pass_filter((9, 9), 2.0, 4)

    assert first_order[4, 6] == higher_order[4, 6] == pytest.approx(0.5)
    assert higher_order[4, 5] < first_order[4, 5]
    assert higher_order[4, 8] > first_order[4, 8]


@pytest.mark.parametrize("shape", [(7, 10), (8, 9)])
def test_butterworth_mask_has_shape_float_values_and_center_zero(
    shape: tuple[int, int],
) -> None:
    mask = butterworth_high_pass_filter(shape, 2.5, 3)

    assert mask.shape == shape
    assert np.issubdtype(mask.dtype, np.floating)
    assert mask[shape[0] // 2, shape[1] // 2] == 0
    assert np.all((mask >= 0) & (mask <= 1))


def test_butterworth_mask_remains_finite_for_extreme_cutoffs_and_order() -> None:
    for cutoff, order in [(1e-300, 1000), (1e300, 1000), (1.0, 10**400)]:
        mask = butterworth_high_pass_filter((9, 9), cutoff, order)
        assert np.all(np.isfinite(mask))
        assert np.all((mask >= 0) & (mask <= 1))
        assert mask[4, 4] == 0


def test_apply_butterworth_filter_multiplies_without_mutating_spectrum() -> None:
    spectrum = np.array([[1 + 2j, 3 + 4j]], dtype=np.complex128)
    original = spectrum.copy()
    mask = np.array([[0.0, 0.5]])

    result = apply_butterworth_filter(spectrum, mask)

    np.testing.assert_array_equal(result, [[0j, 1.5 + 2j]])
    np.testing.assert_array_equal(spectrum, original)


def test_process_butterworth_returns_filtered_results_with_expected_types() -> None:
    image = np.arange(30, dtype=np.float64).reshape(5, 6)
    original = image.copy()
    expected_mask = butterworth_high_pass_filter(image.shape, 2.0, 3)
    expected_spectrum = shift_frequency(fourier_transform(image)) * expected_mask

    result = process_butterworth(image, 2.0, 3)

    assert set(result) == {
        "butterworth_mask",
        "filtered_spectrum",
        "result_image",
    }
    for value in result.values():
        assert value.shape == image.shape
        assert np.all(np.isfinite(value))
    assert np.issubdtype(result["butterworth_mask"].dtype, np.floating)
    assert np.issubdtype(result["filtered_spectrum"].dtype, np.complexfloating)
    assert np.issubdtype(result["result_image"].dtype, np.floating)
    np.testing.assert_allclose(result["filtered_spectrum"], expected_spectrum)
    np.testing.assert_array_equal(image, original)
    assert result["filtered_spectrum"][image.shape[0] // 2, image.shape[1] // 2] == 0


@pytest.mark.parametrize(
    ("image_shape", "cutoff", "order", "error"),
    [
        ((0, 4), 1.0, 2, ValueError),
        ((4,), 1.0, 2, ValueError),
        ((4, 4, 1), 1.0, 2, ValueError),
        ((4, 4), 0, 2, ValueError),
        ((4, 4), -1.0, 2, ValueError),
        ((4, 4), np.nan, 2, ValueError),
        ((4, 4), np.inf, 2, ValueError),
        ((4, 4), "2", 2, TypeError),
        ((4, 4), 1.0, 0, ValueError),
        ((4, 4), 1.0, -1, ValueError),
        ((4, 4), 1.0, 1.5, TypeError),
        ((4, 4), 1.0, True, TypeError),
    ],
)
def test_butterworth_mask_rejects_invalid_parameters(
    image_shape: object,
    cutoff: object,
    order: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        butterworth_high_pass_filter(image_shape, cutoff, order)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("image", "cutoff", "order", "error"),
    [
        (None, 1.0, 2, TypeError),
        (np.array([]), 1.0, 2, ValueError),
        (np.zeros((2, 2, 3)), 1.0, 2, ValueError),
        (np.ones((2, 2)), 1.0, 0, ValueError),
        (np.ones((2, 2)), 1.0, 1.5, TypeError),
    ],
)
def test_process_butterworth_rejects_invalid_inputs(
    image: object,
    cutoff: object,
    order: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        process_butterworth(image, cutoff, order)  # type: ignore[arg-type]
