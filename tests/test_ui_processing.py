import math

import numpy as np
import pytest
from PIL import Image

from algorithms.butterworth import process_butterworth as run_butterworth
from algorithms.gaussian import process_gaussian as run_gaussian
from algorithms.preprocessing import PreprocessingConfig, make_preprocessing_config
from ui import processing
from ui.processing import compare_preprocessing, process_image


def _sample_image() -> Image.Image:
    x = np.arange(48, dtype=np.uint8)[None, :] * 5
    y = np.arange(36, dtype=np.uint8)[:, None] * 7
    red = np.broadcast_to(x, (36, 48))
    green = np.broadcast_to(y, (36, 48))
    blue = (red // 2 + green // 2).astype(np.uint8)
    return Image.fromarray(np.stack((red, green, blue), axis=2))


def _result(algorithm: str, radius: float = 60, order: int = 2):
    return process_image(
        _sample_image(),
        "sample.png",
        "clear_edges",
        algorithm,  # type: ignore[arg-type]
        radius,
        order,
    )


def test_gaussian_mode_uses_real_filter_and_experiment_cutoff_mapping() -> None:
    output = _result("Gaussian", radius=60, order=1)
    result = output.algorithm_results[0]
    expected_d0 = 60 / math.sqrt(2 * math.log(2))
    expected = run_gaussian(output.grayscale_image, expected_d0)

    assert output.algorithm_mode == "Gaussian"
    assert output.grayscale_image.shape == (512, 512)
    assert result.actual_D0 == pytest.approx(expected_d0)
    np.testing.assert_allclose(
        result.postprocessed.raw_response, expected["result_image"]
    )
    np.testing.assert_allclose(result.filter_response, expected["gaussian_mask"])


def test_fractional_radius_is_preserved_in_gaussian_cutoff_mapping() -> None:
    output = _result("Gaussian", radius=60.5)
    result = output.algorithm_results[0]

    assert result.radius == 60.5
    assert result.actual_D0 == pytest.approx(
        60.5 / math.sqrt(2 * math.log(2))
    )


def test_butterworth_mode_uses_radius_and_order() -> None:
    output = _result("Butterworth", radius=42, order=3)
    result = output.algorithm_results[0]
    expected = run_butterworth(output.grayscale_image, 42, 3)

    assert result.actual_D0 == 42
    assert result.order_n == 3
    np.testing.assert_allclose(
        result.postprocessed.raw_response, expected["result_image"]
    )
    np.testing.assert_allclose(
        result.filter_response, expected["butterworth_mask"]
    )


def test_compare_processes_the_same_preprocessed_array_with_both_algorithms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_inputs: list[np.ndarray] = []
    original_gaussian = processing.process_gaussian
    original_butterworth = processing.process_butterworth

    def capture_gaussian(image: np.ndarray, cutoff: float):
        image_inputs.append(image)
        return original_gaussian(image, cutoff)

    def capture_butterworth(image: np.ndarray, cutoff: float, order: int):
        image_inputs.append(image)
        return original_butterworth(image, cutoff, order)

    monkeypatch.setattr(processing, "process_gaussian", capture_gaussian)
    monkeypatch.setattr(processing, "process_butterworth", capture_butterworth)

    output = _result("Compare", radius=60, order=4)

    assert [result.algorithm for result in output.algorithm_results] == [
        "Gaussian",
        "Butterworth",
    ]
    assert len(image_inputs) == 2
    assert image_inputs[0] is image_inputs[1] is output.grayscale_image
    for result in output.algorithm_results:
        raw_response = result.postprocessed.raw_response
        edge_map = result.postprocessed.edge_map
        assert result.edge_density_percent == pytest.approx(
            np.count_nonzero(edge_map) * 100.0 / edge_map.size
        )
        assert result.mean_absolute_response == pytest.approx(
            np.mean(np.abs(raw_response))
        )
        assert result.response_standard_deviation == pytest.approx(
            np.std(raw_response)
        )


@pytest.mark.parametrize("algorithm", ["Gaussian", "Butterworth"])
def test_cutoff_radius_changes_the_actual_filter(algorithm: str) -> None:
    lower = _result(algorithm, radius=30).algorithm_results[0]
    higher = _result(algorithm, radius=90).algorithm_results[0]

    assert lower.actual_D0 != higher.actual_D0
    assert not np.array_equal(lower.filter_response, higher.filter_response)


def test_butterworth_order_changes_results_and_gaussian_ignores_order() -> None:
    first_order = _result("Butterworth", order=1).algorithm_results[0]
    fourth_order = _result("Butterworth", order=4).algorithm_results[0]
    gaussian_order_one = _result("Gaussian", order=1).algorithm_results[0]
    gaussian_order_four = _result("Gaussian", order=4).algorithm_results[0]

    assert not np.array_equal(first_order.filter_response, fourth_order.filter_response)
    np.testing.assert_array_equal(
        gaussian_order_one.filter_response, gaussian_order_four.filter_response
    )
    np.testing.assert_array_equal(
        gaussian_order_one.postprocessed.raw_response,
        gaussian_order_four.postprocessed.raw_response,
    )


def test_binary_maps_and_statistics_match_actual_signed_response() -> None:
    result = _result("Butterworth", radius=50, order=2).algorithm_results[0]
    raw_response = result.postprocessed.raw_response
    edge_map = result.postprocessed.edge_map

    assert set(np.unique(edge_map)).issubset({0, 255})
    assert result.processing_time_seconds >= 0
    assert result.edge_density_percent == pytest.approx(
        np.count_nonzero(edge_map) * 100.0 / edge_map.size
    )
    assert result.mean_absolute_response == pytest.approx(
        np.mean(np.abs(raw_response))
    )
    assert result.response_standard_deviation == pytest.approx(np.std(raw_response))


def test_constant_image_produces_finite_zero_safe_outputs() -> None:
    image = Image.new("RGB", (37, 19), color=(83, 83, 83))

    output = process_image(image, "constant.png", "external", "Gaussian", 60)
    result = output.algorithm_results[0]

    assert np.all(np.isfinite(result.postprocessed.raw_response))
    assert np.all(np.isfinite(result.postprocessed.normalized_response))
    assert set(np.unique(result.postprocessed.edge_map)).issubset({0, 255})


@pytest.mark.parametrize(
    ("algorithm", "radius", "order", "error"),
    [
        ("invalid", 60, 2, ValueError),
        ("Gaussian", 0, 2, ValueError),
        ("Gaussian", float("nan"), 2, ValueError),
        ("Butterworth", 60, 0, ValueError),
        ("Compare", 60, 1.5, TypeError),
    ],
)
def test_invalid_algorithm_parameters_fail_explicitly(
    algorithm: str,
    radius: float,
    order: int,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        process_image(
            _sample_image(),
            "sample.png",
            "external",
            algorithm,  # type: ignore[arg-type]
            radius,
            order,
        )


def test_non_pillow_input_is_rejected() -> None:
    with pytest.raises(TypeError, match="Pillow Image"):
        process_image(
            None,  # type: ignore[arg-type]
            "sample.png",
            "external",
            "Gaussian",
            60,
        )


def test_optional_preprocessing_is_applied_after_mandatory_grayscale() -> None:
    config = make_preprocessing_config(True, "gamma", {"gamma": 0.6})

    output = process_image(
        _sample_image(),
        "sample.png",
        "external",
        "Gaussian",
        60,
        preprocessing=config,
    )

    assert output.preprocessing_config == config
    assert output.original_grayscale_image.shape == (512, 512)
    assert output.preprocessed_grayscale_image.shape == (512, 512)
    np.testing.assert_array_equal(output.grayscale_image, output.preprocessed_grayscale_image)
    assert not np.array_equal(
        output.original_grayscale_image,
        output.preprocessed_grayscale_image,
    )


def test_preprocessing_comparison_uses_same_filter_parameters_for_off_and_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_inputs: list[np.ndarray] = []
    original_gaussian = processing.process_gaussian
    original_butterworth = processing.process_butterworth

    def capture_gaussian(image: np.ndarray, cutoff: float):
        captured_inputs.append(image)
        return original_gaussian(image, cutoff)

    def capture_butterworth(image: np.ndarray, cutoff: float, order: int):
        captured_inputs.append(image)
        return original_butterworth(image, cutoff, order)

    monkeypatch.setattr(processing, "process_gaussian", capture_gaussian)
    monkeypatch.setattr(processing, "process_butterworth", capture_butterworth)
    config = make_preprocessing_config(True, "median", {"kernel_size": 5})

    output = compare_preprocessing(
        _sample_image(),
        "sample.png",
        "external",
        "Compare",
        48,
        3,
        config,
    )

    off = output.without_preprocessing
    on = output.with_preprocessing
    assert output.preprocessing_config == config
    assert off.preprocessing_config.enabled is False
    assert on.preprocessing_config == config
    assert captured_inputs[0] is captured_inputs[1] is off.grayscale_image
    assert captured_inputs[2] is captured_inputs[3] is on.grayscale_image
    assert off.grayscale_image is off.original_grayscale_image
    assert on.grayscale_image is on.preprocessed_grayscale_image
    assert [
        (result.algorithm, result.radius, result.actual_D0, result.order_n)
        for result in off.algorithm_results
    ] == [
        (result.algorithm, result.radius, result.actual_D0, result.order_n)
        for result in on.algorithm_results
    ]


def test_preprocessing_comparison_requires_an_enabled_method() -> None:
    with pytest.raises(ValueError, match="requires an enabled method"):
        compare_preprocessing(
            _sample_image(),
            "sample.png",
            "external",
            "Gaussian",
            60,
            2,
            make_preprocessing_config(False, "median"),
        )


def test_off_mode_matches_the_previous_mandatory_preparation_path() -> None:
    image = _sample_image()

    previous_default = process_image(
        image,
        "sample.png",
        "external",
        "Gaussian",
        60,
    )
    explicit_off = process_image(
        image,
        "sample.png",
        "external",
        "Gaussian",
        60,
        preprocessing_mode="off",
    )

    np.testing.assert_array_equal(
        explicit_off.original_grayscale_image,
        previous_default.original_grayscale_image,
    )
    np.testing.assert_array_equal(
        explicit_off.preprocessed_grayscale_image,
        previous_default.preprocessed_grayscale_image,
    )
    np.testing.assert_array_equal(
        explicit_off.algorithm_results[0].postprocessed.raw_response,
        previous_default.algorithm_results[0].postprocessed.raw_response,
    )
    assert explicit_off.preprocessing_selection.mode == "off"
    assert explicit_off.preprocessing_config.enabled is False


def test_automatic_mode_applies_recommendation_to_the_real_processing_input() -> None:
    dark_image = Image.new("L", (48, 36), color=45)

    output = process_image(
        dark_image,
        "dark.png",
        "low_light",
        "Compare",
        60,
        preprocessing_mode="automatic",
    )

    assert output.preprocessing_selection.mode == "automatic"
    assert output.preprocessing_selection.recommendation.method == "gamma"
    assert output.preprocessing_config.method == "gamma"
    assert dict(output.preprocessing_config.parameters) == {"gamma": 0.7}
    assert not np.array_equal(
        output.original_grayscale_image,
        output.preprocessed_grayscale_image,
    )
    assert [result.algorithm for result in output.algorithm_results] == [
        "Gaussian",
        "Butterworth",
    ]


def test_automatic_preprocessing_comparison_records_recommendation_and_actual_mode() -> None:
    dark_image = Image.new("L", (48, 36), color=45)

    output = compare_preprocessing(
        dark_image,
        "dark.png",
        "low_light",
        "Gaussian",
        60,
        2,
        PreprocessingConfig(),
        preprocessing_mode="automatic",
    )

    assert output.without_preprocessing.preprocessing_selection.mode == "off"
    assert output.without_preprocessing.preprocessing_config.enabled is False
    assert output.with_preprocessing.preprocessing_selection.mode == "automatic"
    assert (
        output.with_preprocessing.preprocessing_selection.recommendation.method
        == "gamma"
    )
    np.testing.assert_array_equal(
        output.without_preprocessing.original_grayscale_image,
        output.with_preprocessing.original_grayscale_image,
    )
