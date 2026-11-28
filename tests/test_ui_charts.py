import pytest
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from algorithms.preprocessing import make_preprocessing_config
from ui.components import draw_metric_comparison
from ui.processing import compare_preprocessing, process_image


def _process(algorithm: str):
    pixels = np.zeros((32, 40), dtype=np.uint8)
    pixels[:, 18:22] = 220
    image = Image.fromarray(pixels)
    return process_image(
        image,
        "chart-sample.png",
        "external",
        algorithm,  # type: ignore[arg-type]
        60,
        2,
    )


def test_comparison_charts_use_actual_metrics_and_render_both_algorithms() -> None:
    output = _process("Compare")
    figure = Figure()

    axes = draw_metric_comparison(figure, output.algorithm_results)

    assert len(axes) == 4
    assert [axis.get_title(loc="left") for axis in axes] == [
        "Processing time",
        "Edge density",
        "Mean absolute response",
        "Response standard deviation",
    ]
    for axis, field in zip(
        axes,
        (
            "processing_time_seconds",
            "edge_density_percent",
            "mean_absolute_response",
            "response_standard_deviation",
        ),
    ):
        assert [bar.get_height() for bar in axis.patches] == [
            getattr(result, field) for result in output.algorithm_results
        ]
        assert [text.get_text() for text in axis.get_legend().get_texts()] == [
            "Gaussian",
            "Butterworth",
        ]


@pytest.mark.parametrize("algorithm", ["Gaussian", "Butterworth"])
def test_single_algorithm_chart_has_one_series_and_no_fake_comparison(
    algorithm: str,
) -> None:
    output = _process(algorithm)
    figure = Figure()

    axes = draw_metric_comparison(figure, output.algorithm_results)

    assert len(axes) == 4
    for axis in axes:
        assert len(axis.patches) == 1
        assert [tick.get_text() for tick in axis.get_xticklabels()] == [
            algorithm
        ]
        assert [text.get_text() for text in axis.get_legend().get_texts()] == [
            algorithm
        ]


def test_chart_empty_state_does_not_show_a_comparison() -> None:
    figure = Figure()

    axes = draw_metric_comparison(figure, ())

    assert len(axes) == 1
    assert "Run processing" in axes[0].texts[0].get_text()
    assert not axes[0].patches


def test_preprocessing_impact_charts_keep_off_and_on_series_distinct() -> None:
    config = make_preprocessing_config(True, "gamma", {"gamma": 0.6})
    output = compare_preprocessing(
        Image.fromarray(np.tile(np.arange(40, dtype=np.uint8), (32, 1))),
        "chart-sample.png",
        "external",
        "Compare",
        60,
        2,
        config,
    )
    results = (
        *output.without_preprocessing.algorithm_results,
        *output.with_preprocessing.algorithm_results,
    )
    labels = (
        "OFF · Gaussian",
        "OFF · Butterworth",
        "ON · Gaussian",
        "ON · Butterworth",
    )
    figure = Figure()

    axes = draw_metric_comparison(figure, results, labels)

    for axis, field in zip(
        axes,
        (
            "processing_time_seconds",
            "edge_density_percent",
            "mean_absolute_response",
            "response_standard_deviation",
        ),
    ):
        assert [bar.get_height() for bar in axis.patches] == [
            getattr(result, field) for result in results
        ]
        assert [tick.get_text() for tick in axis.get_xticklabels()] == list(labels)
        assert [text.get_text() for text in axis.get_legend().get_texts()] == [
            "Gaussian",
            "Butterworth",
        ]
