import csv

import numpy as np
import pytest
from PIL import Image

from ui.exports import CSV_FIELDS, export_processing_csv, save_processing_images
from ui.processing import ImageProcessingResult, process_image


@pytest.fixture
def comparison_result() -> ImageProcessingResult:
    pixels = np.zeros((31, 47), dtype=np.uint8)
    pixels[:, 20:25] = 235
    image = Image.fromarray(pixels)
    return process_image(
        image,
        "sample.png",
        "external",
        "Compare",
        60,
        2,
    )


def test_png_export_writes_actual_arrays_for_both_algorithms(
    tmp_path,
    comparison_result: ImageProcessingResult,
) -> None:
    paths = save_processing_images(
        comparison_result,
        "sample.png",
        tmp_path,
    )

    assert len(paths) == 10
    assert all(path.exists() and path.suffix == ".png" for path in paths)
    for path in paths:
        with Image.open(path) as saved:
            pixels = np.asarray(saved)
        assert pixels.dtype == np.uint8
        assert pixels.shape == (512, 512)

    gaussian = comparison_result.algorithm_results[0]
    original_path = tmp_path / "sample_gaussian_original_grayscale.png"
    response_path = tmp_path / "sample_gaussian_high_pass_response.png"
    edge_path = tmp_path / "sample_gaussian_binary_edges.png"
    with Image.open(original_path) as saved:
        np.testing.assert_array_equal(saved, comparison_result.grayscale_image)
    with Image.open(response_path) as saved:
        np.testing.assert_array_equal(
            saved, gaussian.postprocessed.normalized_response
        )
    with Image.open(edge_path) as saved:
        np.testing.assert_array_equal(saved, gaussian.postprocessed.edge_map)


def test_png_export_requires_explicit_overwrite_confirmation(
    tmp_path,
    comparison_result: ImageProcessingResult,
) -> None:
    paths = save_processing_images(comparison_result, "sample.png", tmp_path)
    original_bytes = paths[0].read_bytes()

    with pytest.raises(FileExistsError, match="already exist"):
        save_processing_images(comparison_result, "sample.png", tmp_path)

    assert paths[0].read_bytes() == original_bytes


def test_png_export_rejects_missing_output_directory(
    tmp_path,
    comparison_result: ImageProcessingResult,
) -> None:
    with pytest.raises(NotADirectoryError):
        save_processing_images(
            comparison_result,
            "sample.png",
            tmp_path / "missing",
        )


def test_csv_export_has_expected_fields_and_compare_rows(
    tmp_path,
    comparison_result: ImageProcessingResult,
) -> None:
    path = export_processing_csv(
        comparison_result,
        "ảnh sample.png",
        tmp_path / "résultats.csv",
    )

    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)
        assert tuple(reader.fieldnames or ()) == CSV_FIELDS

    assert path.read_bytes().startswith(b"input_image_filename,")
    assert len(rows) == 2
    assert [row["algorithm"] for row in rows] == ["Gaussian", "Butterworth"]
    assert all(row["input_image_filename"] == "ảnh sample.png" for row in rows)
    gaussian, butterworth = comparison_result.algorithm_results
    assert rows[0]["butterworth_order_n"] == ""
    assert float(rows[0]["cutoff_radius_R"]) == gaussian.radius
    assert float(rows[0]["actual_D0"]) == pytest.approx(gaussian.actual_D0)
    assert rows[1]["butterworth_order_n"] == str(butterworth.order_n)
    assert float(rows[1]["actual_D0"]) == pytest.approx(butterworth.actual_D0)
    for row, result in zip(rows, comparison_result.algorithm_results):
        assert float(row["processing_time_seconds"]) == result.processing_time_seconds
        assert float(row["edge_density_percent"]) == result.edge_density_percent
        assert float(row["mean_absolute_response"]) == result.mean_absolute_response
        assert (
            float(row["response_standard_deviation"])
            == result.response_standard_deviation
        )
        assert (
            float(row["otsu_threshold"])
            == result.postprocessed.otsu_threshold
        )


def test_csv_export_requires_explicit_overwrite_confirmation(
    tmp_path,
    comparison_result: ImageProcessingResult,
) -> None:
    path = export_processing_csv(
        comparison_result,
        "sample.png",
        tmp_path / "metrics.csv",
    )
    original_bytes = path.read_bytes()

    with pytest.raises(FileExistsError, match="already exists"):
        export_processing_csv(
            comparison_result,
            "sample.png",
            path,
        )

    assert path.read_bytes() == original_bytes
