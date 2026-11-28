import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

import run_experiments as runner
from algorithms.preprocessing import PreprocessingConfig, make_preprocessing_config


def _create_dataset(root: Path) -> tuple[Path, ...]:
    paths: list[Path] = []
    for category_index, category in enumerate(runner.CATEGORIES):
        category_dir = root / category
        category_dir.mkdir(parents=True)
        for image_index in range(runner.EXPECTED_IMAGES_PER_CATEGORY):
            image = np.full(
                (8, 12, 3),
                (category_index * 20 + image_index) % 255,
                dtype=np.uint8,
            )
            path = category_dir / f"image_{image_index + 1}.jpg"
            assert cv2.imwrite(str(path), image)
            paths.append(path)
    return tuple(paths)


def test_discover_dataset_finds_all_36_images(tmp_path: Path) -> None:
    expected = _create_dataset(tmp_path / "dataset")

    discovered = runner.discover_dataset_images(tmp_path / "dataset")

    assert len(discovered) == 36
    assert set(discovered) == set(expected)
    assert Counter(path.parent.name for path in discovered) == {
        category: 6 for category in runner.CATEGORIES
    }


def test_plan_has_expected_run_counts_and_half_gain_cutoffs() -> None:
    plan = runner.build_experiment_plan()

    assert len(plan) == 13
    assert Counter(config.experiment for config in plan) == {
        "baseline": 2,
        "cutoff_sweep": 8,
        "order_sweep": 3,
    }
    for config in plan:
        if config.algorithm == "gaussian":
            assert config.actual_D0 == pytest.approx(
                config.half_gain_radius_R / np.sqrt(2 * np.log(2))
            )
        else:
            assert config.actual_D0 == config.half_gain_radius_R
    assert [
        config.butterworth_order_n
        for config in plan
        if config.experiment == "order_sweep"
    ] == [1, 2, 4]
    assert runner.gaussian_d0_for_half_gain(60) == pytest.approx(
        60 / np.sqrt(2 * np.log(2))
    )


def test_postprocess_preserves_raw_and_applies_absolute_minmax_and_otsu() -> None:
    raw_response = np.array([[-4.0, 0.0], [2.0, 4.0]])
    original = raw_response.copy()

    result = runner.postprocess_response(raw_response)
    expected_normalized = np.array([[255, 0], [128, 255]], dtype=np.uint8)
    threshold, expected_edges = cv2.threshold(
        expected_normalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )

    np.testing.assert_array_equal(result.raw_response, original)
    np.testing.assert_array_equal(result.absolute_response, [[4, 0], [2, 4]])
    np.testing.assert_array_equal(result.normalized_response, expected_normalized)
    np.testing.assert_array_equal(result.edge_map, expected_edges)
    assert result.otsu_threshold == threshold
    assert result.edge_density_percent == pytest.approx(
        np.count_nonzero(expected_edges) * 100 / expected_edges.size
    )
    np.testing.assert_array_equal(raw_response, original)


def test_postprocess_constant_response_returns_zero_edge_map() -> None:
    result = runner.postprocess_response(np.full((3, 5), -7.0))

    assert np.all(result.normalized_response == 0)
    assert np.all(result.edge_map == 0)
    assert result.otsu_threshold == 0
    assert result.edge_density_percent == 0


def test_metrics_use_raw_response_statistics_and_binary_edge_density() -> None:
    raw_response = np.array([[-3.0, -1.0], [1.0, 3.0]])
    processed = runner.postprocess_response(raw_response)
    config = runner.ExperimentConfig("baseline", "gaussian", 60, 50.97, None)

    metrics = runner.calculate_run_metrics(
        "image.jpg", "clear_edges", config, processed, 0.125
    )

    assert metrics["raw_response_min"] == -3
    assert metrics["raw_response_max"] == 3
    assert metrics["mean_absolute_raw_response"] == 2
    assert metrics["raw_response_standard_deviation"] == pytest.approx(np.sqrt(5))
    assert metrics["edge_density_percent"] == pytest.approx(
        np.count_nonzero(processed.edge_map) * 25
    )
    assert metrics["processing_time_seconds"] == 0.125


def test_runner_writes_csvs_and_uses_same_preprocessed_image_for_both_algorithms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_dir = tmp_path / "dataset"
    _create_dataset(dataset_dir)
    prepared_by_path: dict[Path, np.ndarray] = {}
    preprocess_calls: Counter[Path] = Counter()
    inputs_by_algorithm: dict[str, list[np.ndarray]] = {
        "gaussian": [],
        "butterworth": [],
    }

    def fake_preprocess(path: str | Path, **kwargs: object) -> np.ndarray:
        image_path = Path(path)
        preprocess_calls[image_path] += 1
        assert kwargs["resize"] is True
        assert kwargs["grayscale"] is True
        assert kwargs["target_size"] == (512, 512)
        image = np.arange(35, dtype=np.uint8).reshape(5, 7) + preprocess_calls[
            image_path
        ]
        prepared_by_path[image_path] = image
        return image

    def fake_process(algorithm: str):
        def process(image: np.ndarray, *parameters: float):
            assert len(parameters) in (1, 2)
            inputs_by_algorithm[algorithm].append(image)
            response = image.astype(np.float64) - float(image.mean())
            return {"result_image": response}

        return process

    monkeypatch.setattr(runner, "preprocess_image", fake_preprocess)
    monkeypatch.setattr(runner, "process_gaussian", fake_process("gaussian"))
    monkeypatch.setattr(runner, "process_butterworth", fake_process("butterworth"))

    report = runner.run_all_experiments(dataset_dir, tmp_path / "results" / "experiments")

    assert report.image_count == 36
    assert report.run_count == 468
    assert set(preprocess_calls.values()) == {1}
    expected_image_ids = {id(image) for image in prepared_by_path.values()}
    for algorithm_inputs in inputs_by_algorithm.values():
        assert {id(image) for image in algorithm_inputs} == expected_image_ids
    assert len(inputs_by_algorithm["gaussian"]) == 36 * 5
    assert len(inputs_by_algorithm["butterworth"]) == 36 * 8

    with report.results_csv.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 468
    assert set(rows[0]) == set(runner.METRIC_FIELDS)
    assert Counter(row["experiment"] for row in rows) == {
        "baseline": 72,
        "cutoff_sweep": 288,
        "order_sweep": 108,
    }
    with report.summary_csv.open(newline="", encoding="utf-8") as csv_file:
        summary_rows = list(csv.DictReader(csv_file))
    assert len(summary_rows) == 78
    assert len(report.comparison_images) == 18

    baseline = cv2.imread(
        str(report.results_csv.parent / "baseline" / "clear_edges_comparison.png"),
        cv2.IMREAD_UNCHANGED,
    )
    cutoff_sheet = cv2.imread(
        str(
            report.results_csv.parent
            / "cutoff_sweep"
            / "clear_edges_comparison.png"
        ),
        cv2.IMREAD_UNCHANGED,
    )
    order_sheet = cv2.imread(
        str(report.results_csv.parent / "order_sweep" / "clear_edges_comparison.png"),
        cv2.IMREAD_UNCHANGED,
    )
    assert baseline.shape == (352, 960, 3)
    assert cutoff_sheet.shape == (1056, 960, 3)
    assert order_sheet.shape == (704, 640, 3)


def test_unreadable_image_fails_before_creating_experiment_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_dir = tmp_path / "dataset"
    paths = _create_dataset(dataset_dir)
    output_dir = tmp_path / "results" / "experiments"
    bad_path = paths[0]

    def fail_on_bad_image(path: str | Path, **_kwargs: object) -> np.ndarray:
        assert _kwargs["resize"] is True
        assert _kwargs["grayscale"] is True
        if Path(path) == bad_path:
            raise OSError(f"could not read or decode image: {bad_path}")
        return np.zeros((5, 7), dtype=np.uint8)

    monkeypatch.setattr(runner, "preprocess_image", fail_on_bad_image)

    with pytest.raises(OSError, match="could not read or decode"):
        runner.run_all_experiments(dataset_dir, output_dir)
    assert not output_dir.exists()


def test_experiment_runner_records_and_groups_preprocessing_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_preprocessing_config(True, "gamma", {"gamma": 2.0})
    plan = (runner.ExperimentConfig("baseline", "gaussian", 60, 50.97, None),)
    images = tuple(
        runner.DatasetImage(
            tmp_path / category / "representative.png",
            category,
            np.tile(np.arange(12, dtype=np.uint8), (8, 1)) + index,
        )
        for index, category in enumerate(runner.CATEGORIES)
    )
    monkeypatch.setattr(runner, "build_experiment_plan", lambda: plan)
    monkeypatch.setattr(runner, "load_preprocessed_dataset", lambda _path: images)
    monkeypatch.setattr(
        runner,
        "process_gaussian",
        lambda image, _d0: {"result_image": image.astype(np.float64)},
    )

    report = runner.run_all_experiments(
        output_dir=tmp_path / "output",
        preprocessing_configs=(PreprocessingConfig(), config),
    )

    assert report.image_count == 6
    assert report.run_count == 12
    assert len(report.comparison_images) == 36
    with report.results_csv.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 12
    assert Counter(row["preprocessing_enabled"] for row in rows) == {
        "False": 6,
        "True": 6,
    }
    on_row = next(row for row in rows if row["preprocessing_enabled"] == "True")
    assert on_row["preprocessing_method"] == "gamma"
    assert on_row["preprocessing_parameters"] == '{"gamma":2.0}'
    with report.summary_csv.open(newline="", encoding="utf-8") as csv_file:
        summaries = list(csv.DictReader(csv_file))
    assert len(summaries) == 12
    assert {row["preprocessing_enabled"] for row in summaries} == {
        "False",
        "True",
    }
    assert any("without_preprocessing" in path.parts for path in report.comparison_images)
    assert any("with_preprocessing" in path.parts for path in report.comparison_images)


def test_automatic_dataset_experiments_record_per_image_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = runner.ExperimentConfig(
        "baseline",
        "gaussian",
        60,
        runner.gaussian_d0_for_half_gain(60),
        None,
    )
    images = tuple(
        runner.DatasetImage(
            tmp_path / category / "dark.png",
            category,
            np.full((16, 16), 45, dtype=np.uint8),
            np.full((32, 32), 45, dtype=np.uint8),
        )
        for category in runner.CATEGORIES
    )
    monkeypatch.setattr(runner, "build_experiment_plan", lambda: (config,))
    monkeypatch.setattr(runner, "load_preprocessed_dataset", lambda _path: images)
    monkeypatch.setattr(
        runner,
        "process_gaussian",
        lambda image, _d0: {"result_image": image.astype(np.float64)},
    )

    report = runner.run_all_experiments(
        output_dir=tmp_path / "automatic-output",
        preprocessing_mode="automatic",
    )

    assert report.run_count == 12
    with report.results_csv.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert Counter(row["preprocessing_mode"] for row in rows) == {
        "off": 6,
        "automatic": 6,
    }
    automatic_rows = [row for row in rows if row["preprocessing_mode"] == "automatic"]
    assert all(row["preprocessing_method"] == "gamma" for row in automatic_rows)
    assert all(
        row["preprocessing_recommended_method"] == "gamma"
        for row in automatic_rows
    )
    assert all(
        row["preprocessing_parameters"] == '{"gamma":0.7}'
        for row in automatic_rows
    )
    assert all("underexposed" in row["preprocessing_detected_conditions"] for row in automatic_rows)
    assert any("automatic" in path.parts for path in report.comparison_images)
