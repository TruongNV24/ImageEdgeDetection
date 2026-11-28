"""Reproducible Gaussian and Butterworth high-pass filter experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field, replace
from numbers import Real
from pathlib import Path
from time import perf_counter
from typing import Mapping, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from algorithms.butterworth import process_butterworth
from algorithms.gaussian import process_gaussian
from algorithms.preprocessing import (
    ImageAnalysis,
    PreprocessingConfig,
    PreprocessingMode,
    PreprocessingRecommendation,
    PreprocessingSelection,
    apply_preprocessing,
    normalize_preprocessing_config,
    preprocess_image,
    read_image,
    select_preprocessing,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "experiments"
CATEGORIES = (
    "clear_edges",
    "low_contrast",
    "low_light",
    "many_details",
    "noisy",
    "overexposed",
)
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_IMAGES_PER_CATEGORY = 6
CUTOFF_RADII = (30, 60, 90, 120)
BUTTERWORTH_ORDERS = (1, 2, 4)
MAIN_RADIUS = 60
MAIN_BUTTERWORTH_ORDER = 2
NORMALIZED_IMAGE_SIZE = (512, 512)
CONTACT_CELL_SIZE = 320
CONTACT_TITLE_HEIGHT = 32

METRIC_FIELDS = (
    "experiment",
    "image_filename",
    "category",
    "preprocessing_mode",
    "preprocessing_enabled",
    "preprocessing_method",
    "preprocessing_parameters",
    "preprocessing_recommended_method",
    "preprocessing_recommendation_explanation",
    "preprocessing_detected_conditions",
    "analysis_mean_brightness",
    "analysis_contrast_standard_deviation",
    "analysis_noise_estimate",
    "analysis_salt_pepper_percent",
    "analysis_edge_density_percent",
    "algorithm",
    "half_gain_radius_R",
    "actual_D0",
    "butterworth_order_n",
    "processing_time_seconds",
    "raw_response_min",
    "raw_response_max",
    "mean_absolute_raw_response",
    "raw_response_standard_deviation",
    "otsu_threshold",
    "edge_density_percent",
)
SUMMARY_GROUP_FIELDS = (
    "experiment",
    "category",
    "preprocessing_mode",
    "preprocessing_enabled",
    "preprocessing_method",
    "preprocessing_parameters",
    "preprocessing_recommended_method",
    "algorithm",
    "half_gain_radius_R",
    "actual_D0",
    "butterworth_order_n",
)
SUMMARY_METRIC_FIELDS = (
    "processing_time_seconds",
    "raw_response_min",
    "raw_response_max",
    "mean_absolute_raw_response",
    "raw_response_standard_deviation",
    "otsu_threshold",
    "edge_density_percent",
)
SUMMARY_FIELDS = SUMMARY_GROUP_FIELDS + ("run_count",) + tuple(
    f"mean_{field}" for field in SUMMARY_METRIC_FIELDS
)


@dataclass(frozen=True)
class DatasetImage:
    path: Path
    category: str
    image: NDArray[np.uint8]
    source_grayscale: NDArray[np.uint8] | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: str
    algorithm: str
    half_gain_radius_R: int
    actual_D0: float
    butterworth_order_n: int | None
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    preprocessing_mode: PreprocessingMode = "off"
    preprocessing_analysis: ImageAnalysis | None = None
    preprocessing_recommendation: PreprocessingRecommendation | None = None


@dataclass(frozen=True)
class PostProcessedResponse:
    raw_response: NDArray[np.floating]
    absolute_response: NDArray[np.floating]
    normalized_response: NDArray[np.uint8]
    edge_map: NDArray[np.uint8]
    otsu_threshold: float
    edge_density_percent: float


@dataclass(frozen=True)
class ExperimentRun:
    config: ExperimentConfig
    metrics: dict[str, str | float | int | None]
    postprocessed: PostProcessedResponse


@dataclass(frozen=True)
class ExperimentReport:
    image_count: int
    run_count: int
    results_csv: Path
    summary_csv: Path
    comparison_images: tuple[Path, ...]


def gaussian_d0_for_half_gain(radius: float) -> float:
    """Convert a common half-gain radius to the Gaussian filter's D0."""
    if isinstance(radius, bool) or not isinstance(radius, Real):
        raise TypeError("radius must be a real number")
    value = float(radius)
    if not math.isfinite(value):
        raise ValueError("radius must be finite")
    if value <= 0:
        raise ValueError("radius must be greater than zero")
    return value / math.sqrt(2.0 * math.log(2.0))


def build_experiment_plan() -> tuple[ExperimentConfig, ...]:
    """Build the baseline, cutoff sweep, and Butterworth order sweep runs."""
    configs: list[ExperimentConfig] = []
    gaussian_baseline_d0 = gaussian_d0_for_half_gain(MAIN_RADIUS)
    configs.extend(
        (
            ExperimentConfig(
                "baseline", "gaussian", MAIN_RADIUS, gaussian_baseline_d0, None
            ),
            ExperimentConfig(
                "baseline",
                "butterworth",
                MAIN_RADIUS,
                float(MAIN_RADIUS),
                MAIN_BUTTERWORTH_ORDER,
            ),
        )
    )

    for radius in CUTOFF_RADII:
        configs.extend(
            (
                ExperimentConfig(
                    "cutoff_sweep",
                    "gaussian",
                    radius,
                    gaussian_d0_for_half_gain(radius),
                    None,
                ),
                ExperimentConfig(
                    "cutoff_sweep",
                    "butterworth",
                    radius,
                    float(radius),
                    MAIN_BUTTERWORTH_ORDER,
                ),
            )
        )

    configs.extend(
        ExperimentConfig(
            "order_sweep",
            "butterworth",
            MAIN_RADIUS,
            float(MAIN_RADIUS),
            order,
        )
        for order in BUTTERWORTH_ORDERS
    )
    return tuple(configs)


def discover_dataset_images(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
) -> tuple[Path, ...]:
    """Discover the expected six categories with six supported images each."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory does not exist: {root}")

    actual_categories = {
        child.name for child in root.iterdir() if child.is_dir()
    }
    expected_categories = set(CATEGORIES)
    missing = expected_categories - actual_categories
    unexpected = actual_categories - expected_categories
    if missing or unexpected:
        raise ValueError(
            f"dataset categories do not match the expected set; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )

    images: list[Path] = []
    for category in CATEGORIES:
        category_dir = root / category
        category_images = sorted(
            (
                path
                for path in category_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )
        if len(category_images) != EXPECTED_IMAGES_PER_CATEGORY:
            raise ValueError(
                f"{category_dir} must contain exactly "
                f"{EXPECTED_IMAGES_PER_CATEGORY} supported images; "
                f"found {len(category_images)}"
            )
        images.extend(category_images)

    if len(images) != len(CATEGORIES) * EXPECTED_IMAGES_PER_CATEGORY:
        raise ValueError(f"expected 36 dataset images; found {len(images)}")
    return tuple(images)


def load_preprocessed_dataset(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
) -> tuple[DatasetImage, ...]:
    """Preprocess each discovered image once, failing explicitly on bad inputs."""
    prepared_images: list[DatasetImage] = []
    expected_shape: tuple[int, int] | None = None
    for path in discover_dataset_images(dataset_dir):
        source_grayscale = read_image(path, grayscale=True)
        image = preprocess_image(
            path,
            resize=True,
            target_size=NORMALIZED_IMAGE_SIZE,
            interpolation=cv2.INTER_AREA,
            grayscale=True,
        )
        if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
            raise ValueError(
                f"preprocessing must return a non-empty 2D uint8 image: {path}"
            )
        if expected_shape is None:
            expected_shape = image.shape
        elif image.shape != expected_shape:
            raise ValueError(
                f"preprocessed image shape {image.shape} does not match "
                f"{expected_shape}: {path}"
            )
        prepared_images.append(
            DatasetImage(path, path.parent.name, image, source_grayscale)
        )
    return tuple(prepared_images)


def postprocess_response(raw_response: np.ndarray) -> PostProcessedResponse:
    """Keep the signed response and produce a normalized Otsu edge map."""
    if not isinstance(raw_response, np.ndarray):
        raise TypeError("raw_response must be a NumPy array")
    if raw_response.size == 0:
        raise ValueError("raw_response must not be empty")
    if raw_response.ndim != 2:
        raise ValueError("raw_response must be a 2D array")
    if not np.issubdtype(raw_response.dtype, np.number) or np.issubdtype(
        raw_response.dtype, np.complexfloating
    ):
        raise TypeError("raw_response must contain real numeric values")
    if not np.all(np.isfinite(raw_response)):
        raise ValueError("raw_response must not contain NaN or Inf values")

    absolute_response = np.abs(raw_response)
    minimum = float(absolute_response.min())
    response_range = float(absolute_response.max()) - minimum
    if response_range == 0:
        normalized_response = np.zeros(raw_response.shape, dtype=np.uint8)
    else:
        normalized_float = (
            (absolute_response - minimum) / response_range * 255.0
        )
        normalized_response = np.rint(normalized_float).clip(0, 255).astype(
            np.uint8
        )

    threshold, edge_map = cv2.threshold(
        normalized_response,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    edge_density_percent = float(np.count_nonzero(edge_map) * 100.0 / edge_map.size)
    return PostProcessedResponse(
        raw_response=raw_response,
        absolute_response=absolute_response,
        normalized_response=normalized_response,
        edge_map=edge_map,
        otsu_threshold=float(threshold),
        edge_density_percent=edge_density_percent,
    )


def calculate_run_metrics(
    image_filename: str,
    category: str,
    config: ExperimentConfig,
    postprocessed: PostProcessedResponse,
    processing_time_seconds: float,
) -> dict[str, str | float | int | None]:
    """Calculate raw-response metrics and binary-map edge density."""
    if not math.isfinite(processing_time_seconds) or processing_time_seconds < 0:
        raise ValueError("processing_time_seconds must be finite and non-negative")
    raw_response = postprocessed.raw_response
    analysis = config.preprocessing_analysis
    recommendation = config.preprocessing_recommendation
    return {
        "experiment": config.experiment,
        "image_filename": image_filename,
        "category": category,
        "preprocessing_mode": config.preprocessing_mode,
        "preprocessing_enabled": config.preprocessing.enabled,
        "preprocessing_method": config.preprocessing.method,
        "preprocessing_parameters": json.dumps(
            dict(config.preprocessing.parameters),
            sort_keys=True,
            separators=(",", ":"),
        ),
        "preprocessing_recommended_method": (
            "" if recommendation is None else recommendation.method
        ),
        "preprocessing_recommendation_explanation": (
            "" if recommendation is None else recommendation.explanation
        ),
        "preprocessing_detected_conditions": (
            ""
            if analysis is None
            else json.dumps(
                analysis.conditions,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        ),
        "analysis_mean_brightness": (
            "" if analysis is None else analysis.mean_brightness
        ),
        "analysis_contrast_standard_deviation": (
            "" if analysis is None else analysis.contrast_standard_deviation
        ),
        "analysis_noise_estimate": (
            "" if analysis is None else analysis.noise_estimate
        ),
        "analysis_salt_pepper_percent": (
            "" if analysis is None else analysis.salt_pepper_percent
        ),
        "analysis_edge_density_percent": (
            "" if analysis is None else analysis.edge_density_percent
        ),
        "algorithm": config.algorithm,
        "half_gain_radius_R": config.half_gain_radius_R,
        "actual_D0": config.actual_D0,
        "butterworth_order_n": config.butterworth_order_n,
        "processing_time_seconds": float(processing_time_seconds),
        "raw_response_min": float(raw_response.min()),
        "raw_response_max": float(raw_response.max()),
        "mean_absolute_raw_response": float(np.mean(np.abs(raw_response))),
        "raw_response_standard_deviation": float(np.std(raw_response)),
        "otsu_threshold": postprocessed.otsu_threshold,
        "edge_density_percent": postprocessed.edge_density_percent,
    }


def run_image_experiments(
    dataset_image: DatasetImage,
    configs: Sequence[ExperimentConfig] | None = None,
) -> tuple[ExperimentRun, ...]:
    """Run each configuration on the same already-preprocessed image array."""
    plan = build_experiment_plan() if configs is None else tuple(configs)
    runs: list[ExperimentRun] = []
    prepared_by_preprocessing: dict[PreprocessingConfig, np.ndarray] = {}
    source_grayscale = (
        dataset_image.image
        if dataset_image.source_grayscale is None
        else dataset_image.source_grayscale
    )
    selections: dict[
        tuple[PreprocessingMode, PreprocessingConfig], PreprocessingSelection
    ] = {}
    for original_config in plan:
        requested_config = normalize_preprocessing_config(original_config.preprocessing)
        mode = original_config.preprocessing_mode
        if mode == "off" and requested_config.enabled:
            mode = "manual"
        selection_key = (mode, requested_config)
        if selection_key not in selections:
            if (
                original_config.preprocessing_analysis is not None
                and original_config.preprocessing_recommendation is not None
            ):
                selections[selection_key] = PreprocessingSelection(
                    mode,
                    original_config.preprocessing_analysis,
                    original_config.preprocessing_recommendation,
                    requested_config,
                )
            else:
                selections[selection_key] = select_preprocessing(
                    source_grayscale,
                    mode,
                    requested_config,
                )
        selection = selections[selection_key]
        config = replace(
            original_config,
            preprocessing=selection.applied_config,
            preprocessing_mode=selection.mode,
            preprocessing_analysis=selection.analysis,
            preprocessing_recommendation=selection.recommendation,
        )
        if config.preprocessing not in prepared_by_preprocessing:
            prepared_by_preprocessing[config.preprocessing] = (
                dataset_image.image
                if not config.preprocessing.enabled
                else apply_preprocessing(
                    dataset_image.image,
                    config.preprocessing,
                )
            )
        image = prepared_by_preprocessing[config.preprocessing]
        started = perf_counter()
        if config.algorithm == "gaussian":
            result = process_gaussian(image, config.actual_D0)
        elif config.algorithm == "butterworth":
            if config.butterworth_order_n is None:
                raise ValueError("Butterworth runs require an order n")
            result = process_butterworth(
                image,
                config.actual_D0,
                config.butterworth_order_n,
            )
        else:
            raise ValueError(f"unsupported algorithm: {config.algorithm}")
        if "result_image" not in result:
            raise ValueError(f"{config.algorithm} result is missing result_image")
        raw_response = result["result_image"]
        if raw_response.shape != image.shape:
            raise ValueError(
                f"{config.algorithm} response shape {raw_response.shape} does not "
                f"match input shape {image.shape}: {dataset_image.path}"
            )
        postprocessed = postprocess_response(raw_response)
        processing_time_seconds = perf_counter() - started
        metrics = calculate_run_metrics(
            dataset_image.path.name,
            dataset_image.category,
            config,
            postprocessed,
            processing_time_seconds,
        )
        runs.append(ExperimentRun(config, metrics, postprocessed))
    return tuple(runs)


def _write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _summarize_by_category(
    metrics: Sequence[Mapping[str, str | float | int | None]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[Mapping[str, str | float | int | None]]] = {}
    for row in metrics:
        key = tuple(row[field] for field in SUMMARY_GROUP_FIELDS)
        grouped.setdefault(key, []).append(row)

    summaries: list[dict[str, object]] = []
    for key, rows in grouped.items():
        summary: dict[str, object] = dict(zip(SUMMARY_GROUP_FIELDS, key))
        summary["run_count"] = len(rows)
        for field in SUMMARY_METRIC_FIELDS:
            summary[f"mean_{field}"] = float(
                np.mean([float(row[field]) for row in rows])
            )
        summaries.append(summary)
    return summaries


def _make_contact_panel(image: np.ndarray, title: str, *, is_edge_map: bool) -> np.ndarray:
    interpolation = cv2.INTER_NEAREST if is_edge_map else cv2.INTER_AREA
    resized = cv2.resize(
        image,
        (CONTACT_CELL_SIZE, CONTACT_CELL_SIZE),
        interpolation=interpolation,
    )
    panel_image = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    title_bar = np.full(
        (CONTACT_TITLE_HEIGHT, CONTACT_CELL_SIZE, 3), 255, dtype=np.uint8
    )
    cv2.putText(
        title_bar,
        title,
        (6, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return np.vstack((title_bar, panel_image))


def _config_title(config: ExperimentConfig) -> str:
    if config.algorithm == "gaussian":
        return (
            f"Gaussian R={config.half_gain_radius_R} "
            f"D0={config.actual_D0:.2f}"
        )
    return (
        f"Butterworth R={config.half_gain_radius_R} "
        f"n={config.butterworth_order_n}"
    )


def _preprocessing_slug(config: PreprocessingConfig) -> str:
    if not config.enabled:
        return "without_preprocessing"
    parameters = "_".join(
        f"{name}-{value:g}" if isinstance(value, float) else f"{name}-{value}"
        for name, value in config.parameters
    )
    return f"with_preprocessing/{config.method}_{parameters}"


def _selection_slug(mode: PreprocessingMode, config: PreprocessingConfig) -> str:
    if mode == "automatic":
        if not config.enabled:
            return "automatic/none"
        parameters = "_".join(
            f"{name}-{value:g}" if isinstance(value, float) else f"{name}-{value}"
            for name, value in config.parameters
        )
        return f"automatic/{config.method}_{parameters}"
    return _preprocessing_slug(config)


def _save_comparison_sheet(
    output_path: Path,
    original: np.ndarray,
    experiment: str,
    edge_maps: Mapping[ExperimentConfig, np.ndarray],
) -> None:
    if experiment == "baseline":
        ordered_configs = [
            config
            for config in edge_maps
            if config.experiment == "baseline"
        ]
    elif experiment == "cutoff_sweep":
        ordered_configs = sorted(
            (config for config in edge_maps if config.experiment == experiment),
            key=lambda config: (
                config.half_gain_radius_R,
                0 if config.algorithm == "gaussian" else 1,
            ),
        )
    elif experiment == "order_sweep":
        ordered_configs = sorted(
            (config for config in edge_maps if config.experiment == experiment),
            key=lambda config: config.butterworth_order_n or 0,
        )
    else:
        raise ValueError(f"unsupported experiment: {experiment}")

    panels = [_make_contact_panel(original, "Input grayscale", is_edge_map=False)]
    for config in ordered_configs:
        panels.append(
            _make_contact_panel(
                edge_maps[config],
                _config_title(config),
                is_edge_map=True,
            )
        )
    columns = 3 if experiment != "order_sweep" else 2
    rows = math.ceil(len(panels) / columns)
    sheet = np.full(
        (
            rows * (CONTACT_CELL_SIZE + CONTACT_TITLE_HEIGHT),
            columns * CONTACT_CELL_SIZE,
            3,
        ),
        255,
        dtype=np.uint8,
    )
    panel_height = CONTACT_CELL_SIZE + CONTACT_TITLE_HEIGHT
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        y = row * panel_height
        x = column * CONTACT_CELL_SIZE
        sheet[y : y + panel_height, x : x + CONTACT_CELL_SIZE] = panel
    if not cv2.imwrite(str(output_path), sheet):
        raise OSError(f"could not write comparison image: {output_path}")


def run_all_experiments(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    preprocessing_configs: Sequence[PreprocessingConfig] | None = None,
    *,
    preprocessing_mode: PreprocessingMode | None = None,
    manual_preprocessing: PreprocessingConfig | None = None,
) -> ExperimentReport:
    """Run the experiment plan for each requested preprocessing state."""
    prepared_images = load_preprocessed_dataset(dataset_dir)
    if preprocessing_mode is not None and preprocessing_configs is not None:
        raise ValueError(
            "specify preprocessing_mode or preprocessing_configs, not both"
        )

    if preprocessing_mode is not None:
        if preprocessing_mode not in ("off", "manual", "automatic"):
            raise ValueError(
                "preprocessing_mode must be 'off', 'manual', or 'automatic'"
            )
        if preprocessing_mode == "manual":
            manual_config = normalize_preprocessing_config(manual_preprocessing)
            if not manual_config.enabled:
                raise ValueError(
                    "manual_preprocessing must enable a preprocessing method"
                )
            state_specs: tuple[
                tuple[PreprocessingMode, PreprocessingConfig | None], ...
            ] = (("off", None), ("manual", manual_config))
        elif preprocessing_mode == "automatic":
            if manual_preprocessing is not None:
                raise ValueError(
                    "manual_preprocessing is only valid in manual mode"
                )
            state_specs = (("off", None), ("automatic", None))
        else:
            if manual_preprocessing is not None:
                raise ValueError(
                    "manual_preprocessing is only valid in manual mode"
                )
            state_specs = (("off", None),)
        detailed_preprocessing_paths = True
    elif preprocessing_configs is None:
        state_specs = (("off", None),)
        detailed_preprocessing_paths = False
    else:
        if not preprocessing_configs:
            raise ValueError("preprocessing_configs must contain at least one state")
        normalized_states = tuple(
            normalize_preprocessing_config(config)
            for config in preprocessing_configs
        )
        if len(set(normalized_states)) != len(normalized_states):
            raise ValueError("preprocessing_configs must not contain duplicates")
        state_specs = tuple(
            ("manual" if state.enabled else "off", state)
            for state in normalized_states
        )
        detailed_preprocessing_paths = True

    plan = build_experiment_plan()
    metrics: list[dict[str, str | float | int | None]] = []
    representatives: dict[
        tuple[PreprocessingMode, PreprocessingConfig, str],
        tuple[np.ndarray, dict[ExperimentConfig, np.ndarray]],
    ] = {}

    for dataset_image in prepared_images:
        source_grayscale = (
            dataset_image.image
            if dataset_image.source_grayscale is None
            else dataset_image.source_grayscale
        )
        for mode, requested_config in state_specs:
            selection = select_preprocessing(
                source_grayscale,
                mode,
                requested_config,
            )
            configured_plan = tuple(
                replace(
                    config,
                    preprocessing=selection.applied_config,
                    preprocessing_mode=selection.mode,
                    preprocessing_analysis=selection.analysis,
                    preprocessing_recommendation=selection.recommendation,
                )
                for config in plan
            )
            image_runs = run_image_experiments(dataset_image, configured_plan)
            metrics.extend(run.metrics for run in image_runs)
            key = (
                mode,
                selection.applied_config,
                dataset_image.category,
            )
            if key not in representatives:
                sheet_input = apply_preprocessing(
                    dataset_image.image,
                    selection.applied_config,
                )
                representatives[key] = (
                    sheet_input,
                    {
                        run.config: run.postprocessed.edge_map.copy()
                        for run in image_runs
                    },
                )

    expected_run_count = len(prepared_images) * len(plan) * len(state_specs)
    if len(metrics) != expected_run_count:
        raise RuntimeError(
            f"expected {expected_run_count} experiment runs; got {len(metrics)}"
        )

    destination = Path(output_dir)
    comparison_images: list[Path] = []
    for (mode, state, category), (original, edge_maps) in representatives.items():
        state_directory = (
            destination / _selection_slug(mode, state)
            if detailed_preprocessing_paths
            else destination
        )
        experiment_dirs = {
            name: state_directory / name
            for name in ("baseline", "cutoff_sweep", "order_sweep")
        }
        for directory in experiment_dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        for experiment, directory in experiment_dirs.items():
            path = directory / f"{category}_comparison.png"
            _save_comparison_sheet(path, original, experiment, edge_maps)
            comparison_images.append(path)

    results_csv = destination / "experiment_results.csv"
    summary_csv = destination / "summary_by_category.csv"
    _write_csv(results_csv, METRIC_FIELDS, metrics)
    _write_csv(summary_csv, SUMMARY_FIELDS, _summarize_by_category(metrics))
    return ExperimentReport(
        image_count=len(prepared_images),
        run_count=len(metrics),
        results_csv=results_csv,
        summary_csv=summary_csv,
        comparison_images=tuple(comparison_images),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="dataset root (defaults to the repository dataset directory)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="experiment output directory",
    )
    args = parser.parse_args()
    report = run_all_experiments(args.dataset, args.output)
    print(
        f"Processed {report.image_count} images in {report.run_count} runs. "
        f"Results: {report.results_csv}"
    )


if __name__ == "__main__":
    main()
