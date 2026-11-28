"""Image-processing integration for the desktop application."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Integral, Real
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from algorithms.butterworth import process_butterworth
from algorithms.fourier import (
    calculate_magnitude_spectrum,
    fourier_transform,
    shift_frequency,
)
from algorithms.gaussian import process_gaussian
from algorithms.preprocessing import (
    PreprocessingConfig,
    PreprocessingMode,
    PreprocessingSelection,
    apply_preprocessing,
    normalize_preprocessing_config,
    resize_with_padding,
    select_preprocessing,
    to_grayscale,
)
from run_experiments import (
    NORMALIZED_IMAGE_SIZE,
    ExperimentConfig,
    PostProcessedResponse,
    calculate_run_metrics,
    gaussian_d0_for_half_gain,
    postprocess_response,
)

AlgorithmMode = Literal["Gaussian", "Butterworth", "Compare"]
AlgorithmName = Literal["Gaussian", "Butterworth"]


@dataclass(frozen=True)
class AlgorithmProcessingResult:
    """Actual frequency-filter output and experiment-compatible statistics."""

    algorithm: AlgorithmName
    radius: float
    actual_D0: float
    order_n: int | None
    filter_response: np.ndarray
    filtered_spectrum: np.ndarray
    filtered_magnitude_spectrum: np.ndarray
    postprocessed: PostProcessedResponse
    processing_time_seconds: float
    edge_density_percent: float
    mean_absolute_response: float
    response_standard_deviation: float


@dataclass(frozen=True)
class ImageProcessingResult:
    """Shared preprocessed input and one or both algorithm results."""

    algorithm_mode: AlgorithmMode
    source_size: tuple[int, int]
    original_grayscale_image: np.ndarray
    preprocessed_grayscale_image: np.ndarray
    grayscale_image: np.ndarray
    magnitude_spectrum: np.ndarray
    algorithm_results: tuple[AlgorithmProcessingResult, ...]
    preprocessing_config: PreprocessingConfig
    preprocessing_selection: PreprocessingSelection


@dataclass(frozen=True)
class PreprocessingComparisonResult:
    """Same-image OFF/ON processing outputs with identical filter parameters."""

    without_preprocessing: ImageProcessingResult
    with_preprocessing: ImageProcessingResult
    preprocessing_config: PreprocessingConfig


def _validate_parameters(algorithm: str, radius: Real, order: int) -> float:
    if algorithm not in ("Gaussian", "Butterworth", "Compare"):
        raise ValueError("algorithm must be Gaussian, Butterworth, or Compare")
    if isinstance(radius, bool) or not isinstance(radius, Real):
        raise TypeError("R must be a real number")
    radius_value = float(radius)
    if not math.isfinite(radius_value) or not 1 <= radius_value <= 256:
        raise ValueError("R must be finite and between 1 and 256")
    if algorithm != "Gaussian":
        if isinstance(order, bool) or not isinstance(order, Integral):
            raise TypeError("n must be a positive integer")
        if not 1 <= order <= 10:
            raise ValueError("n must be between 1 and 10")
    return radius_value


def _preprocess_image(
    image: Image.Image,
) -> tuple[np.ndarray, tuple[int, int], np.ndarray]:
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Pillow Image")
    if image.width <= 0 or image.height <= 0:
        raise ValueError("image dimensions must be positive")

    source_size = (image.width, image.height)
    rgb_image = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    source_grayscale = to_grayscale(bgr_image)
    resized_image = resize_with_padding(
        bgr_image,
        target_size=NORMALIZED_IMAGE_SIZE,
        interpolation=cv2.INTER_AREA,
    )
    grayscale_image = to_grayscale(resized_image)
    return grayscale_image, source_size, source_grayscale


def prepare_image_details(
    image: Image.Image,
    preprocessing: PreprocessingConfig | None = None,
    *,
    preprocessing_mode: PreprocessingMode | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], PreprocessingSelection]:
    """Return grayscale previews and the analyzed, resolved preprocessing choice."""
    original_grayscale, source_size, source_grayscale = _preprocess_image(image)
    config = normalize_preprocessing_config(preprocessing)
    mode = preprocessing_mode or ("manual" if config.enabled else "off")
    selection = select_preprocessing(source_grayscale, mode, config)
    processed_grayscale = apply_preprocessing(
        original_grayscale,
        selection.applied_config,
    )
    return original_grayscale, processed_grayscale, source_size, selection


def prepare_image_preview(
    image: Image.Image,
    preprocessing: PreprocessingConfig | None = None,
    *,
    preprocessing_mode: PreprocessingMode | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], PreprocessingConfig]:
    """Backward-compatible preview API; the returned config is the applied choice."""
    original, processed, source_size, selection = prepare_image_details(
        image,
        preprocessing,
        preprocessing_mode=preprocessing_mode,
    )
    return original, processed, source_size, selection.applied_config


def _run_algorithm(
    algorithm: AlgorithmName,
    image: np.ndarray,
    radius: float,
    order: int,
    filename: str,
    category: str,
    preprocessing_config: PreprocessingConfig,
) -> AlgorithmProcessingResult:
    if algorithm == "Gaussian":
        actual_d0 = gaussian_d0_for_half_gain(radius)
        config = ExperimentConfig(
            "interactive",
            "gaussian",
            int(radius),
            actual_d0,
            None,
            preprocessing_config,
        )
    else:
        actual_d0 = radius
        config = ExperimentConfig(
            "interactive",
            "butterworth",
            int(radius),
            actual_d0,
            order,
            preprocessing_config,
        )

    started = perf_counter()
    if algorithm == "Gaussian":
        algorithm_result = process_gaussian(image, actual_d0)
        filter_response = algorithm_result["gaussian_mask"]
    else:
        algorithm_result = process_butterworth(image, actual_d0, order)
        filter_response = algorithm_result["butterworth_mask"]

    filtered_spectrum = algorithm_result["filtered_spectrum"]
    raw_response = algorithm_result["result_image"]
    if raw_response.shape != image.shape:
        raise ValueError(
            f"{algorithm} response shape {raw_response.shape} does not match "
            f"the preprocessed image shape {image.shape}"
        )
    postprocessed = postprocess_response(raw_response)
    elapsed = perf_counter() - started
    metrics = calculate_run_metrics(
        filename,
        category,
        config,
        postprocessed,
        elapsed,
    )
    return AlgorithmProcessingResult(
        algorithm=algorithm,
        radius=radius,
        actual_D0=actual_d0,
        order_n=order if algorithm == "Butterworth" else None,
        filter_response=filter_response,
        filtered_spectrum=filtered_spectrum,
        filtered_magnitude_spectrum=calculate_magnitude_spectrum(filtered_spectrum),
        postprocessed=postprocessed,
        processing_time_seconds=float(metrics["processing_time_seconds"]),
        edge_density_percent=float(metrics["edge_density_percent"]),
        mean_absolute_response=float(metrics["mean_absolute_raw_response"]),
        response_standard_deviation=float(
            metrics["raw_response_standard_deviation"]
        ),
    )


def _process_prepared_image(
    original_grayscale_image: np.ndarray,
    grayscale_image: np.ndarray,
    source_size: tuple[int, int],
    filename: str,
    category: str,
    algorithm: AlgorithmMode,
    radius: float,
    order: int,
    preprocessing_selection: PreprocessingSelection,
) -> ImageProcessingResult:
    preprocessing_config = preprocessing_selection.applied_config
    shifted_spectrum = shift_frequency(fourier_transform(grayscale_image))
    magnitude_spectrum = calculate_magnitude_spectrum(shifted_spectrum)

    names: tuple[AlgorithmName, ...]
    if algorithm == "Compare":
        names = ("Gaussian", "Butterworth")
    else:
        names = (algorithm,)

    results = tuple(
        _run_algorithm(
            name,
            grayscale_image,
            radius,
            int(order) if name == "Butterworth" else 2,
            filename,
            category,
            preprocessing_config,
        )
        for name in names
    )
    return ImageProcessingResult(
        algorithm_mode=algorithm,
        source_size=source_size,
        original_grayscale_image=original_grayscale_image,
        preprocessed_grayscale_image=grayscale_image,
        grayscale_image=grayscale_image,
        magnitude_spectrum=magnitude_spectrum,
        algorithm_results=results,
        preprocessing_config=preprocessing_config,
        preprocessing_selection=preprocessing_selection,
    )


def _validate_image_metadata(filename: str, category: str) -> None:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("filename must not be empty")
    if not isinstance(category, str) or not category.strip():
        raise ValueError("category must not be empty")


def process_image(
    image: Image.Image,
    filename: str,
    category: str,
    algorithm: AlgorithmMode,
    radius: Real,
    order: int = 2,
    preprocessing: PreprocessingConfig | None = None,
    *,
    preprocessing_mode: PreprocessingMode | None = None,
) -> ImageProcessingResult:
    """Process one Pillow image with the optional operation after mandatory preparation."""
    radius_value = _validate_parameters(algorithm, radius, order)
    _validate_image_metadata(filename, category)
    (
        original_grayscale_image,
        grayscale_image,
        source_size,
        preprocessing_selection,
    ) = prepare_image_details(
        image,
        preprocessing,
        preprocessing_mode=preprocessing_mode,
    )
    return _process_prepared_image(
        original_grayscale_image,
        grayscale_image,
        source_size,
        filename,
        category,
        algorithm,
        radius_value,
        order,
        preprocessing_selection,
    )


def compare_preprocessing(
    image: Image.Image,
    filename: str,
    category: str,
    algorithm: AlgorithmMode,
    radius: Real,
    order: int,
    preprocessing: PreprocessingConfig,
    *,
    preprocessing_mode: PreprocessingMode = "manual",
) -> PreprocessingComparisonResult:
    """Run OFF and ON against the same mandatory-prepared image and filter settings."""
    radius_value = _validate_parameters(algorithm, radius, order)
    _validate_image_metadata(filename, category)
    if preprocessing_mode == "off":
        raise ValueError("preprocessing comparison requires MANUAL or AUTOMATIC mode")
    if preprocessing_mode == "manual":
        preprocessing_config = normalize_preprocessing_config(preprocessing)
    else:
        preprocessing_config = PreprocessingConfig()
    if (
        preprocessing_mode == "manual"
        and (not preprocessing_config.enabled or preprocessing_config.method == "none")
    ):
        raise ValueError("preprocessing comparison requires an enabled method")

    original_grayscale_image, source_size, source_grayscale = _preprocess_image(image)
    selected = select_preprocessing(
        source_grayscale,
        preprocessing_mode,
        preprocessing_config,
    )
    if not selected.applied_config.enabled:
        raise ValueError(
            "automatic recommendation did not select a preprocessing method"
        )
    off_selection = replace(
        selected,
        mode="off",
        applied_config=PreprocessingConfig(),
    )
    unprocessed = original_grayscale_image
    processed = apply_preprocessing(original_grayscale_image, selected.applied_config)
    off_result = _process_prepared_image(
        original_grayscale_image,
        unprocessed,
        source_size,
        filename,
        category,
        algorithm,
        radius_value,
        order,
        off_selection,
    )
    on_result = _process_prepared_image(
        original_grayscale_image,
        processed,
        source_size,
        filename,
        category,
        algorithm,
        radius_value,
        order,
        selected,
    )
    return PreprocessingComparisonResult(
        without_preprocessing=off_result,
        with_preprocessing=on_result,
        preprocessing_config=selected.applied_config,
    )
