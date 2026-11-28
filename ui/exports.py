"""PNG and CSV export helpers for actual processing results."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image

from ui.processing import ImageProcessingResult

CSV_FIELDS: Final = (
    "input_image_filename",
    "algorithm",
    "cutoff_radius_R",
    "actual_D0",
    "butterworth_order_n",
    "processing_time_seconds",
    "edge_density_percent",
    "mean_absolute_response",
    "response_standard_deviation",
    "otsu_threshold",
)


def _safe_stem(filename: str) -> str:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("image filename must not be empty")
    stem = Path(filename).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return safe_stem or "image"


def _normalize_spectrum(spectrum: np.ndarray) -> np.ndarray:
    if not isinstance(spectrum, np.ndarray):
        raise TypeError("spectrum must be a NumPy array")
    if spectrum.ndim != 2 or spectrum.size == 0:
        raise ValueError("spectrum must be a non-empty 2D array")
    if not np.issubdtype(spectrum.dtype, np.number) or np.issubdtype(
        spectrum.dtype, np.complexfloating
    ):
        raise TypeError("spectrum must contain real numeric values")
    if not np.all(np.isfinite(spectrum)):
        raise ValueError("spectrum must contain only finite values")

    minimum = float(spectrum.min())
    value_range = float(spectrum.max()) - minimum
    if value_range == 0:
        return np.zeros(spectrum.shape, dtype=np.uint8)
    return np.rint((spectrum - minimum) * (255.0 / value_range)).clip(
        0, 255
    ).astype(np.uint8)


def _image_outputs(
    result: ImageProcessingResult,
    image_filename: str,
) -> dict[str, np.ndarray]:
    stem = _safe_stem(image_filename)
    outputs: dict[str, np.ndarray] = {}
    for algorithm_result in result.algorithm_results:
        prefix = f"{stem}_{algorithm_result.algorithm.lower()}"
        outputs[f"{prefix}_original_grayscale.png"] = result.grayscale_image
        outputs[f"{prefix}_fourier_magnitude_spectrum.png"] = _normalize_spectrum(
            result.magnitude_spectrum
        )
        outputs[f"{prefix}_filtered_frequency_spectrum.png"] = (
            algorithm_result.filtered_magnitude_spectrum
            if algorithm_result.filtered_magnitude_spectrum.dtype == np.uint8
            else _normalize_spectrum(algorithm_result.filtered_magnitude_spectrum)
        )
        outputs[f"{prefix}_high_pass_response.png"] = (
            algorithm_result.postprocessed.normalized_response
        )
        outputs[f"{prefix}_binary_edges.png"] = algorithm_result.postprocessed.edge_map
    return outputs


def save_processing_images(
    result: ImageProcessingResult,
    image_filename: str,
    output_directory: str | Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Write all actual result arrays as PNG images without implicit overwrites."""
    destination = Path(output_directory)
    if not destination.is_dir():
        raise NotADirectoryError(f"output directory does not exist: {destination}")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")

    outputs = _image_outputs(result, image_filename)
    paths = tuple(destination / name for name in outputs)
    existing = tuple(path for path in paths if path.exists())
    if existing and not overwrite:
        raise FileExistsError(
            "output files already exist: "
            + ", ".join(path.name for path in existing)
        )

    for path, pixels in zip(paths, outputs.values()):
        array = np.asarray(pixels)
        if array.dtype != np.uint8 or array.ndim != 2:
            raise ValueError(f"PNG output must be a 2D uint8 array: {path.name}")
        Image.fromarray(np.ascontiguousarray(array)).save(path, format="PNG")
    return paths


def export_processing_csv(
    result: ImageProcessingResult,
    image_filename: str,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write one UTF-8 CSV row per algorithm result."""
    if not isinstance(image_filename, str) or not image_filename.strip():
        raise ValueError("image filename must not be empty")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    destination = Path(output_path)
    if destination.suffix.lower() != ".csv":
        destination = destination.with_suffix(".csv")
    if not destination.parent.is_dir():
        raise NotADirectoryError(
            f"output directory does not exist: {destination.parent}"
        )
    if destination.exists() and not overwrite:
        raise FileExistsError(f"CSV file already exists: {destination.name}")

    rows = [
        {
            "input_image_filename": image_filename,
            "algorithm": algorithm_result.algorithm,
            "cutoff_radius_R": algorithm_result.radius,
            "actual_D0": algorithm_result.actual_D0,
            "butterworth_order_n": (
                ""
                if algorithm_result.order_n is None
                else algorithm_result.order_n
            ),
            "processing_time_seconds": algorithm_result.processing_time_seconds,
            "edge_density_percent": algorithm_result.edge_density_percent,
            "mean_absolute_response": algorithm_result.mean_absolute_response,
            "response_standard_deviation": (
                algorithm_result.response_standard_deviation
            ),
            "otsu_threshold": algorithm_result.postprocessed.otsu_threshold,
        }
        for algorithm_result in result.algorithm_results
    ]
    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return destination
