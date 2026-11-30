"""Image loading and spatial-domain preprocessing operations."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Literal, Mapping

import cv2
import numpy as np


_SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
_INTERPOLATION_METHODS = {
    cv2.INTER_NEAREST,
    cv2.INTER_LINEAR,
    cv2.INTER_CUBIC,
    cv2.INTER_AREA,
    cv2.INTER_LANCZOS4,
}
_PREPROCESSING_DEFAULTS: dict[str, dict[str, int | float]] = {
    "none": {},
    "median": {"kernel_size": 3},
    "gaussian": {"kernel_size": 5, "sigma": 0.0},
    "bilateral": {
        "diameter": 9,
        "sigma_color": 75.0,
        "sigma_space": 75.0,
    },
    "brightness_contrast": {"brightness": 0.0, "contrast": 1.0},
    "gamma": {"gamma": 1.0},
    "clahe": {"clip_limit": 2.0, "tile_grid_size": 8},
}


@dataclass(frozen=True)
class PreprocessingConfig:
    """One explicitly selected optional preprocessing operation."""

    enabled: bool = False
    method: str = "none"
    parameters: tuple[tuple[str, int | float], ...] = ()


PreprocessingMode = Literal["off", "manual", "automatic"]


@dataclass(frozen=True)
class ImageAnalysis:
    """Heuristic image measurements used to explain preprocessing choices."""

    mean_brightness: float
    contrast_standard_deviation: float
    noise_estimate: float
    salt_pepper_percent: float
    edge_density_percent: float
    conditions: tuple[str, ...]


@dataclass(frozen=True)
class PreprocessingRecommendation:
    """One conservative, rule-based preprocessing recommendation."""

    method: str
    parameters: tuple[tuple[str, int | float], ...]
    explanation: str


@dataclass(frozen=True)
class PreprocessingSelection:
    """Detected evidence, recommendation, mode, and actual applied operation."""

    mode: PreprocessingMode
    analysis: ImageAnalysis
    recommendation: PreprocessingRecommendation
    applied_config: PreprocessingConfig


def _validate_image(image: np.ndarray) -> np.ndarray:
    """Validate a supported OpenCV image without modifying it."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.dtype != np.uint8:
        raise TypeError("image must use uint8 pixel values")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in (1, 3, 4):
        return image
    raise ValueError("image must be grayscale or have 1, 3, or 4 channels")


def analyze_grayscale_image(image: np.ndarray) -> ImageAnalysis:
    """Measure brightness, contrast, impulse noise, noise level, and edge content."""
    source = _validate_image(image)
    if source.ndim != 2:
        raise ValueError("image analysis requires a 2D grayscale image")

    pixels = source.astype(np.float32)
    mean_brightness = float(np.mean(pixels))
    contrast = float(np.std(pixels))
    dark_percent = float(np.count_nonzero(source <= 40) * 100.0 / source.size)
    bright_percent = float(np.count_nonzero(source >= 220) * 100.0 / source.size)

    if min(source.shape) >= 3:
        local_median = cv2.medianBlur(source, 3)
        isolated_extremes = (
            ((source <= 2) & (local_median >= 40))
            | ((source >= 253) & (local_median <= 215))
        )
        salt_pepper_percent = float(
            np.count_nonzero(isolated_extremes) * 100.0 / source.size
        )

        laplacian = cv2.Laplacian(pixels, cv2.CV_32F, ksize=1)
        laplacian_median = float(np.median(laplacian))
        laplacian_mad = float(np.median(np.abs(laplacian - laplacian_median)))
        noise_estimate = laplacian_mad / (0.6745 * np.sqrt(20.0))

        gradient_x = cv2.Sobel(pixels, cv2.CV_32F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(pixels, cv2.CV_32F, 0, 1, ksize=3)
        gradient_magnitude = cv2.magnitude(gradient_x, gradient_y)
        edge_density_percent = float(
            np.count_nonzero(gradient_magnitude >= 160.0) * 100.0 / source.size
        )
    else:
        salt_pepper_percent = 0.0
        noise_estimate = 0.0
        edge_density_percent = 0.0

    underexposed = mean_brightness < 70.0 or (
        mean_brightness < 100.0 and dark_percent >= 35.0
    )
    overexposed = mean_brightness > 190.0 or (
        mean_brightness > 160.0 and bright_percent >= 35.0
    )
    low_contrast = contrast < 32.0 and not underexposed and not overexposed
    salt_pepper_noise = salt_pepper_percent >= 0.1
    noisy = noise_estimate >= 5.5
    edge_rich = edge_density_percent >= 8.0

    conditions = tuple(
        label
        for detected, label in (
            (underexposed, "underexposed"),
            (overexposed, "overexposed"),
            (low_contrast, "low contrast"),
            (noisy, "noise detected"),
            (salt_pepper_noise, "salt-and-pepper noise"),
            (edge_rich, "edge-rich content"),
        )
        if detected
    )
    if not conditions:
        conditions = ("no significant issue detected",)

    return ImageAnalysis(
        mean_brightness=mean_brightness,
        contrast_standard_deviation=contrast,
        noise_estimate=float(noise_estimate),
        salt_pepper_percent=salt_pepper_percent,
        edge_density_percent=edge_density_percent,
        conditions=conditions,
    )


def recommend_preprocessing(analysis: ImageAnalysis) -> PreprocessingRecommendation:
    """Choose one conservative method using explicit precedence for overlaps."""
    if not isinstance(analysis, ImageAnalysis):
        raise TypeError("analysis must be an ImageAnalysis")

    conditions = set(analysis.conditions)
    if "salt-and-pepper noise" in conditions:
        method = "median"
        parameters: dict[str, int | float] = {"kernel_size": 3}
        selected_conditions = {"salt-and-pepper noise"}
        explanation = (
            f"Isolated black/white impulses affect {analysis.salt_pepper_percent:.2f}% "
            "of pixels; a 3×3 median blur targets impulse noise."
        )
    elif "noise detected" in conditions:
        if "edge-rich content" in conditions:
            method = "bilateral"
            parameters = {
                "diameter": 9,
                "sigma_color": 75.0,
                "sigma_space": 75.0,
            }
            explanation = (
                f"The estimated noise level is {analysis.noise_estimate:.1f} intensity "
                "levels and edge content is substantial; bilateral filtering is "
                "chosen to balance denoising with edge preservation."
            )
            selected_conditions = {"noise detected", "edge-rich content"}
        else:
            method = "gaussian"
            parameters = {"kernel_size": 5, "sigma": 0.0}
            explanation = (
                f"The estimated noise level is {analysis.noise_estimate:.1f} intensity "
                "levels without strong edge content; a mild spatial Gaussian blur "
                "is recommended."
            )
            selected_conditions = {"noise detected"}
    elif "underexposed" in conditions:
        method = "gamma"
        parameters = {"gamma": 0.7}
        selected_conditions = {"underexposed"}
        explanation = (
            f"Mean brightness is {analysis.mean_brightness:.1f}/255; gamma 0.7 "
            "brightens shadows while retaining the existing intensity ordering."
        )
    elif "overexposed" in conditions:
        method = "brightness_contrast"
        parameters = {"brightness": -20.0, "contrast": 1.0}
        selected_conditions = {"overexposed"}
        explanation = (
            f"Mean brightness is {analysis.mean_brightness:.1f}/255; a modest "
            "negative brightness offset reduces highlight intensity."
        )
    elif "low contrast" in conditions:
        method = "clahe"
        parameters = {"clip_limit": 2.0, "tile_grid_size": 8}
        selected_conditions = {"low contrast"}
        explanation = (
            f"Grayscale standard deviation is {analysis.contrast_standard_deviation:.1f}; "
            "CLAHE is recommended to improve local contrast."
        )
    else:
        method = "none"
        parameters = {}
        selected_conditions = set()
        explanation = "No measured condition crossed the heuristic thresholds."

    deferred = conditions - selected_conditions - {
        "edge-rich content",
        "no significant issue detected",
    }
    if deferred:
        explanation += (
            " Other detected issues were left untreated to avoid stacking "
            "multiple preprocessing methods."
        )
    return PreprocessingRecommendation(
        method=method,
        parameters=tuple(sorted(parameters.items())),
        explanation=explanation,
    )


def select_preprocessing(
    image: np.ndarray,
    mode: PreprocessingMode,
    manual_config: PreprocessingConfig | None = None,
) -> PreprocessingSelection:
    """Resolve OFF, MANUAL, or AUTOMATIC without applying more than one method."""
    if mode not in ("off", "manual", "automatic"):
        raise ValueError("mode must be 'off', 'manual', or 'automatic'")

    analysis = analyze_grayscale_image(image)
    recommendation = recommend_preprocessing(analysis)
    if mode == "off":
        applied_config = PreprocessingConfig()
    elif mode == "manual":
        applied_config = normalize_preprocessing_config(manual_config)
    elif recommendation.method == "none":
        applied_config = PreprocessingConfig()
    else:
        applied_config = make_preprocessing_config(
            True,
            recommendation.method,
            dict(recommendation.parameters),
        )
    return PreprocessingSelection(
        mode=mode,
        analysis=analysis,
        recommendation=recommendation,
        applied_config=applied_config,
    )


def _validate_finite_number(value: Real, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return number


def _validate_kernel_size(kernel_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(kernel_size, Integral) and not isinstance(kernel_size, bool):
        kernel = (int(kernel_size), int(kernel_size))
    elif (
        isinstance(kernel_size, tuple)
        and len(kernel_size) == 2
        and all(isinstance(value, Integral) and not isinstance(value, bool) for value in kernel_size)
    ):
        kernel = (int(kernel_size[0]), int(kernel_size[1]))
    else:
        raise TypeError("kernel_size must be an integer or a pair of integers")

    if any(value < 1 or value % 2 == 0 for value in kernel):
        raise ValueError("kernel_size values must be positive odd integers")
    return kernel


def read_image(image_path: str | Path, grayscale: bool = False) -> np.ndarray:
    """Read a PNG, JPG, or JPEG image as BGR or as a single-channel grayscale image."""
    if not isinstance(image_path, (str, Path)):
        raise TypeError("image_path must be a string or pathlib.Path")
    if not str(image_path).strip():
        raise ValueError("image_path must not be empty")
    if not isinstance(grayscale, bool):
        raise TypeError("grayscale must be a bool")

    path = Path(image_path)
    if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
        raise ValueError("unsupported image format; use PNG, JPG, or JPEG")
    if not path.is_file():
        raise FileNotFoundError(f"image file does not exist: {path}")

    read_mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), read_mode)
    if image is None:
        raise OSError(f"could not read or decode image: {path}")
    return _validate_image(image).copy()


def rotate_image(image: np.ndarray, angle: int) -> np.ndarray:
    """Rotate an image clockwise by 90, 180, or 270 degrees."""
    source = _validate_image(image)
    if isinstance(angle, bool) or not isinstance(angle, Integral):
        raise TypeError("angle must be an integer")
    rotations = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if angle not in rotations:
        raise ValueError("angle must be 90, 180, or 270 degrees")
    return cv2.rotate(source, rotations[int(angle)])


def flip_image(image: np.ndarray, direction: str) -> np.ndarray:
    """Flip an image horizontally, vertically, or across both axes."""
    source = _validate_image(image)
    flip_codes = {"horizontal": 1, "vertical": 0, "both": -1}
    if not isinstance(direction, str):
        raise TypeError("direction must be a string")
    if direction not in flip_codes:
        raise ValueError("direction must be 'horizontal', 'vertical', or 'both'")
    return cv2.flip(source, flip_codes[direction])


def resize_with_padding(
    image: np.ndarray,
    target_size: tuple[int, int] = (512, 512),
    interpolation: int = cv2.INTER_AREA,
    pad_value: int | tuple[int, ...] = 0,
) -> np.ndarray:
    """Resize proportionally to fit (width, height), then center-pad to that size."""
    source = _validate_image(image)
    if (
        not isinstance(target_size, tuple)
        or len(target_size) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
            for value in target_size
        )
    ):
        raise ValueError("target_size must be a pair of positive integers (width, height)")
    if isinstance(interpolation, bool) or not isinstance(interpolation, Integral):
        raise TypeError("interpolation must be an OpenCV interpolation constant")
    if int(interpolation) not in _INTERPOLATION_METHODS:
        raise ValueError("unsupported interpolation method")

    channels = source.shape[2] if source.ndim == 3 else 1
    if isinstance(pad_value, Integral) and not isinstance(pad_value, bool):
        border_values = (int(pad_value),)
    elif (
        isinstance(pad_value, tuple)
        and len(pad_value) in (1, channels)
        and all(isinstance(value, Integral) and not isinstance(value, bool) for value in pad_value)
    ):
        border_values = tuple(int(value) for value in pad_value)
    else:
        raise TypeError("pad_value must be an integer or a channel-matched tuple of integers")
    if any(value < 0 or value > 255 for value in border_values):
        raise ValueError("pad_value values must be between 0 and 255")

    target_width, target_height = (int(value) for value in target_size)
    source_height, source_width = source.shape[:2]
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, min(target_width, round(source_width * scale)))
    resized_height = max(1, min(target_height, round(source_height * scale)))
    resized = cv2.resize(
        source,
        (resized_width, resized_height),
        interpolation=int(interpolation),
    )

    horizontal_padding = target_width - resized_width
    vertical_padding = target_height - resized_height
    left = horizontal_padding // 2
    right = horizontal_padding - left
    top = vertical_padding // 2
    bottom = vertical_padding - top
    return cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=border_values[0] if len(border_values) == 1 else border_values,
    )


def adjust_brightness(image: np.ndarray, offset: Real) -> np.ndarray:
    """Add an offset to pixel intensities, saturating the result to [0, 255]."""
    source = _validate_image(image)
    brightness_offset = _validate_finite_number(offset, "offset")
    adjusted = source.astype(np.float32) + brightness_offset
    return np.clip(np.rint(adjusted), 0, 255).astype(np.uint8)


def adjust_contrast(image: np.ndarray, factor: Real) -> np.ndarray:
    """Scale contrast around the midpoint intensity (127.5), clipping to [0, 255]."""
    source = _validate_image(image)
    contrast_factor = _validate_finite_number(factor, "factor", minimum=0)
    adjusted = (source.astype(np.float32) - 127.5) * contrast_factor + 127.5
    return np.clip(np.rint(adjusted), 0, 255).astype(np.uint8)


def gamma_correction(image: np.ndarray, gamma: Real) -> np.ndarray:
    """Apply a positive gamma curve through a uint8 lookup table."""
    source = _validate_image(image)
    gamma_value = _validate_finite_number(gamma, "gamma", minimum=0)
    if gamma_value == 0:
        raise ValueError("gamma must be greater than zero")
    levels = np.arange(256, dtype=np.float64) / 255.0
    lookup = np.rint(np.power(levels, gamma_value) * 255.0).astype(np.uint8)
    return cv2.LUT(source, lookup)


def clahe_equalization(
    image: np.ndarray,
    clip_limit: Real = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local grayscale contrast using CLAHE."""
    source = _validate_image(image)
    if source.ndim != 2:
        raise ValueError("CLAHE requires a 2D grayscale image")
    clip_value = _validate_finite_number(clip_limit, "clip_limit", minimum=0)
    if clip_value == 0:
        raise ValueError("clip_limit must be greater than zero")
    if (
        not isinstance(tile_grid_size, tuple)
        or len(tile_grid_size) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
            for value in tile_grid_size
        )
    ):
        raise ValueError("tile_grid_size must be a pair of positive integers")
    clahe = cv2.createCLAHE(
        clipLimit=clip_value,
        tileGridSize=tuple(int(value) for value in tile_grid_size),
    )
    return clahe.apply(source)


def make_preprocessing_config(
    enabled: bool,
    method: str,
    parameters: Mapping[str, object] | None = None,
) -> PreprocessingConfig:
    """Validate and normalize one method configuration with explicit defaults."""
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a bool")
    if not isinstance(method, str) or method not in _PREPROCESSING_DEFAULTS:
        raise ValueError(
            "method must be one of: " + ", ".join(_PREPROCESSING_DEFAULTS)
        )
    if parameters is not None and not isinstance(parameters, Mapping):
        raise TypeError("parameters must be a mapping or None")
    supplied = dict(parameters or {})
    defaults = _PREPROCESSING_DEFAULTS[method]
    unknown = set(supplied) - set(defaults)
    if unknown:
        raise ValueError(
            f"unsupported parameters for {method}: {', '.join(sorted(unknown))}"
        )
    if not enabled or method == "none":
        return PreprocessingConfig()

    effective = dict(defaults)
    effective.update(supplied)
    for name, value in tuple(effective.items()):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be numeric")
        try:
            numeric_value = float(value)
        except OverflowError as error:
            raise ValueError(f"{name} must be finite") from error
        if not np.isfinite(numeric_value):
            raise ValueError(f"{name} must be finite")
        if isinstance(defaults[name], int):
            if not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer")
            effective[name] = int(value)
        else:
            effective[name] = numeric_value
    if method in ("median", "gaussian") and (
        effective["kernel_size"] < 1 or effective["kernel_size"] % 2 == 0
    ):
        raise ValueError("kernel_size must be a positive odd integer")
    if method == "gaussian" and effective["sigma"] < 0:
        raise ValueError("sigma must be at least zero")
    if method == "bilateral":
        if effective["diameter"] < 1:
            raise ValueError("diameter must be a positive integer")
        if effective["sigma_color"] <= 0 or effective["sigma_space"] <= 0:
            raise ValueError("bilateral sigma values must be greater than zero")
    if method == "brightness_contrast" and effective["contrast"] < 0:
        raise ValueError("contrast must be at least zero")
    if method == "gamma" and effective["gamma"] <= 0:
        raise ValueError("gamma must be greater than zero")
    if method == "clahe":
        if effective["clip_limit"] <= 0:
            raise ValueError("clip_limit must be greater than zero")
        if effective["tile_grid_size"] <= 0:
            raise ValueError("tile_grid_size must be a positive integer")
    return PreprocessingConfig(
        enabled=True,
        method=method,
        parameters=tuple(sorted(effective.items())),
    )


def normalize_preprocessing_config(
    config: PreprocessingConfig | None,
) -> PreprocessingConfig:
    if config is None:
        return PreprocessingConfig()
    if not isinstance(config, PreprocessingConfig):
        raise TypeError("config must be a PreprocessingConfig or None")
    return make_preprocessing_config(
        config.enabled,
        config.method,
        dict(config.parameters),
    )


def apply_preprocessing(
    image: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> np.ndarray:
    """Apply the one configured optional operation without changing its input."""
    source = _validate_image(image)
    normalized = normalize_preprocessing_config(config)
    if not normalized.enabled or normalized.method == "none":
        return source.copy()

    parameters = dict(normalized.parameters)
    if normalized.method == "median":
        return median_filter(source, int(parameters["kernel_size"]))
    if normalized.method == "gaussian":
        sigma = float(parameters["sigma"])
        return gaussian_blur(
            source,
            int(parameters["kernel_size"]),
            sigma_x=sigma,
            sigma_y=sigma,
        )
    if normalized.method == "bilateral":
        return bilateral_filter(
            source,
            diameter=int(parameters["diameter"]),
            sigma_color=float(parameters["sigma_color"]),
            sigma_space=float(parameters["sigma_space"]),
        )
    if normalized.method == "brightness_contrast":
        brightened = adjust_brightness(source, float(parameters["brightness"]))
        return adjust_contrast(brightened, float(parameters["contrast"]))
    if normalized.method == "gamma":
        return gamma_correction(source, float(parameters["gamma"]))
    if normalized.method == "clahe":
        grid_size = int(parameters["tile_grid_size"])
        return clahe_equalization(
            source,
            clip_limit=float(parameters["clip_limit"]),
            tile_grid_size=(grid_size, grid_size),
        )
    raise ValueError(f"unsupported preprocessing method: {normalized.method}")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to a 2D grayscale image; copy grayscale input."""
    source = _validate_image(image)
    if source.ndim == 2:
        return source.copy()
    if source.shape[2] == 1:
        return source[:, :, 0].copy()
    if source.shape[2] == 3:
        return cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(source, cv2.COLOR_BGRA2GRAY)


def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Reduce impulse noise using the median value in a local neighborhood."""
    source = _validate_image(image)
    kernel = _validate_kernel_size(kernel_size)
    if kernel[0] != kernel[1]:
        raise ValueError("median filter requires a single odd kernel size")
    return cv2.medianBlur(source, kernel[0])


def gaussian_blur(
    image: np.ndarray,
    kernel_size: int | tuple[int, int] = (5, 5),
    sigma_x: Real = 0,
    sigma_y: Real = 0,
) -> np.ndarray:
    """Smooth local noise using a spatial Gaussian blur (not a frequency filter)."""
    source = _validate_image(image)
    kernel = _validate_kernel_size(kernel_size)
    sigma_x_value = _validate_finite_number(sigma_x, "sigma_x", minimum=0)
    sigma_y_value = _validate_finite_number(sigma_y, "sigma_y", minimum=0)
    return cv2.GaussianBlur(
        source,
        kernel,
        sigmaX=sigma_x_value,
        sigmaY=sigma_y_value,
    )


def bilateral_filter(
    image: np.ndarray,
    diameter: int = 9,
    sigma_color: Real = 75,
    sigma_space: Real = 75,
) -> np.ndarray:
    """Reduce noise while using color and spatial distances to preserve edges."""
    source = _validate_image(image)
    if isinstance(diameter, bool) or not isinstance(diameter, Integral):
        raise TypeError("diameter must be a positive integer")
    if diameter <= 0:
        raise ValueError("diameter must be a positive integer")
    sigma_color_value = _validate_finite_number(sigma_color, "sigma_color", minimum=0)
    sigma_space_value = _validate_finite_number(sigma_space, "sigma_space", minimum=0)
    if sigma_color_value == 0 or sigma_space_value == 0:
        raise ValueError("sigma_color and sigma_space must be greater than zero")
    if source.ndim == 3 and source.shape[2] == 4:
        filtered_color = cv2.bilateralFilter(
            source[:, :, :3],
            int(diameter),
            sigma_color_value,
            sigma_space_value,
        )
        filtered_alpha = cv2.bilateralFilter(
            source[:, :, 3],
            int(diameter),
            sigma_color_value,
            sigma_space_value,
        )
        return cv2.merge((*cv2.split(filtered_color), filtered_alpha))
    return cv2.bilateralFilter(source, int(diameter), sigma_color_value, sigma_space_value)


def denoise_image(
    image: np.ndarray,
    method: str,
    **parameters: object,
) -> np.ndarray:
    """Apply a selected spatial denoising method with its method-specific parameters."""
    methods = {
        "median": median_filter,
        "gaussian": gaussian_blur,
        "bilateral": bilateral_filter,
    }
    if not isinstance(method, str):
        raise TypeError("method must be a string")
    if method not in methods:
        raise ValueError("method must be 'median', 'gaussian', or 'bilateral'")
    return methods[method](image, **parameters)


def preprocess_image(
    image_path: str | Path,
    *,
    rotation: int | None = None,
    flip: str | None = None,
    resize: bool = True,
    target_size: tuple[int, int] = (512, 512),
    interpolation: int = cv2.INTER_AREA,
    brightness: Real | None = None,
    contrast: Real | None = None,
    grayscale: bool = True,
    denoise_method: str | None = None,
    denoise_params: dict[str, object] | None = None,
) -> np.ndarray:
    """Read and process an image using independently optional preprocessing steps."""
    if not isinstance(resize, bool):
        raise TypeError("resize must be a bool")
    if not isinstance(grayscale, bool):
        raise TypeError("grayscale must be a bool")
    if denoise_params is not None and not isinstance(denoise_params, dict):
        raise TypeError("denoise_params must be a dictionary or None")
    if denoise_method is None and denoise_params:
        raise ValueError("denoise_params require a denoise_method")

    result = read_image(image_path)
    if rotation is not None:
        result = rotate_image(result, rotation)
    if flip is not None:
        result = flip_image(result, flip)
    if resize:
        result = resize_with_padding(result, target_size, interpolation)
    if brightness is not None:
        result = adjust_brightness(result, brightness)
    if contrast is not None:
        result = adjust_contrast(result, contrast)
    if grayscale:
        result = to_grayscale(result)
    if denoise_method is not None:
        result = denoise_image(result, denoise_method, **(denoise_params or {}))
    return result
