from pathlib import Path

import cv2
import numpy as np
import pytest

from algorithms.preprocessing import (
    PreprocessingConfig,
    analyze_grayscale_image,
    apply_preprocessing,
    adjust_brightness,
    adjust_contrast,
    bilateral_filter,
    clahe_equalization,
    denoise_image,
    flip_image,
    gaussian_blur,
    gamma_correction,
    make_preprocessing_config,
    median_filter,
    preprocess_image,
    recommend_preprocessing,
    read_image,
    resize_with_padding,
    rotate_image,
    select_preprocessing,
    to_grayscale,
)


@pytest.fixture
def color_image() -> np.ndarray:
    rows, columns = np.indices((24, 40))
    return np.stack(
        (rows * 7, columns * 5, (rows + columns) * 3),
        axis=2,
    ).astype(np.uint8)


@pytest.fixture
def gray_image() -> np.ndarray:
    return np.arange(24 * 40, dtype=np.uint8).reshape(24, 40)


def _write_image(path: Path, image: np.ndarray) -> Path:
    assert cv2.imwrite(str(path), image)
    return path


@pytest.mark.parametrize("extension", [".png", ".jpg", ".jpeg"])
def test_read_image_supported_formats(extension: str, tmp_path: Path, color_image: np.ndarray) -> None:
    path = _write_image(tmp_path / f"sample{extension}", color_image)

    image = read_image(path)

    assert image.shape == color_image.shape
    assert image.dtype == np.uint8
    assert image.size > 0


def test_read_image_grayscale_mode(tmp_path: Path, color_image: np.ndarray) -> None:
    path = _write_image(tmp_path / "sample.png", color_image)

    image = read_image(path, grayscale=True)

    assert image.shape == color_image.shape[:2]
    assert image.ndim == 2
    assert image.dtype == np.uint8


def test_read_image_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        read_image(tmp_path / "missing.png")


def test_read_image_rejects_unsupported_format(tmp_path: Path) -> None:
    path = tmp_path / "sample.bmp"
    path.write_bytes(b"not an image")

    with pytest.raises(ValueError, match="unsupported image format"):
        read_image(path)


def test_read_image_rejects_corrupt_supported_image(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"not a PNG")

    with pytest.raises(OSError, match="could not read or decode"):
        read_image(path)


def test_read_image_rejects_invalid_path_arguments() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        read_image(" ")
    with pytest.raises(TypeError, match="image_path"):
        read_image(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (90, np.rot90(np.arange(12).reshape(3, 4), -1)),
        (180, np.rot90(np.arange(12).reshape(3, 4), 2)),
        (270, np.rot90(np.arange(12).reshape(3, 4), 1)),
    ],
)
def test_rotate_image_orientation(angle: int, expected: np.ndarray) -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)

    result = rotate_image(image, angle)

    np.testing.assert_array_equal(result, expected)


def test_rotate_image_rejects_unsupported_angle(gray_image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="90, 180, or 270"):
        rotate_image(gray_image, 45)
    with pytest.raises(TypeError, match="angle"):
        rotate_image(gray_image, 90.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        ("horizontal", np.fliplr(np.arange(12).reshape(3, 4))),
        ("vertical", np.flipud(np.arange(12).reshape(3, 4))),
        ("both", np.flip(np.arange(12).reshape(3, 4))),
    ],
)
def test_flip_image_orientation(direction: str, expected: np.ndarray) -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)

    np.testing.assert_array_equal(flip_image(image, direction), expected)


def test_flip_image_rejects_invalid_direction(gray_image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="direction"):
        flip_image(gray_image, "diagonal")
    with pytest.raises(TypeError, match="direction"):
        flip_image(gray_image, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("shape", "content_slices", "padding_slices"),
    [
        ((20, 40), (slice(128, 384), slice(None)), (slice(0, 128), slice(None))),
        ((40, 20), (slice(None), slice(128, 384)), (slice(None), slice(0, 128))),
        ((32, 32), (slice(None), slice(None)), None),
    ],
)
def test_resize_with_padding_preserves_aspect_and_pads(
    shape: tuple[int, int],
    content_slices: tuple[slice, slice],
    padding_slices: tuple[slice, slice] | None,
) -> None:
    image = np.full(shape, 100, dtype=np.uint8)

    result = resize_with_padding(image)

    assert result.shape == (512, 512)
    assert result.dtype == np.uint8
    assert np.all(result[content_slices] == 100)
    if padding_slices is not None:
        assert np.all(result[padding_slices] == 0)


@pytest.mark.parametrize(
    "interpolation",
    [
        cv2.INTER_NEAREST,
        cv2.INTER_LINEAR,
        cv2.INTER_CUBIC,
        cv2.INTER_AREA,
        cv2.INTER_LANCZOS4,
    ],
)
def test_resize_with_padding_supported_interpolation(
    interpolation: int, color_image: np.ndarray
) -> None:
    result = resize_with_padding(color_image, interpolation=interpolation)

    assert result.shape == (512, 512, 3)
    assert result.dtype == np.uint8


def test_resize_with_padding_custom_dimensions_and_pad_color(color_image: np.ndarray) -> None:
    result = resize_with_padding(
        color_image,
        target_size=(40, 40),
        interpolation=cv2.INTER_NEAREST,
        pad_value=(1, 2, 3),
    )

    assert result.shape == (40, 40, 3)
    np.testing.assert_array_equal(result[0, 0], (1, 2, 3))


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"target_size": (0, 512)}, ValueError),
        ({"target_size": (512, 512, 1)}, ValueError),
        ({"target_size": [512, 512]}, ValueError),
        ({"interpolation": 999}, ValueError),
        ({"pad_value": (0, 0)}, TypeError),
        ({"pad_value": 256}, ValueError),
    ],
)
def test_resize_with_padding_rejects_invalid_parameters(
    kwargs: dict[str, object], error: type[Exception], color_image: np.ndarray
) -> None:
    with pytest.raises(error):
        resize_with_padding(color_image, **kwargs)


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (20, [120, 220, 255]),
        (-20, [80, 180, 235]),
        (0, [100, 200, 255]),
    ],
)
def test_adjust_brightness(offset: int, expected: list[int]) -> None:
    image = np.array([[100, 200, 255]], dtype=np.uint8)
    original = image.copy()

    result = adjust_brightness(image, offset)

    np.testing.assert_array_equal(result, np.array([expected], dtype=np.uint8))
    assert result.dtype == np.uint8
    assert np.all((0 <= result) & (result <= 255))
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (1.5, [0, 128, 255]),
        (0.5, [64, 128, 191]),
    ],
)
def test_adjust_contrast(factor: float, expected: list[int]) -> None:
    image = np.array([[0, 128, 255]], dtype=np.uint8)
    original = image.copy()

    result = adjust_contrast(image, factor)

    np.testing.assert_array_equal(result, np.array([expected], dtype=np.uint8))
    assert result.dtype == np.uint8
    assert np.all((0 <= result) & (result <= 255))
    np.testing.assert_array_equal(image, original)


def test_adjustment_rejects_invalid_values(gray_image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="finite"):
        adjust_brightness(gray_image, float("nan"))
    with pytest.raises(ValueError, match="at least"):
        adjust_contrast(gray_image, -1)
    with pytest.raises(TypeError, match="real number"):
        adjust_brightness(gray_image, True)


def test_to_grayscale_color_gray_and_single_channel(
    color_image: np.ndarray, gray_image: np.ndarray
) -> None:
    color_original = color_image.copy()
    gray_original = gray_image.copy()

    color_result = to_grayscale(color_image)
    gray_result = to_grayscale(gray_image)
    one_channel_result = to_grayscale(gray_image[:, :, None])

    assert color_result.ndim == gray_result.ndim == one_channel_result.ndim == 2
    assert color_result.dtype == gray_result.dtype == one_channel_result.dtype == np.uint8
    np.testing.assert_array_equal(color_result, cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY))
    np.testing.assert_array_equal(gray_result, gray_image)
    np.testing.assert_array_equal(one_channel_result, gray_image)
    np.testing.assert_array_equal(color_image, color_original)
    np.testing.assert_array_equal(gray_image, gray_original)


@pytest.mark.parametrize(
    "operation",
    [
        lambda image: median_filter(image),
        lambda image: gaussian_blur(image),
        lambda image: bilateral_filter(image),
    ],
)
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_denoisers_accept_supported_channel_counts(
    operation, channels: int
) -> None:
    image = np.full((16, 20), 100, dtype=np.uint8)
    if channels > 1:
        image = np.repeat(image[:, :, None], channels, axis=2)
    original = image.copy()

    result = operation(image)

    assert result.shape == image.shape or (channels == 1 and result.shape == image.shape[:2])
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(image, original)


def test_denoiser_parameters_and_dispatch(color_image: np.ndarray) -> None:
    assert median_filter(color_image, kernel_size=5).shape == color_image.shape
    assert gaussian_blur(color_image, kernel_size=(3, 5), sigma_x=1.2, sigma_y=1.5).shape == color_image.shape
    assert bilateral_filter(
        color_image, diameter=5, sigma_color=30, sigma_space=40
    ).shape == color_image.shape
    assert denoise_image(color_image, "median", kernel_size=3).shape == color_image.shape
    assert denoise_image(color_image, "gaussian", kernel_size=3).shape == color_image.shape
    assert denoise_image(color_image, "bilateral", diameter=5).shape == color_image.shape


@pytest.mark.parametrize(
    ("operation", "error"),
    [
        (lambda image: median_filter(image, 0), ValueError),
        (lambda image: median_filter(image, 4), ValueError),
        (lambda image: median_filter(image, (3, 5)), ValueError),
        (lambda image: gaussian_blur(image, (3, 2)), ValueError),
        (lambda image: gaussian_blur(image, 3, sigma_x=-1), ValueError),
        (lambda image: bilateral_filter(image, 0), ValueError),
        (lambda image: bilateral_filter(image, sigma_color=0), ValueError),
        (lambda image: bilateral_filter(image, sigma_space=float("inf")), ValueError),
        (lambda image: denoise_image(image, "unknown"), ValueError),
    ],
)
def test_denoisers_reject_invalid_parameters(
    operation, error: type[Exception], color_image: np.ndarray
) -> None:
    with pytest.raises(error):
        operation(color_image)


def test_preprocess_image_default_pipeline(tmp_path: Path, color_image: np.ndarray) -> None:
    path = _write_image(tmp_path / "input.png", color_image)

    result = preprocess_image(path)

    assert result.shape == (512, 512)
    assert result.ndim == 2
    assert result.dtype == np.uint8


@pytest.mark.parametrize("operation", ["rotation", "flip", "brightness", "contrast", "denoise"])
def test_preprocess_image_optional_operations_independently(
    operation: str, tmp_path: Path, color_image: np.ndarray
) -> None:
    path = _write_image(tmp_path / "input.png", color_image)
    source = read_image(path)
    options: dict[str, object] = {"resize": False, "grayscale": False}
    expected = source

    if operation == "rotation":
        options["rotation"] = 90
        expected = rotate_image(source, 90)
    elif operation == "flip":
        options["flip"] = "vertical"
        expected = flip_image(source, "vertical")
    elif operation == "brightness":
        options["brightness"] = 12
        expected = adjust_brightness(source, 12)
    elif operation == "contrast":
        options["contrast"] = 1.4
        expected = adjust_contrast(source, 1.4)
    else:
        options["denoise_method"] = "median"
        options["denoise_params"] = {"kernel_size": 3}
        expected = median_filter(source, 3)

    np.testing.assert_array_equal(preprocess_image(path, **options), expected)


def test_preprocess_image_combines_operations_in_order(
    tmp_path: Path, color_image: np.ndarray
) -> None:
    path = _write_image(tmp_path / "input.png", color_image)
    source = read_image(path)
    expected = bilateral_filter(
        to_grayscale(
            adjust_contrast(
                adjust_brightness(
                    resize_with_padding(flip_image(rotate_image(source, 90), "horizontal")),
                    8,
                ),
                1.2,
            )
        ),
        diameter=5,
    )

    result = preprocess_image(
        path,
        rotation=90,
        flip="horizontal",
        brightness=8,
        contrast=1.2,
        grayscale=True,
        denoise_method="bilateral",
        denoise_params={"diameter": 5},
    )

    np.testing.assert_array_equal(result, expected)
    assert result.shape == (512, 512)


def test_preprocess_image_can_skip_optional_operations(
    tmp_path: Path, color_image: np.ndarray
) -> None:
    path = _write_image(tmp_path / "input.png", color_image)

    result = preprocess_image(path, resize=False, grayscale=False)

    np.testing.assert_array_equal(result, read_image(path))
    assert result.shape == color_image.shape


def test_preprocess_image_propagates_input_and_option_errors(
    tmp_path: Path, color_image: np.ndarray
) -> None:
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "missing.png")
    with pytest.raises(ValueError, match="denoise_params require"):
        preprocess_image(tmp_path / "unused.png", denoise_params={"kernel_size": 3})
    path = _write_image(tmp_path / "input.png", color_image)
    with pytest.raises(ValueError, match="90, 180, or 270"):
        preprocess_image(path, rotation=45)


def test_all_image_operations_leave_input_unchanged(color_image: np.ndarray) -> None:
    operations = [
        lambda image: rotate_image(image, 90),
        lambda image: flip_image(image, "both"),
        lambda image: resize_with_padding(image),
        lambda image: adjust_brightness(image, 10),
        lambda image: adjust_contrast(image, 1.3),
        to_grayscale,
        median_filter,
        gaussian_blur,
        bilateral_filter,
    ]

    for operation in operations:
        image = color_image.copy()
        original = image.copy()
        result = operation(image)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize(
    ("method", "parameters"),
    [
        ("median", {"kernel_size": 3}),
        ("gaussian", {"kernel_size": 3, "sigma": 1.2}),
        (
            "bilateral",
            {"diameter": 5, "sigma_color": 30, "sigma_space": 40},
        ),
        ("brightness_contrast", {"brightness": 12, "contrast": 1.1}),
        ("gamma", {"gamma": 0.8}),
        ("clahe", {"clip_limit": 2, "tile_grid_size": 4}),
    ],
)
def test_optional_preprocessing_methods_preserve_shape_and_input(
    method: str,
    parameters: dict[str, int | float],
    gray_image: np.ndarray,
) -> None:
    config = make_preprocessing_config(True, method, parameters)
    original = gray_image.copy()

    result = apply_preprocessing(gray_image, config)

    assert result.shape == gray_image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(gray_image, original)


def test_gamma_correction_identity_and_validation(gray_image: np.ndarray) -> None:
    np.testing.assert_array_equal(gamma_correction(gray_image, 1), gray_image)
    with pytest.raises(ValueError, match="greater than zero"):
        gamma_correction(gray_image, 0)


def test_clahe_requires_grayscale_and_valid_grid(color_image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="grayscale"):
        clahe_equalization(color_image)
    with pytest.raises(ValueError, match="positive integers"):
        clahe_equalization(np.zeros((8, 8), dtype=np.uint8), tile_grid_size=(0, 8))


@pytest.mark.parametrize(
    ("method", "parameters", "error"),
    [
        ("median", {"kernel_size": 2}, ValueError),
        ("gaussian", {"sigma": -1}, ValueError),
        ("bilateral", {"sigma_color": 0}, ValueError),
        ("gamma", {"gamma": 0}, ValueError),
        ("clahe", {"clip_limit": 0}, ValueError),
        ("unknown", {}, ValueError),
    ],
)
def test_preprocessing_configuration_rejects_invalid_values(
    method: str,
    parameters: dict[str, int | float],
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        make_preprocessing_config(True, method, parameters)


def test_disabled_preprocessing_is_a_copy(gray_image: np.ndarray) -> None:
    config = PreprocessingConfig()

    result = apply_preprocessing(gray_image, config)

    np.testing.assert_array_equal(result, gray_image)
    assert result is not gray_image
    assert make_preprocessing_config(True, "none") == PreprocessingConfig()


@pytest.mark.parametrize(
    ("image", "condition", "method"),
    [
        (np.full((48, 48), 45, dtype=np.uint8), "underexposed", "gamma"),
        (
            np.full((48, 48), 230, dtype=np.uint8),
            "overexposed",
            "brightness_contrast",
        ),
        (
            np.tile(np.linspace(110, 145, 64, dtype=np.uint8), (64, 1)),
            "low contrast",
            "clahe",
        ),
    ],
)
def test_analysis_recommends_conservative_exposure_and_contrast_methods(
    image: np.ndarray,
    condition: str,
    method: str,
) -> None:
    analysis = analyze_grayscale_image(image)

    recommendation = recommend_preprocessing(analysis)

    assert condition in analysis.conditions
    assert recommendation.method == method
    assert dict(recommendation.parameters)


def test_analysis_distinguishes_gaussian_noise_from_edge_preserving_noise() -> None:
    random = np.random.default_rng(42)
    smooth = np.tile(
        np.linspace(60, 190, 128, dtype=np.float32),
        (128, 1),
    )
    smooth_noisy = np.clip(
        smooth + random.normal(0, 12, smooth.shape),
        0,
        255,
    ).astype(np.uint8)
    edge_pattern = np.tile(
        np.where(np.arange(128) // 8 % 2, 200, 55).astype(np.float32),
        (128, 1),
    )
    edge_noisy = np.clip(
        edge_pattern + random.normal(0, 10, edge_pattern.shape),
        0,
        255,
    ).astype(np.uint8)

    smooth_analysis = analyze_grayscale_image(smooth_noisy)
    edge_analysis = analyze_grayscale_image(edge_noisy)

    assert recommend_preprocessing(smooth_analysis).method == "gaussian"
    assert "noise detected" in edge_analysis.conditions
    assert "edge-rich content" in edge_analysis.conditions
    assert recommend_preprocessing(edge_analysis).method == "bilateral"


def test_automatic_mode_filters_moderate_noise_with_strong_edges() -> None:
    pattern = np.tile(
        np.where(np.arange(128) // 8 % 2, 200, 55).astype(np.float32),
        (128, 1),
    )
    random = np.random.default_rng(42)
    noisy_image = np.clip(
        pattern + random.normal(0, 4, pattern.shape),
        0,
        255,
    ).astype(np.uint8)

    analysis = analyze_grayscale_image(noisy_image)
    selection = select_preprocessing(noisy_image, "automatic")
    processed_image = apply_preprocessing(noisy_image, selection.applied_config)

    assert 5.5 <= analysis.noise_estimate < 8.0
    assert selection.applied_config.method == "bilateral"
    assert not np.array_equal(processed_image, noisy_image)


def test_impulse_noise_takes_priority_over_overlapping_findings() -> None:
    image = np.full((64, 64), 120, dtype=np.uint8)
    random = np.random.default_rng(7)
    coordinates = random.integers(0, 64, size=(180, 2))
    for index, (row, column) in enumerate(coordinates):
        image[row, column] = 0 if index % 2 else 255

    analysis = analyze_grayscale_image(image)
    recommendation = recommend_preprocessing(analysis)

    assert "salt-and-pepper noise" in analysis.conditions
    assert "low contrast" in analysis.conditions
    assert recommendation.method == "median"
    assert "avoid stacking" in recommendation.explanation


def test_no_issue_selects_none_and_automatic_selection_uses_one_operation() -> None:
    image = np.tile(
        np.linspace(40, 216, 128, dtype=np.uint8),
        (128, 1),
    )

    selection = select_preprocessing(image, "automatic")

    assert selection.recommendation.method == "none"
    assert selection.applied_config == PreprocessingConfig()
    assert selection.mode == "automatic"


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (np.array([], dtype=np.uint8), ValueError),
        (np.zeros((4, 4, 3), dtype=np.uint8), ValueError),
        (np.zeros((4, 4), dtype=np.uint16), TypeError),
    ],
)
def test_image_analysis_rejects_invalid_grayscale_inputs(
    image: np.ndarray,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        analyze_grayscale_image(image)


def test_off_selection_preserves_input_and_manual_selection_is_not_overridden() -> None:
    image = np.full((16, 16), 45, dtype=np.uint8)
    manual = make_preprocessing_config(True, "median", {"kernel_size": 5})

    off = select_preprocessing(image, "off", manual)
    manual_selection = select_preprocessing(image, "manual", manual)
    automatic = select_preprocessing(image, "automatic", manual)

    assert off.applied_config == PreprocessingConfig()
    assert manual_selection.applied_config == manual
    assert automatic.applied_config.method == "gamma"
