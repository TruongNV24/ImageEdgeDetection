"""Dataset discovery and image loading for the desktop application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CATEGORIES = (
    "clear_edges",
    "low_contrast",
    "low_light",
    "many_details",
    "noisy",
    "overexposed",
)

SUPPORTED_EXTENSIONS = frozenset(
    extension.lower() for extension in Image.registered_extensions()
)


@dataclass(frozen=True)
class DatasetSnapshot:
    """Image files found in each expected dataset category."""

    root: Path
    images_by_category: dict[str, tuple[Path, ...]]
    missing_categories: tuple[str, ...]

    @property
    def total_images(self) -> int:
        return sum(len(images) for images in self.images_by_category.values())


def discover_dataset(root: Path | None = None) -> DatasetSnapshot:
    """Find supported image files without changing anything in the dataset."""
    dataset_root = (
        Path(root)
        if root is not None
        else Path(__file__).resolve().parents[1] / "dataset"
    )
    images_by_category: dict[str, tuple[Path, ...]] = {}
    missing_categories: list[str] = []

    for category in CATEGORIES:
        category_path = dataset_root / category
        if not category_path.is_dir():
            images_by_category[category] = ()
            missing_categories.append(category)
            continue

        images_by_category[category] = tuple(
            sorted(
                (
                    path
                    for path in category_path.iterdir()
                    if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
                ),
                key=lambda path: path.name.casefold(),
            )
        )

    return DatasetSnapshot(
        root=dataset_root,
        images_by_category=images_by_category,
        missing_categories=tuple(missing_categories),
    )


def load_rgb_image(path: Path) -> Image.Image:
    """Decode an image with OpenCV and return a detached RGB Pillow image."""
    encoded = np.fromfile(path, dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError(f"{path.name} is empty or unreadable")

    decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"{path.name} is not a readable image")

    if decoded.ndim == 2:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
    elif decoded.ndim == 3 and decoded.shape[2] == 3:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    elif decoded.ndim == 3 and decoded.shape[2] == 4:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGBA)
    else:
        raise ValueError(f"{path.name} has an unsupported color format")

    return Image.fromarray(rgb).convert("RGB")
