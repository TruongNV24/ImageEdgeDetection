from pathlib import Path

import pytest
from PIL import Image

from ui.dataset import CATEGORIES, discover_dataset, load_rgb_image


def test_discovery_finds_supported_images_and_reports_missing_categories(
    tmp_path: Path,
) -> None:
    first_category = tmp_path / CATEGORIES[0]
    first_category.mkdir()
    (first_category / "photo.PNG").write_bytes(b"not decoded during discovery")
    (first_category / "notes.txt").write_text("not an image")

    snapshot = discover_dataset(tmp_path)

    assert snapshot.total_images == 1
    assert snapshot.images_by_category[CATEGORIES[0]][0].name == "photo.PNG"
    assert snapshot.missing_categories == CATEGORIES[1:]


def test_image_loader_converts_grayscale_to_rgb(tmp_path: Path) -> None:
    image_path = tmp_path / "gray.png"
    Image.new("L", (4, 3), color=90).save(image_path)

    image = load_rgb_image(image_path)

    assert image.mode == "RGB"
    assert image.size == (4, 3)


def test_image_loader_rejects_unreadable_files(tmp_path: Path) -> None:
    image_path = tmp_path / "broken.png"
    image_path.write_bytes(b"not an image")

    with pytest.raises(ValueError, match="not a readable image"):
        load_rgb_image(image_path)
