from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from ka_binary import KaPrediction


SUPPORTED_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp"}
)


# list supported images in filename order
def find_image_paths(directory: Path) -> list[Path]:
    image_paths: list[Path] = []
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
            image_paths.append(path)

    image_paths.sort(key=lambda path: path.name.casefold())
    return image_paths


# find a free PNG filename, adding a numeric suffix if needed
def get_available_output_path(directory: Path, filename: str) -> Path:
    filename = filename.strip()
    if not filename or filename in {".", ".."} or "/" in filename or "\\" in filename:
        raise ValueError("Please enter a valid filename without a directory")

    base_path: Path = (directory / filename).with_suffix(".png")
    output_path: Path = base_path
    number: int = 1
    while output_path.exists():
        # always use the base name + number
        output_path = base_path.with_name(
            f"{base_path.stem}{number:03d}{base_path.suffix}"
        )
        number += 1
    return output_path


# save the PNG and record its location in the source image
def save_crop(
    image: Image.Image,
    directory: Path,
    filename: str,
    source_path: Path,
    label: str | None,
    crop_box: tuple[int, int, int, int],
    *,
    prediction: KaPrediction | None = None,
) -> Path:
    output_path: Path = get_available_output_path(directory, filename)
    file = output_path.open("xb")
    try:
        with file:
            image.save(file, format="PNG")
        _append_sample_metadata(directory, output_path, source_path, label, image.size, crop_box, prediction)
    except OSError:
        output_path.unlink(missing_ok=True)
        raise
    return output_path


# keep the existing metadata format for labeling and training tools
def _append_sample_metadata(
    directory: Path,
    output_path: Path,
    source_path: Path,
    label: str | None,
    image_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
    prediction: KaPrediction | None = None,
) -> None:
    record: dict[str, object] = {
        "output_file": output_path.name,
        "source_file": source_path.name,
        "label": label,
        "image_size": list(image_size),
        "crop_box": list(crop_box),
    }
    # keep model predictions separate from human labels used for training
    if prediction is not None:
        record["predicted_label"] = prediction.label
        record["ka_probability"] = prediction.ka_probability
    metadata_path: Path = directory / "metadata.jsonl"
    with metadata_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
