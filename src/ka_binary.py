import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from config import SEED
from glyphnet import Glyphnet
from pretreatment import resize_with_padding

import albumentations as A

from augment_ka_binary import augment_ka_image, build_ka_augmentation


CLASS_TO_IDX = {"non_ka": 0, "ka": 1}
NOISE_DIRECTORY = "ka_bruit"
PREPROCESSING = "grayscale-letterbox-v1"


@dataclass(frozen=True)
class KaSample:
    path: Path
    target: int
    source: str
    is_noise: bool = False
    augment: bool =False

@dataclass(frozen=True)
class KaPrediction:
    label: str
    ka_probability: float


def read_crop(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_ka_samples(directory: Path) -> list[KaSample]:
    samples: list[KaSample] = []
    manifest = directory / "metadata.jsonl"
    with manifest.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            label = str(record.get("label") or "").strip().casefold()
            if label not in CLASS_TO_IDX:
                continue

            relative = Path(record["output_file"])
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid crop path in {manifest}: {relative}")
            is_noise = relative.parts[0] == NOISE_DIRECTORY
            if is_noise and label != "non_ka":
                raise ValueError(f"Noise crop must have label non_ka: {relative}")

            samples.append(KaSample(
                path=directory / relative,
                target=CLASS_TO_IDX[label],
                source=str(record.get("source_file") or relative),
                is_noise=is_noise,
            ))
    return samples


# use the same image conversion for the dataset and for inference
def ka_input_tensor(image: Image.Image, image_size: tuple[int, int]) -> Tensor:
    rng = np.random.default_rng([SEED, image.width, image.height])
    prepared = resize_with_padding(image, image_size, rng)
    return to_tensor(prepared.convert("L"))


class KaCropDataset(Dataset[tuple[Tensor, int]]):
    def __init__(self, samples: Sequence[KaSample], image_size: tuple[int, int],  augmentation_seed: int | None = None,) -> None:
        self.samples = samples
        self.image_size = image_size
        self.augmentation: A.Compose | None = None
        if augmentation_seed is not None:
            self.augmentation = build_ka_augmentation(seed=augmentation_seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        sample = self.samples[index]
        image: Image.Image = read_crop(sample.path)
        if sample.augment:
            if self.augmentation is None:
                raise ValueError("An augmentation seed is required for augmented samples.")
            image = augment_ka_image(image, self.augmentation)

        return ka_input_tensor(image, self.image_size), sample.target


class KaClassifier:
    def __init__(self, model: Glyphnet, image_size: tuple[int, int], target_device: torch.device) -> None:
        self.model = model.to(target_device).eval()
        self.image_size = image_size
        self.device = target_device

    @classmethod
    def load(cls, path: Path, *, target_device: str = "cpu") -> "KaClassifier":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("class_to_idx") != CLASS_TO_IDX or checkpoint.get("preprocessing") != PREPROCESSING:
            raise ValueError("Select a Glyphnet Ka / non-Ka checkpoint with matching preprocessing.")
        output_size = tuple(checkpoint["image_size"])
        if len(output_size) != 2 or any(size <= 0 for size in output_size):
            raise ValueError("The checkpoint contains invalid input dimensions.")
        model = Glyphnet(num_classes=len(CLASS_TO_IDX))
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model, (output_size[0], output_size[1]), torch.device(target_device))

    @torch.inference_mode()
    def predict(self, images: Sequence[Image.Image], *, batch_size: int = 16) -> list[KaPrediction]:
        predictions: list[KaPrediction] = []
        for start in range(0, len(images), batch_size):
            inputs = torch.stack([
                ka_input_tensor(image, self.image_size) for image in images[start:start + batch_size]
            ]).to(self.device)
            scores = self.model(inputs).softmax(dim=1)[:, CLASS_TO_IDX["ka"]].cpu().tolist()
            predictions.extend(KaPrediction("ka" if score >= 0.70 else "non_ka", score) for score in scores)
        return predictions
