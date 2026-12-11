import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from config import SEED
from dataset_io import SUPPORTED_IMAGE_SUFFIXES
from glyphnet import Glyphnet
from pretreatment import resize_with_padding


CLASS_TO_IDX = {"non_ka": 0, "ka": 1}
NOISE_DIRECTORY = "ka_bruit"
CLASS_DIRECTORIES = {"non_ka": ("non_ka", "ka_negative", NOISE_DIRECTORY), "ka": ("ka", "ka_positive")}
PREPROCESSING = "grayscale-letterbox-v1"


@dataclass(frozen=True)
class KaSample:
    path: Path
    target: int
    source: str
    is_noise: bool = False


@dataclass(frozen=True)
class KaPrediction:
    label: str
    ka_probability: float


def read_crop(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_ka_samples(directory: Path) -> list[KaSample]:
    samples: list[KaSample] = []
    registered: set[Path] = set()
    manifest = directory / "metadata.jsonl"
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                record = json.loads(line)
                relative = Path(record["output_file"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Invalid crop path in {manifest}: {relative}")
                path = directory / relative
                registered.add(path)
                label = record.get("label")
                if not isinstance(label, str):
                    continue
                label = label.strip().casefold()
                if label not in CLASS_TO_IDX:
                    continue
                source = str(record.get("source_file") or relative)
                is_noise = relative.parts[0] == NOISE_DIRECTORY
                if is_noise and label != "non_ka":
                    raise ValueError(f"Noise crop must have label non_ka: {relative}")
                samples.append(KaSample(path, CLASS_TO_IDX[label], source, is_noise))

    # labeled exports keep their source metadata; additional files can be added by folder
    samples.extend(
        KaSample(path, target, path.relative_to(directory).as_posix(), name == NOISE_DIRECTORY)
        for label, target in CLASS_TO_IDX.items()
        for name in CLASS_DIRECTORIES[label]
        for path in sorted((directory / name).rglob("*"))
        if path not in registered and path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )

    # Keep every noise file, and keep at most one ordinary crop per pixel identity.
    unique: dict[tuple[tuple[int, int], bytes], KaSample] = {}
    noise_by_path: dict[Path, KaSample] = {}
    for sample in samples:
        gray = read_crop(sample.path).convert("L")
        key = gray.size, sha256(gray.tobytes()).digest()
        previous = unique.setdefault(key, sample)
        if previous.target != sample.target:
            raise ValueError(f"Identical crops have opposite labels: {previous.path}, {sample.path}")
        if sample.is_noise:
            noise_by_path[sample.path] = sample
            unique[key] = sample
    if {sample.target for sample in unique.values()} != set(CLASS_TO_IDX.values()):
        raise ValueError(f"Add labeled ka and non_ka crops to {directory}.")
    return [sample for sample in unique.values() if not sample.is_noise] + list(noise_by_path.values())


# use the same image conversion for the dataset and for inference
def ka_input_tensor(image: Image.Image, image_size: tuple[int, int]) -> Tensor:
    rng = np.random.default_rng([SEED, image.width, image.height])
    prepared = resize_with_padding(image, image_size, rng)
    return to_tensor(prepared.convert("L"))


class KaCropDataset(Dataset[tuple[Tensor, int]]):
    def __init__(self, samples: Sequence[KaSample], image_size: tuple[int, int]) -> None:
        self.samples = samples
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        sample = self.samples[index]
        return ka_input_tensor(read_crop(sample.path), self.image_size), sample.target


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
