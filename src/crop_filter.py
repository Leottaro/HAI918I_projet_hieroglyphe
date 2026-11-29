import json
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from torch import nn

from config import CROP_FILTER_CHECKPOINT, CROP_FILTER_DATA_DIR, CROP_FILTER_TARGET_RECALL, SEED
from pretreatment import DEFAULT_OUTPUT_SIZE, resize_with_padding


FILTER_INPUT_SIZE = DEFAULT_OUTPUT_SIZE
FILTER_BATCH_SIZE = 32
FILTER_PREPROCESSING = "gaussian-padding-v1"
LABELS = {"background": 0, "character": 1}


@dataclass(frozen=True)
class LabeledCrop:
    path: Path
    source_file: str
    label: int


# read the labels created by the crop tool, skipping unreviewed crops
def load_labeled_crops(directory: Path) -> list[LabeledCrop]:
    records: list[LabeledCrop] = []
    with (directory / "metadata.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            item = json.loads(line)
            label = item.get("label")
            if not isinstance(label, str) or label.strip().lower() not in LABELS:
                continue
            path = directory / item["output_file"]
            if not path.is_file():
                raise FileNotFoundError(f"Labeled crop is missing: {path}")
            records.append(LabeledCrop(path, item["source_file"], LABELS[label.strip().lower()]))
    return records


# use the same preprocessing when training and when exporting
@torch.inference_mode()
def _features(model: nn.Module, images: Iterable[Image.Image]) -> np.ndarray:
    from torchvision.transforms import Normalize, ToTensor

    tensorize = ToTensor()
    normalize = Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    batches: list[np.ndarray] = []
    iterator = iter(images)
    while batch := list(islice(iterator, FILTER_BATCH_SIZE)):
        inputs = [normalize(tensorize(image)) for image in batch]
        outputs = model(torch.stack(inputs)).mean(dim=(2, 3))
        batches.append(outputs.cpu().numpy())
    return np.concatenate(batches)


def _open_crops(records: list[LabeledCrop]) -> Iterable[Image.Image]:
    rng = np.random.default_rng(SEED)
    for record in records:
        with Image.open(record.path) as image:
            yield resize_with_padding(image, FILTER_INPUT_SIZE, rng)


def _split_by_source(labels: np.ndarray, sources: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import GroupShuffleSplit

    # a validation split may need more than one source to contain both labels
    for validation_fraction in (0.25, 0.50):
        splitter = GroupShuffleSplit(n_splits=32, test_size=validation_fraction, random_state=SEED)
        for train_ids, validation_ids in splitter.split(labels, groups=sources):
            if np.unique(labels[train_ids]).size == np.unique(labels[validation_ids]).size == 2:
                return train_ids, validation_ids
    raise ValueError("Training and validation each need both labels from separate original images.")


# train a binary head and select the cutoff on separate original images
def train_crop_filter(directory: Path, checkpoint_path: Path, target_recall: float) -> dict[str, float]:
    from sklearn.linear_model import LogisticRegression
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    if not 0 < target_recall <= 1:
        raise ValueError("Target recall must be between zero and one.")
    records = load_labeled_crops(directory)
    labels = np.array([record.label for record in records])
    sources = np.array([record.source_file for record in records])
    if np.unique(labels).size != 2 or np.unique(sources).size < 2:
        raise ValueError("Label character and background crops from several original images.")

    train_ids, validation_ids = _split_by_source(labels, sources)

    backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features.eval()
    embeddings = _features(backbone, _open_crops(records))
    head = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    head.fit(embeddings[train_ids], labels[train_ids])
    validation_labels = labels[validation_ids]
    scores = head.predict_proba(embeddings[validation_ids])[:, 1]
    positives = np.sort(scores[validation_labels == 1])
    threshold = float(positives[len(positives) - ceil(target_recall * len(positives))])
    selected = scores >= threshold
    true_positives = np.count_nonzero(selected & (validation_labels == 1))
    metrics = {
        "threshold": threshold,
        "recall": true_positives / len(positives),
        "precision": true_positives / np.count_nonzero(selected),
    }

    # write a complete checkpoint before replacing any previous version
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=checkpoint_path.parent, suffix=".pt", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        torch.save({
            "preprocessing": FILTER_PREPROCESSING,
            "image_size": FILTER_INPUT_SIZE,
            "features": backbone.state_dict(),
            "weight": torch.from_numpy(head.coef_[0]),
            "bias": float(head.intercept_[0]),
            "threshold": threshold,
        }, temporary_path)
        temporary_path.replace(checkpoint_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return metrics


# score the same prepared RGB crops that the interface previews and saves
def predict_character_mask(
    crops: list[Image.Image],
    checkpoint_path: Path,
) -> list[bool]:
    from torchvision.models import mobilenet_v2

    if not crops:
        return []
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    if checkpoint.get("preprocessing") != FILTER_PREPROCESSING or checkpoint.get("image_size") != FILTER_INPUT_SIZE:
        raise ValueError("Retrain the crop filter using the current preprocessing.")
    if any(crop.size != FILTER_INPUT_SIZE or crop.mode != "RGB" for crop in crops):
        raise ValueError(f"Prepared crops must be RGB images of size {FILTER_INPUT_SIZE}.")
    backbone = mobilenet_v2(weights=None).features.eval()
    backbone.load_state_dict(checkpoint["features"])
    embeddings = torch.from_numpy(_features(backbone, crops))
    scores = torch.sigmoid(embeddings.to(checkpoint["weight"].dtype) @ checkpoint["weight"] + checkpoint["bias"])
    return (scores >= checkpoint["threshold"]).tolist()


def main() -> None:
    torch.set_num_threads(4)
    try:
        metrics = train_crop_filter(CROP_FILTER_DATA_DIR, CROP_FILTER_CHECKPOINT, CROP_FILTER_TARGET_RECALL)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(f"Saved character crop filter to {CROP_FILTER_CHECKPOINT}")
    print(f"Validation recall {metrics['recall']:.1%}, precision {metrics['precision']:.1%}")
    print(f"Export cutoff {metrics['threshold']:.3f}")


if __name__ == "__main__":
    main()
