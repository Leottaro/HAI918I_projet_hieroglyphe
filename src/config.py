"""Shared configuration for the Glyphnet experiment."""

from pathlib import Path
import hashlib
import json
import os
import random

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import albumentations as A
import cv2

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
TORCH_WORKERS = os.cpu_count() or 1
torch.set_num_threads(TORCH_WORKERS)
print(f"Using {DEVICE} device with {torch.get_num_threads()} torch workers")

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "Image_DAO_Sith_Treated"
TRAINING_IMG_LOG_DIR: Path = PROJECT_ROOT / "Training_Image_DAO_Sith"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
BEST_OUTPUT_DIR = OUTPUT_DIR / "best"

MODEL_FILE: str = "model.pt"
CONFUSION_MATRIX_FILE: str = "confusion_matrix.png"
TRAINING_HISTORY_FILE: str = "training_history.json"

AUGMENTATION_TRANSFORMS: dict[str, A.BasicTransform] = {
    "all": A.Compose([
        A.Affine(
            p=1.,
            scale=(0.95, 1.05),
            translate_percent=(-0.1, 0.1),
            rotate=(-10.0, 10.0),
            keep_ratio=False,
            border_mode=cv2.BORDER_REPLICATE,
        ),
        A.GaussNoise(p=1., std_range=(0.025, 0.025)),
        A.RandomBrightnessContrast(p=1., brightness_limit=(-0.25, 0.25), contrast_limit=(-0.25, 0.25)),
    ]),
}

BEST_CONFIG_METRICS: dict[str, list[str]] = {
    "accuracy": ["accuracy"],
    "avg_f1": ["macro avg", "f1-score"],
    "weighted_f1": ["weighted avg", "f1-score"],
}

class Config(dict):
    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    image_size: int = 128
    epochs: int = 256
    batch_size: int = 2
    learning_rate: float = 1e-4
    max_augmentation_percent: float = 1.
    
    def __init__(self) -> None:
        super().__init__(
            seed = self.seed,
            train_ratio = self.train_ratio,
            val_ratio = self.val_ratio,
            test_ratio = self.test_ratio,
            image_size = self.image_size,
            batch_size = self.batch_size,
            learning_rate = self.learning_rate,
            max_augmentation_percent = self.max_augmentation_percent,
            epochs = self.epochs
        )

    def getResizePadTransform(self) -> A.BasicTransform:
        return A.Compose([
            A.LongestMaxSize(
                p = 1.0,
                max_size=self.image_size,
            ),
            A.PadIfNeeded(
                p=1.,
                min_height=self.image_size,
                min_width=self.image_size,
                border_mode=cv2.BORDER_REPLICATE,
                position="center",
            ),
        ])
    
    def getDirName(self) -> str:
        return hashlib.sha256(json.dumps(self, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name: str, value) -> None:
        self[name] = value

CONFIG: Config = Config()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    for transform in AUGMENTATION_TRANSFORMS.values():
        transform.set_random_seed(seed)