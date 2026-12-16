"""Shared settings for candidate crops and the optional crop filter."""

from pathlib import Path
import torch


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

CROP_FILTER_DATA_DIR: Path = PROJECT_ROOT / "data" / "crop_filter"
CROP_FILTER_CHECKPOINT: Path = PROJECT_ROOT / "checkpoints" / "character_crop_filter.pt"
CROP_FILTER_TARGET_RECALL: float = 0.90

# Image dimension [height, width]
IMAGE_SIZE: tuple[int, int] = (75, 50)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

SEED: int = 42

# settings for the Ka / non-Ka Glyphnet experiment
KA_BINARY_DATA_DIR: Path = PROJECT_ROOT / "data" / "ka_binary"
KA_BINARY_OUTPUT_DIR: Path = PROJECT_ROOT / "outputs" / "ka_binary"
KA_BINARY_CHECKPOINT: Path = KA_BINARY_OUTPUT_DIR / "glyphnet_ka_binary.pt"
KA_BINARY_IMAGE_SIZE: tuple[int, int] = (160, 160)  # width, height
KA_BINARY_EPOCHS: int = 20
KA_BINARY_VAL_FRACTION: float = 0.15
KA_BINARY_TEST_FRACTION: float = 0.15
KA_BINARY_NEGATIVES_PER_POSITIVE: int = 5
# KA_BINARY_BATCH_SIZE: int = 16
KA_BINARY_BATCH_SIZE: int = 32
# KA_BINARY_LEARNING_RATE: float = 1e-3
# KA_BINARY_LEARNING_RATE: float = 0.00018678738983468244
KA_BINARY_LEARNING_RATE: float = 0.00035747129226002455

# fine tune
KA_BINARY_TUNING_TRIALS: int = 20
KA_BINARY_TUNING_EPOCHS: int = 10
KA_BINARY_WEIGHT_DECAY: float = 0.0
