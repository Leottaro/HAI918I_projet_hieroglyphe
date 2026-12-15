import albumentations as A
import cv2
import numpy as np
from PIL import Image

def build_ka_augmentation(seed: int | None = None) -> A.Compose:
    rotation = A.Affine(
        rotate=(-6.0, 6.0),
        fit_output=True,
        interpolation=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_REPLICATE,
        p=1.0,
    )

    # Leave room for translation when the original crop is tight.
    shift = A.Affine(
        scale=(0.92, 0.94),
        keep_ratio=True,
        translate_percent={
            "x": (-0.025, 0.025),
            "y": (-0.025, 0.025),
        },
        fit_output=False,
        interpolation=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_REPLICATE,
        p=1.0,
    )

    lighting = A.RandomBrightnessContrast(
        brightness_range=(-0.08, 0.08),
        contrast_range=(-0.05, 0.05),
        p=1.0,
    )

    image_degradation = A.OneOf(
        [
            A.GaussNoise(
                std_range=(0.008, 0.025),
                per_channel=False,
                p=0.8,
            ),
            A.GaussianBlur(
                blur_range=(3, 3),
                sigma_range=(0.35, 0.65),
                p=0.2,
            ),
        ],
        p=0.30,
    )

    return A.Compose(
        [
            A.OneOf([rotation, shift, lighting], p=1.0),
            image_degradation,
        ],
        seed=seed,
        strict=True,
    )


def augment_ka_image(
    image: Image.Image,
    transform: A.Compose,
) -> Image.Image:
    rgb_pixels: np.ndarray = np.asarray(image.convert("RGB"))
    augmented_pixels: np.ndarray = transform(image=rgb_pixels)["image"]
    return Image.fromarray(augmented_pixels)
