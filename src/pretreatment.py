from enum import Enum

import cv2
import numpy as np
from PIL import Image


MIN_REGION_PIXELS: int = 5
MAX_COMPACT_NOISE_PIXELS: int = 40
MAX_NOISE_LENGTH_PX: int = 16
MAX_TEXTURE_FRAGMENT_LENGTH_PX: int = 32
MIN_TEXTURE_CORE_FRACTION: float = 0.60
MIN_STROKE_ASPECT_RATIO: float = 2.2
POINTS_PER_REGION: int = 5
DEFAULT_OUTPUT_SIZE: tuple[int, int] = (160, 160)
ADAPTIVE_THRESHOLD_OFFSET: int = 10
CropBox = tuple[int, int, int, int]


class ThresholdMethod(Enum):
    ADAPTIVE = "Adaptive"
    OTSU = "Otsu"


# binarize the image and remove small fragments
def seuil_image(
    rgb: np.ndarray,
    *,
    method: ThresholdMethod = ThresholdMethod.ADAPTIVE,
    adaptive_offset: int = ADAPTIVE_THRESHOLD_OFFSET,
) -> np.ndarray:
    return _remove_small_regions(binarize_image(rgb, method, adaptive_offset=adaptive_offset))


# threshold without discarding components that may form parts of a glyph
def binarize_image(
    rgb: np.ndarray, method: ThresholdMethod, *, adaptive_offset: int = ADAPTIVE_THRESHOLD_OFFSET,
) -> np.ndarray:
    gray: np.ndarray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # smooth the stone texture before thresholding
    blurred: np.ndarray = cv2.GaussianBlur(gray, (5, 5), 1.0)

    if method is ThresholdMethod.OTSU:
        # choose one threshold from the histogram of the whole image
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    else:
        # choose a local threshold with an odd window size
        window_size: int = round(min(gray.shape) / 4)
        block_size: int = max(3, min(101, 2 * (window_size // 2) + 1))
        binary = cv2.adaptiveThreshold(
            blurred,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=block_size,
            C=adaptive_offset,
        )

    return binary

# sample along a thin stroke or cover the five Ka zones
def sample_region_points(
    region_mask: np.ndarray, rng: np.random.Generator,
) -> np.ndarray:
    ys, xs = np.nonzero(region_mask)
    count = min(POINTS_PER_REGION, xs.size)
    if count == 0:
        return np.empty((0, 2), dtype=np.float32)

    # add a background border before measuring distance to the edge
    padded = np.pad(region_mask.astype(np.uint8), 1)
    distance_map = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_5)[1:-1, 1:-1]
    thickness = distance_map[ys, xs]
    coordinates = np.column_stack((xs, ys)).astype(np.float32)

    # use a rotated box so vertical, horizontal, and diagonal strokes work alike
    corners = cv2.boxPoints(cv2.minAreaRect(coordinates))
    sides = corners[1:3] - corners[:2]
    lengths = np.linalg.norm(sides, axis=1)
    long_side = int(lengths.argmax())
    if lengths[long_side] >= MIN_STROKE_ASPECT_RATIO * max(lengths[1 - long_side], 1.0):
        axis = sides[long_side] / lengths[long_side]
        return _sample_along_stroke(coordinates, thickness, axis, count, rng)

    # use relative positions so wide and narrow glyphs use the same five zones
    origin = coordinates.min(axis=0)
    span = np.maximum(coordinates.max(axis=0) - origin, 1)
    relative_positions = (coordinates - origin) / span
    x, y = relative_positions.T
    left, right = x < 0.35, x > 0.65
    center = ~(left | right)
    upper = y < 0.5
    # inset the targets from the bounding box edges
    near, far = 0.15, 0.85
    target_zones = (
        ((near, near), left & upper),
        ((far, near), right & upper),
        ((near, far), left & ~upper),
        ((far, far), right & ~upper),
        ((0.5, far), center & ~upper),
    )
    selected: list[int] = []
    for target, zone in target_zones:
        candidates = np.flatnonzero(zone)
        if candidates.size == 0:
            continue
        offset = relative_positions[candidates] - target
        local_thickness = thickness[candidates]
        # favor thicker stroke interiors near the target
        edge_penalty = 1 - local_thickness / local_thickness.max()
        costs = np.sum(offset * offset, axis=1) + 0.20 * edge_penalty
        best = candidates[costs == costs.min()]
        selected.append(int(rng.choice(best)))

    if len(selected) == count:
        return coordinates[selected]

    # fill missing zones with well-spaced points inside the available strokes
    weights_squared = (0.35 + 0.65 * thickness / thickness.max()) ** 2
    nearest_squared = np.full(xs.size, np.inf, dtype=np.float32)
    for index in range(count):
        if index == len(selected):
            scores = thickness if index == 0 else nearest_squared * weights_squared
            best = np.flatnonzero(scores == scores.max())
            selected.append(int(rng.choice(best)))
        offset = coordinates - coordinates[selected[index]]
        nearest_squared = np.minimum(nearest_squared, np.sum(offset * offset, axis=1))
    return coordinates[selected]


# divide the long axis into equal sections and sample near each section's center
def _sample_along_stroke(
    coordinates: np.ndarray,
    thickness: np.ndarray,
    axis: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    projected = coordinates @ axis
    start, end = projected.min(), projected.max()
    positions = (projected - start) / (end - start)
    available = np.ones(len(coordinates), dtype=bool)
    selected: list[int] = []
    for target in (np.arange(count) + 0.5) / count:
        distances = np.abs(positions - target)
        candidates = np.flatnonzero(available & (distances <= 0.5 / count))
        if candidates.size == 0:
            # use the nearest available stroke pixel if this section is empty
            nearest = distances[available].min()
            candidates = np.flatnonzero(available & (distances == nearest))
        local_thickness = thickness[candidates]
        edge_penalty = 1 - local_thickness / local_thickness.max()
        costs = (count * distances[candidates]) ** 2 + 0.20 * edge_penalty
        best = candidates[costs == costs.min()]
        index = int(rng.choice(best))
        selected.append(index)
        available[index] = False

    # put opposite ends first so reused negative points are spread out too
    return coordinates[[selected[0], selected[-1], *selected[1:-1]]]


# filter each region by its own size, geometry, and position
def _filter_region_ids(labels: np.ndarray, stats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = labels.shape
    x, y, w, h, areas = stats.T
    border_count = (
        (x == 0).astype(np.int8) + (y == 0) + (x + w == width) + (y + h == height)
    )
    background = (border_count >= 3) & (areas >= labels.size / 2)
    background[0] = True  # OpenCV reserves label 0 for the inverse of the current mask

    rejected = (areas < MIN_REGION_PIXELS) & ~background
    usable = ~background & ~rejected
    lengths = np.maximum(w, h)
    compact = (areas <= MAX_COMPACT_NOISE_PIXELS) & (lengths <= MAX_NOISE_LENGTH_PX)
    core_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for region_id in np.flatnonzero(usable & (lengths <= MAX_TEXTURE_FRAGMENT_LENGTH_PX)):
        left, top, w, h = stats[region_id, :4]
        region = (labels[top:top + h, left:left + w] == region_id).astype(np.uint8)
        _, (a, b), _ = cv2.minAreaRect(cv2.findNonZero(region))
        if max(a, b) >= MIN_STROKE_ASPECT_RATIO * max(min(a, b), 1.0) or has_ka_strokes(region):
            continue
        if compact[region_id]:
            rejected[region_id] = True
            continue
        # fine stone texture often has very few pixels with four foreground neighbors
        core = cv2.erode(region, core_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        core_fraction = cv2.countNonZero(core) / stats[region_id, cv2.CC_STAT_AREA]
        rejected[region_id] = core_fraction < MIN_TEXTURE_CORE_FRACTION
    return np.flatnonzero(rejected), np.flatnonzero(usable & ~rejected)


# protect thin U shapes that still have two arms and a continuous base
def has_ka_strokes(region: np.ndarray, *, coverage: float = 0.80) -> bool:
    height, width = region.shape
    if min(height, width) < 5:
        return False
    third = width // 3
    left_arm = np.any(region[:, :third], axis=1).mean()
    right_arm = np.any(region[:, -third:], axis=1).mean()
    base = np.any(region[2 * height // 3:, :], axis=0).mean()
    opening = region[:2 * height // 3, third:-third]
    return min(left_arm, right_arm, base) >= coverage and opening.mean() <= 0.30


# remove small spots and holes without erasing thin strokes with an opening
def _remove_small_regions(binary: np.ndarray) -> np.ndarray:
    cleaned = binary.copy()
    for mask, fill_value in ((binary, 0), (255 - binary, 255)):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        small_ids, _ = _filter_region_ids(labels, stats)
        small = np.zeros(len(stats), dtype=bool)
        small[small_ids] = True
        cleaned[small[labels]] = fill_value
    return cleaned


# prepare a cleaned binary image for the preview
def prepare_binary_preview(
    image: Image.Image,
    *,
    method: ThresholdMethod = ThresholdMethod.ADAPTIVE,
) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"))
    return Image.fromarray(seuil_image(rgb, method=method))


# crop from the RGB source, then prepare the crop for export or inference
def prepare_processed_image(
    image: Image.Image,
    crop_box: CropBox,
    output_size: tuple[int, int],
    rng: np.random.Generator,
    noise_std: float = 6.0,
) -> Image.Image:
    left, top, right, bottom = crop_box
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("Crop box must be a non-empty region inside the image")
    return resize_with_padding(image.crop(crop_box), output_size, rng, noise_std)


# keep the crop aspect ratio and fill the rest with a matching texture
def resize_with_padding(
    crop: Image.Image,
    output_size: tuple[int, int],
    rng: np.random.Generator,
    noise_std: float = 6.0,
) -> Image.Image:
    target_width, target_height = output_size
    if target_width <= 0 or target_height <= 0:
        raise ValueError("Output dimensions must be positive")
    if crop.width <= 0 or crop.height <= 0:
        raise ValueError("Crop dimensions must be positive")
    if noise_std < 0:
        raise ValueError("Background noise standard deviation cannot be negative")

    crop = crop.convert("RGB")
    scale: float = min(target_width / crop.width, target_height / crop.height)
    resized_width: int = min(target_width, max(1, round(crop.width * scale)))
    resized_height: int = min(target_height, max(1, round(crop.height * scale)))
    resized: Image.Image = crop.resize(
        (resized_width, resized_height), resample=Image.Resampling.LANCZOS
    )

    if resized.size == output_size:
        return resized

    result = _create_gaussian_background(crop, output_size, rng, noise_std)
    offset_x: int = (target_width - resized_width) // 2
    offset_y: int = (target_height - resized_height) // 2
    result.paste(resized, (offset_x, offset_y))
    return result


# use the median RGB border color as the center of the Gaussian texture
def _create_gaussian_background(
    crop: Image.Image,
    output_size: tuple[int, int],
    rng: np.random.Generator,
    noise_std: float,
) -> Image.Image:
    pixels: np.ndarray = np.array(crop)
    border_pixels: np.ndarray = np.concatenate(
        (pixels[0, :, :], pixels[-1, :, :], pixels[:, 0, :], pixels[:, -1, :]),
        axis=0,
    )
    background_color: np.ndarray = np.median(border_pixels, axis=0)
    width, height = output_size
    # apply the same noise to all channels so the padding keeps its color
    noise: np.ndarray = rng.normal(0.0, noise_std, size=(height, width, 1))
    background_pixels: np.ndarray = np.clip(
        background_color + noise, 0, 255
    ).astype(np.uint8)
    return Image.fromarray(background_pixels)
