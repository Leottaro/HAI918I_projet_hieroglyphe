from bisect import bisect_right
from dataclasses import dataclass
from math import atan2, degrees
from typing import Literal

import cv2
import numpy as np

from pretreatment import (
    ADAPTIVE_THRESHOLD_OFFSET,
    CropBox,
    ThresholdMethod,
    has_ka_strokes,
    sample_region_points,
    seuil_image,
)


MIN_STROKE_PIXELS = 8
MIN_STROKE_LENGTH = 7
MIN_KA_SIZE = 12
PARALLEL_ARM_SCORE = 1.20
CROP_PADDING_FRACTION = 0.08
FALLBACK_ADAPTIVE_OFFSET = 6
MIN_RELIEF_MATCH_SCORE = 1.25
StrokeKind = Literal["ka", "local_ka", "left", "right", "vertical", "base"]


@dataclass(frozen=True)
class KaCandidate:
    box: CropBox
    points: np.ndarray


@dataclass(frozen=True)
class _Stroke:
    box: CropBox
    mask: np.ndarray
    kind: StrokeKind
    arm_x: float
    tilt: float
    source_ids: frozenset[int]


# combine threshold methods and recover shapes whose strokes are broken or touch other marks
def find_ka_candidates_combined(
    rgb: np.ndarray, rng: np.random.Generator, preferred_method: ThresholdMethod,
) -> tuple[list[KaCandidate], bool]:
    second_method = ThresholdMethod.OTSU if preferred_method is ThresholdMethod.ADAPTIVE else ThresholdMethod.ADAPTIVE
    candidates = find_ka_candidates(rgb, rng, preferred_method)
    for candidate in find_ka_candidates(rgb, rng, second_method):
        if not any(_overlaps(candidate.box, kept.box) for kept in candidates):
            candidates.append(candidate)
    retried = not candidates
    if retried:
        candidates = find_ka_candidates(
            rgb, rng, ThresholdMethod.ADAPTIVE, adaptive_offset=FALLBACK_ADAPTIVE_OFFSET
        )
    _add_relief_candidates(rgb, rng, candidates)
    return candidates, retried


# find complete or reconstructed Ka in the cleaned image at its original resolution
def find_ka_candidates(
    rgb: np.ndarray,
    rng: np.random.Generator,
    method: ThresholdMethod,
    *,
    adaptive_offset: int = ADAPTIVE_THRESHOLD_OFFSET,
) -> list[KaCandidate]:
    binary = seuil_image(rgb, method=method, adaptive_offset=adaptive_offset)
    masks = binary, 255 - binary
    matches = _find_glyphs(masks, rng)
    if not any(quality > PARALLEL_ARM_SCORE for quality, _ in matches):
        # retry inside the image when the photo frame joins otherwise separate strokes
        for fraction in (0.025, 0.075):
            offset = round(min(binary.shape) * fraction)
            if offset < 2:
                continue
            inner_masks = (masks[0][offset:-offset, offset:-offset], masks[1][offset:-offset, offset:-offset])
            inner_matches = _find_glyphs(inner_masks, rng, offset=offset)
            strong_matches = [match for match in inner_matches if match[0] > PARALLEL_ARM_SCORE]
            if strong_matches:
                matches.extend(strong_matches)
                break
            if not matches:
                matches = inner_matches

    height, width = binary.shape
    kept: list[KaCandidate] = []
    for _, candidate in sorted(matches, key=lambda item: item[0], reverse=True):
        if not any(_overlaps(candidate.box, other.box) for other in kept):
            kept.append(candidate)

    return [_pad_candidate(candidate, width, height) for candidate in kept]


def _pad_candidate(candidate: KaCandidate, width: int, height: int) -> KaCandidate:
    left, top, right, bottom = candidate.box
    margin = round(max(right - left, bottom - top) * CROP_PADDING_FRACTION)
    box = (
        max(0, left - margin), max(0, top - margin),
        min(width, right + margin), min(height, bottom + margin),
    )
    return KaCandidate(box, candidate.points)


# compare unpadded boxes so that nearby distinct symbols keep separate crops
def _overlaps(first: CropBox, second: CropBox) -> bool:
    ax, ay, ar, ab = first
    bx, by, br, bb = second
    shared = max(0, min(ar, br) - max(ax, bx)) * max(0, min(ab, bb) - max(ay, by))
    union = (ar - ax) * (ab - ay) + (br - bx) * (bb - by) - shared
    return shared >= 0.60 * union


# bridge short gaps along each direction, then keep long strokes of any thickness
def _relief_stroke_mask(foreground: np.ndarray) -> np.ndarray:
    length = min(foreground.shape)
    masks: list[np.ndarray] = []
    for vertical in (True, False):
        gap = max(3, 2 * (round(length * (0.02 if vertical else 0.028)) // 2) + 1)
        stroke = max(3, 2 * (round(length * (0.23 if vertical else 0.20)) // 2) + 1)
        gap_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, gap) if vertical else (gap, 3))
        stroke_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, stroke) if vertical else (stroke, 1))
        closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, gap_kernel)
        continuous = cv2.morphologyEx(closed, cv2.MORPH_OPEN, stroke_kernel)

        # a one-pixel line needs a closing kernel that does not require lateral support
        cross_section = np.ones((1, 3) if vertical else (3, 1), dtype=np.uint8)
        broad = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, cross_section)
        thin = foreground & ~broad
        gap_line = np.ones((gap, 1) if vertical else (1, gap), dtype=np.uint8)
        thin_closed = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, gap_line)
        masks.append(continuous | cv2.morphologyEx(thin_closed, cv2.MORPH_OPEN, stroke_kernel))
    return masks[0] | masks[1]


# a nearby attachment can stay in the crop when it belongs to the original foreground
def _include_relief_attachment(
    box: CropBox, component_ids: np.ndarray, stats: np.ndarray,
) -> CropBox:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    labels, counts = np.unique(component_ids, return_counts=True)
    for label, count in zip(labels, counts, strict=True):
        if label == 0 or count < max(3, 0.45 * len(component_ids)):
            continue
        x, y, w, h, _ = map(int, stats[label])
        if (
            bottom + 0.08 * height <= y + h <= bottom + 0.95 * height
            and x >= left - 0.42 * width and x + w <= right + 0.42 * width
            and top - 0.12 * height <= y <= top + 0.22 * height
        ):
            return min(left, x), min(top, y), max(right, x + w), y + h
    return box


def _add_relief_candidates(
    rgb: np.ndarray, rng: np.random.Generator, candidates: list[KaCandidate],
) -> None:
    binary = seuil_image(rgb, method=ThresholdMethod.ADAPTIVE)
    dark = 255 - binary
    height, width = binary.shape
    size = min(height, width)
    has_large_box = any(r - l >= 0.78 * width and b - t >= 0.75 * height for l, t, r, b in (c.box for c in candidates))

    matches = _find_glyphs((_relief_stroke_mask(dark),), rng)
    if matches:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        for score, candidate in sorted(matches, key=lambda item: item[0], reverse=True):
            left, top, right, bottom = candidate.box
            if score < MIN_RELIEF_MATCH_SCORE or min(right - left, bottom - top) < 0.13 * size:
                continue
            x, y = candidate.points.astype(int).T
            component_ids = labels[y, x]
            points = candidate.points[component_ids != 0]
            if len(points) < 3:
                continue
            box = _include_relief_attachment(candidate.box, component_ids, stats)
            crop = _pad_candidate(KaCandidate(box, points), width, height)
            if not any(_overlaps(crop.box, current.box) for current in candidates):
                candidates.append(crop)

    if has_large_box:
        _add_local_relief_candidates(binary, rng, candidates)
    _add_directional_arm_candidates(dark, rng, candidates)
    # recover thinner or broken strokes after the stricter candidates have been kept
    _add_directional_arm_candidates(dark, rng, candidates, allow_thin_strokes=True)


# keep long runs along one axis so crossing marks do not join all the strokes
def _directional_line_mask(
    foreground: np.ndarray, gap: int, length: int, *, vertical: bool,
) -> np.ndarray:
    gap_shape = (gap, 1) if vertical else (1, gap)
    line_shape = (length, 1) if vertical else (1, length)
    closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones(gap_shape, dtype=np.uint8))
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones(line_shape, dtype=np.uint8))


# look for a narrow horizontal band near both arm ends and keep only original foreground pixels
def _directional_base(
    dark: np.ndarray, horizontal: np.ndarray, left: _Stroke, right: _Stroke, height: int,
    *, allow_thin_strokes: bool = False,
) -> tuple[float, int, np.ndarray] | None:
    left_end, right_end = left.box[3], right.box[3]
    start = max(0, max(left_end, right_end) - round(0.21 * height))
    stop = min(dark.shape[0], min(left_end, right_end) + round(0.18 * height) + 1)
    x0, x1 = round(left.arm_x), round(right.arm_x) + 1
    baseline = (left_end + right_end) / 2
    band_height = max(1, round(0.05 * height))
    min_coverage = 0.74 if allow_thin_strokes else 0.78
    best: tuple[float, int, np.ndarray] | None = None
    for y in range(start, stop):
        end = min(stop, y + band_height)
        band = horizontal[y:end, x0:x1] != 0
        coverage = float(band.any(axis=0).mean())
        if coverage < min_coverage:
            continue
        original = band & (dark[y:end, x0:x1] != 0)
        density = float(original.mean())
        # a thin base can cover most columns while filling little of the band
        if allow_thin_strokes:
            if original.any(axis=0).mean() < 0.68:
                continue
        elif density < 0.23:
            continue
        distance = abs((y + end - 1) / 2 - baseline) / height
        score = coverage + 0.35 * density - 0.80 * distance
        if best is None or score > best[0]:
            best = score, y, original
    return best


# recover pairs of upright cores even when their original components include surrounding marks
def _add_directional_arm_candidates(
    dark: np.ndarray, rng: np.random.Generator, candidates: list[KaCandidate],
    *, allow_thin_strokes: bool = False,
) -> None:
    height, width = dark.shape
    size = min(height, width)
    vertical_gap_fraction = 0.028 if allow_thin_strokes else 0.02
    vertical_gap = max(3, round(vertical_gap_fraction * size) | 1)
    vertical = _directional_line_mask(dark, vertical_gap, max(3, round(0.23 * size) | 1), vertical=True)
    arms = [
        stroke for stroke in _find_strokes(vertical)
        if stroke.kind == "vertical"
        and abs(stroke.tilt) <= 20
        and (
            allow_thin_strokes
            or np.median(stroke.mask.sum(axis=1)) >= max(2, 0.025 * stroke.mask.shape[0])
        )
    ]
    if len(arms) < 2:
        return
    horizontal_gap = max(3, round(0.02 * size) | 1)
    horizontal = _directional_line_mask(dark, horizontal_gap, max(3, round(0.19 * size) | 1), vertical=False)
    arms.sort(key=lambda stroke: stroke.arm_x)
    positions = [stroke.arm_x for stroke in arms]
    max_height = max(stroke.mask.shape[0] for stroke in arms)
    matches: list[tuple[float, KaCandidate]] = []
    for i, left in enumerate(arms):
        stop = bisect_right(positions, left.arm_x + 1.45 * max_height)
        for right in arms[i + 1:stop]:
            lx, lt, lr, lb = left.box
            rx, rt, rr, rb = right.box
            left_height, right_height = lb - lt, rb - rt
            arm_height = max(left_height, right_height)
            mean_height = (left_height + right_height) / 2
            spacing_ratio = (right.arm_x - left.arm_x) / mean_height
            top_gap = abs(lt - rt)
            if (
                not 0.68 <= spacing_ratio <= 1.45
                or min(left_height, right_height) < 0.67 * arm_height
                or top_gap > 0.36 * arm_height
                or abs(lb - rb) > 0.23 * arm_height
                or abs(left.tilt - right.tilt) > 14
            ):
                continue
            base = _directional_base(
                dark, horizontal, left, right, arm_height, allow_thin_strokes=allow_thin_strokes,
            )
            if base is None:
                continue
            base_score, base_y, base_mask = base
            # limit the part of the crop contributed by a one-sided extension
            top = max(min(lt, rt), max(lt, rt) - round(0.16 * arm_height))
            bottom = max(lb, rb, base_y + base_mask.shape[0])
            box = (lx, top, rr, bottom)
            if min(rr - lx, bottom - top) < MIN_KA_SIZE:
                continue
            # sample the original arm pixels and base without using the filled gaps
            points: list[np.ndarray] = []
            for x, y, r, b, arm in ((lx, lt, lr, lb, left), (rx, rt, rr, rb, right)):
                start = max(top, y)
                foreground = arm.mask[start - y:] & (dark[start:b, x:r] != 0)
                # make sure the original foreground supports most of each bridged arm
                if allow_thin_strokes and foreground.any(axis=1).mean() < 0.68:
                    break
                points.append(sample_region_points(foreground, rng) + (x, start))
            if len(points) != 2:
                continue
            points.append(sample_region_points(base_mask, rng) + (round(left.arm_x), base_y))
            crop = _pad_candidate(KaCandidate(box, np.concatenate(points)), width, height)
            score = base_score - 0.36 * abs(spacing_ratio - 1) - 0.25 * top_gap / arm_height
            matches.append((score, crop))

    for _, crop in sorted(matches, key=lambda item: item[0], reverse=True):
        if not any(_overlaps(crop.box, current.box) for current in candidates):
            candidates.append(crop)


# an oversized box may contain several small glyphs that are clearer in local windows
def _add_local_relief_candidates(
    binary: np.ndarray, rng: np.random.Generator, candidates: list[KaCandidate],
) -> None:
    height, width = binary.shape
    window_width, window_height = round(0.60 * width), round(0.55 * height)
    margin_x, margin_y = round(0.045 * width), round(0.045 * height)
    for y in (margin_y, height - margin_y - window_height):
        for x in (margin_x, width - margin_x - window_width):
            region = binary[y:y + window_height, x:x + window_width]
            for score, candidate in _find_glyphs((region, 255 - region), rng):
                left, top, right, bottom = candidate.box
                if score < MIN_RELIEF_MATCH_SCORE or min(right - left, bottom - top) < 0.15 * min(height, width):
                    continue
                box = (left + x, top + y, right + x, bottom + y)
                crop = _pad_candidate(KaCandidate(box, candidate.points + (x, y)), width, height)
                if not any(_overlaps(crop.box, current.box) or _contains_crop(crop.box, current.box)
                           for current in candidates):
                    candidates.append(crop)


def _contains_crop(outer: CropBox, inner: CropBox) -> bool:
    left, top, right, bottom = outer
    inner_left, inner_top, inner_right, inner_bottom = inner
    return left <= inner_left and top <= inner_top and right >= inner_right and bottom >= inner_bottom


# use projection coverage to recognize the common Ka and fragment shapes
def _stroke_kind(mask: np.ndarray) -> tuple[StrokeKind, float] | None:
    height, width = mask.shape
    upper = mask[:max(1, 2 * height // 3)]
    lower = mask[2 * height // 3:]
    if min(height, width) >= MIN_KA_SIZE and has_ka_strokes(mask, coverage=0.72):
        middle_up = mask[:max(1, height // 5), width // 3:width - width // 3]
        if np.any(middle_up, axis=0).mean() < 0.65:
            return "ka", width / 2

    _, xs = np.nonzero(upper)
    arm_x = float(np.median(xs))
    left = np.any(upper[:, :max(1, width // 3)], axis=1).mean()
    right = np.any(upper[:, -max(1, width // 3):], axis=1).mean()
    foot = np.any(lower, axis=0).mean()
    if width >= 6 and height >= MIN_STROKE_LENGTH and foot >= 0.62:
        if left >= 0.70 and right <= 0.35 and arm_x < 0.40 * width:
            return "left", arm_x
        if right >= 0.70 and left <= 0.35 and arm_x >= 0.60 * width:
            return "right", arm_x

    ys, xs = np.nonzero(mask)
    if height >= 1.7 * width:
        # reject bent fragments whose pixels stray far from a single arm
        if np.percentile(np.abs(xs - np.median(xs)), 90) <= 0.21 * height:
            return "vertical", arm_x
    if width >= 1.8 * height and np.percentile(np.abs(ys - np.median(ys)), 90) <= 0.20 * width:
        return "base", width / 2
    return None


# recover the U-shaped span when a crack extends just one arm above or below it
def _trim_arm_extensions(mask: np.ndarray) -> tuple[int, np.ndarray] | None:
    height, width = mask.shape
    if min(height, width) < MIN_KA_SIZE:
        return None
    third = width // 3
    left_rows = mask[:, :third].any(axis=1)
    right_rows = mask[:, -third:].any(axis=1)
    shared_rows = np.flatnonzero(left_rows & right_rows)
    if shared_rows.size == 0:
        return None
    start, stop = int(shared_rows[0]), int(shared_rows[-1]) + 1
    if (start == 0 and stop == height) or stop - start < max(MIN_KA_SIZE, height / 2):
        return None

    # a centered cap, such as the top of a ring, does not extend either arm
    one_arm = left_rows ^ right_rows
    for fringe in (one_arm[:start], one_arm[stop:]):
        if fringe.size and fringe.mean() < 0.65:
            return None

    trimmed = mask[start:stop]
    shape = _stroke_kind(trimmed)
    if shape is not None and shape[0] == "ka":
        return start, trimmed
    return None


# a Ka with a lower attachment can have its horizontal bar above the bottom third
def _upper_ka_mask(mask: np.ndarray) -> np.ndarray | None:
    height, width = mask.shape
    if min(height, width) < MIN_KA_SIZE:
        return None
    third = width // 3
    center_bar = mask[:, third:-third].mean(axis=1) >= 0.60
    bar_ends = np.flatnonzero(center_bar & ~np.r_[center_bar[1:], False]) + 1
    for end in bar_ends:
        if not 0.55 * height <= end <= 0.88 * height:
            continue
        upper = mask[:end]
        shape = _stroke_kind(upper)
        if shape is None or shape[0] != "ka":
            continue
        # keep the attachment in the crop and sample only the confirmed U
        prompt_mask = np.zeros_like(mask)
        prompt_mask[:end] = upper
        return prompt_mask
    return None


def _find_strokes(binary: np.ndarray) -> list[_Stroke]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    height, width = binary.shape
    border_margin = max(1, round(0.025 * min(height, width)))
    strokes: list[_Stroke] = []
    for region_id, values in enumerate(stats[1:], start=1):
        x, y, w, h, area = map(int, values)
        if area < MIN_STROKE_PIXELS or max(w, h) < MIN_STROKE_LENGTH:
            continue
        borders = sum((
            x <= border_margin, y <= border_margin,
            x + w >= width - border_margin, y + h >= height - border_margin,
        ))
        if borders >= 3 and area >= binary.size * 0.45:
            continue
        mask = labels[y:y + h, x:x + w] == region_id
        shape = _stroke_kind(mask)
        if shape is None:
            trimmed = _trim_arm_extensions(mask)
            if trimmed is not None:
                offset, mask = trimmed
                y += offset
                h = mask.shape[0]
                shape = "ka", w / 2
        if shape is None or shape[0] in {"left", "right"}:
            upper_ka = _upper_ka_mask(mask)
            if upper_ka is not None:
                mask = upper_ka
                shape = "local_ka", w / 2
        if shape is not None:
            kind, arm_x = shape
            tilt = 0.0
            if kind == "vertical":
                tilt = _vertical_tilt(mask)
            elif kind in {"left", "right"}:
                # exclude the foot when measuring the upright part of an L
                radius = max(3, round(h * 0.20))
                center = round(arm_x)
                upper_arm = mask[:max(1, 2 * h // 3), max(0, center - radius):center + radius + 1]
                tilt = _vertical_tilt(upper_arm)
            strokes.append(_Stroke((x, y, x + w, y + h), mask, kind, x + arm_x, tilt, frozenset({region_id})))
    return strokes


# fit a line to the stroke and measure its tilt from the vertical
def _vertical_tilt(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if ys.size == 0 or ys[0] == ys[-1]:
        return 90.0
    points = np.column_stack((xs, ys)).astype(np.float32)
    vx, vy, _, _ = map(float, cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel())
    angle = degrees(atan2(vx, vy))
    return (angle + 90) % 180 - 90


# keep an alternate arm when a short break separates two aligned fragments
def _join_arm_fragments(arms: list[_Stroke]) -> list[_Stroke]:
    joined: list[_Stroke] = []
    for upper in arms:
        ux, uy, ur, ub = upper.box
        height = ub - uy
        if upper.kind != "vertical" or abs(upper.tilt) > 20:
            continue
        best: tuple[float, _Stroke] | None = None
        for lower in arms:
            lx, ly, lr, lb = lower.box
            shorter = min(height, lb - ly)
            gap = ly - ub
            x_delta = abs(lower.arm_x - upper.arm_x)
            if (
                ly <= uy or lb <= ub or shorter < 0.22 * height
                or not -0.16 * shorter <= gap <= max(4, 0.12 * height)
                or x_delta > max(4, 0.10 * height)
                or abs(upper.tilt - lower.tilt) > 15
            ):
                continue
            # look at the two ends nearest the break, not the horizontal foot below it
            band = max(2, round(0.15 * shorter))
            _, end_x = np.nonzero(upper.mask[-band:])
            _, start_x = np.nonzero(lower.mask[:band])
            end_gap = abs(ux + np.median(end_x) - lx - np.median(start_x))
            if end_gap <= max(4, 0.10 * height):
                cost = abs(gap) + x_delta + end_gap
                if best is None or cost < best[0]:
                    best = cost, lower
        if best is None:
            continue
        _, lower = best
        lx, ly, lr, lb = lower.box
        left, right = min(ux, lx), max(ur, lr)
        mask = np.zeros((lb - uy, right - left), dtype=bool)
        mask[:height, ux - left:ur - left] = upper.mask
        mask[ly - uy:, lx - left:lr - left] |= lower.mask
        joined.append(_Stroke((left, uy, right, lb), mask, lower.kind,
                              (upper.arm_x + lower.arm_x) / 2, upper.tilt,
                              upper.source_ids | lower.source_ids))
    return joined


# a short bend can look like an L even when the component is mostly a vertical arm
def _can_be_vertical(stroke: _Stroke) -> bool:
    left, top, right, bottom = stroke.box
    return stroke.kind == "vertical" or bottom - top >= 2.8 * (right - left)


# a broken arm may still connect to much of the horizontal base
def _has_partial_base(left: _Stroke, right: _Stroke, height: int) -> bool:
    start = round(left.arm_x)
    stop = round(right.arm_x) + 1
    baseline = (left.box[3] + right.box[3]) / 2
    supports: list[np.ndarray] = []
    for arm in (left, right):
        x, y, r, b = arm.box
        y0 = max(y, round(baseline - 0.12 * height))
        y1 = min(b, round(baseline + 0.12 * height))
        x0, x1 = max(x, start), min(r, stop)
        support = np.zeros(stop - start, dtype=bool)
        if y0 < y1 and x0 < x1:
            support[x0 - start:x1 - start] = arm.mask[y0 - y:y1 - y, x0 - x:x1 - x].any(axis=0)
        supports.append(support)
    first, second = supports
    return max(first.mean(), second.mean()) >= 0.55 and (first | second).mean() >= 0.73


# use the arm height as the reference for gaps and alignment
def _match_arms(
    left: _Stroke, right: _Stroke, bases: list[_Stroke],
) -> tuple[float, tuple[_Stroke, ...]] | None:
    _, ly, lr, lb = left.box
    rx, ry, _, rb = right.box
    height = max(lb - ly, rb - ry)
    spacing = right.arm_x - left.arm_x
    bottom_gap = abs(lb - rb)
    if (
        not 0.30 * height <= spacing <= 2.0 * height
        or abs(ly - ry) > 0.42 * height
        or bottom_gap > 0.30 * height
        or min(lb - ly, rb - ry) < 0.52 * height
    ):
        return None

    if left.kind != "right" and right.kind != "left":
        baseline = (lb + rb) / 2
        for base in bases:
            bx, by, br, bb = base.box
            coverage = min(br, right.arm_x) - max(bx, left.arm_x)
            if abs((by + bb) / 2 - baseline) <= 0.23 * height and coverage >= 0.65 * spacing:
                return 1.75 - bottom_gap / height, (left, right, base)

        # inward-facing L feet can provide the base even with a gap between them
        left_reach = lr - left.arm_x if left.kind == "left" else 0
        right_reach = right.arm_x - rx if right.kind == "right" else 0
        if (
            left_reach + right_reach >= 0.45 * spacing
            and rx - lr <= 0.52 * height
            and lr <= right.arm_x + 0.15 * spacing
            and rx >= left.arm_x - 0.15 * spacing
        ):
            return 1.55 - bottom_gap / height, (left, right)

    # two aligned arms can still suggest Ka when the horizontal base is missing
    if _can_be_vertical(left) and _can_be_vertical(right):
        mean_height = ((lb - ly) + (rb - ry)) / 2
        spacing_ratio = spacing / mean_height
        endpoint_offset = max(abs(ly - ry), bottom_gap) / mean_height
        angle_difference = abs(left.tilt - right.tilt)
        if (
            0.65 <= spacing_ratio <= 1.25
            and endpoint_offset <= 0.20
            and min(lb - ly, rb - ry) >= 0.80 * height
            and max(abs(left.tilt), abs(right.tilt)) <= 20
            and angle_difference <= 10
        ):
            quality = PARALLEL_ARM_SCORE - 0.25 * abs(spacing_ratio - 1) - 0.20 * endpoint_offset
            return quality, (left, right)
        if (
            0.40 <= spacing / height <= 1.25
            and min(lb - ly, rb - ry) >= 0.60 * height
            and max(abs(left.tilt), abs(right.tilt)) <= 25
            and angle_difference <= 18
            and _has_partial_base(left, right, height)
        ):
            quality = PARALLEL_ARM_SCORE - 0.05 - 0.25 * bottom_gap / height
            return quality, (left, right)
    return None


# produce crops only for complete U shapes or fragments that form one together
def _find_glyphs(
    masks: tuple[np.ndarray, ...],
    rng: np.random.Generator,
    *,
    offset: int = 0,
) -> list[tuple[float, KaCandidate]]:
    candidates: list[tuple[float, KaCandidate]] = []
    for mask in masks:
        strokes = _find_strokes(mask)
        groups: list[tuple[float, tuple[_Stroke, ...]]] = [
            (2.0 if stroke.kind == "ka" else 1.8, (stroke,))
            for stroke in strokes if stroke.kind in {"ka", "local_ka"}
        ]
        arms = [s for s in strokes if s.kind in {"left", "right", "vertical"}]
        arms.extend(_join_arm_fragments(arms))
        arms.sort(key=lambda s: s.arm_x)
        bases = [stroke for stroke in strokes if stroke.kind == "base"]
        positions = [arm.arm_x for arm in arms]
        max_height = max((arm.box[3] - arm.box[1] for arm in arms), default=0)
        matches: list[tuple[float, tuple[_Stroke, ...]]] = []
        for index, left in enumerate(arms):
            if left.kind == "right" and not _can_be_vertical(left):
                continue
            # no right arm beyond this horizontal range can meet the spacing rule
            stop = bisect_right(positions, left.arm_x + 2.0 * max_height)
            for right in arms[index + 1:stop]:
                if (right.kind != "left" or _can_be_vertical(right)) and left.source_ids.isdisjoint(right.source_ids):
                    match = _match_arms(left, right, bases)
                    if match is not None:
                        matches.append(match)

        used_left_arms: set[int] = set()
        used_right_arms: set[int] = set()
        used_bases: set[int] = set()
        for quality, parts in sorted(matches, key=lambda item: item[0], reverse=True):
            left, right, *base_parts = parts
            base_sources = set().union(*(part.source_ids for part in base_parts))
            # a middle arm may back one hypothesis to its left and one to its right
            if (
                left.source_ids & (used_left_arms | used_bases)
                or right.source_ids & (used_right_arms | used_bases)
                or base_sources & (used_left_arms | used_right_arms | used_bases)
            ):
                continue
            groups.append((quality, parts))
            used_left_arms.update(left.source_ids)
            used_right_arms.update(right.source_ids)
            used_bases.update(base_sources)

        for quality, parts in groups:
            left, top, right, bottom = zip(*(part.box for part in parts))
            x0, y0, x1, y1 = min(left), min(top), max(right), max(bottom)
            if min(x1 - x0, y1 - y0) < MIN_KA_SIZE:
                continue
            box = (x0 + offset, y0 + offset, x1 + offset, y1 + offset)
            points = np.concatenate([
                sample_region_points(part.mask, rng) + np.array(part.box[:2], dtype=np.float32) + offset
                for part in parts
            ])
            candidates.append((quality, KaCandidate(box, points)))
    return candidates
