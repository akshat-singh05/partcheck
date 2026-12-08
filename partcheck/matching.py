"""Local pose search: where, how rotated and how large is a part near its expected position?

Conventions: ``dx, dy`` is the displacement of the part centre (found minus
expected, in full-resolution pixels, y pointing down); ``angle`` is in degrees,
counter-clockwise on screen; ``scale`` is found size over expected size.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from partcheck.config import MatchConfig
from partcheck.masks import Part


@dataclass
class Pose:
    """Best match of a part template."""

    score: float
    dx: float = 0.0
    dy: float = 0.0
    angle: float = 0.0
    scale: float = 1.0
    identity_score: float = 0.0  # score at the expected position, unrotated


@dataclass(frozen=True)
class Window:
    """Square search geometry around a part, shared by all matchers.

    ``area`` is the searched square in image coordinates, ``half``/``radius`` the
    template half-size and search radius, ``s`` the working scale.
    """

    x0: int
    y0: int
    side: int
    half: int
    radius: int
    s: float
    radius_s: int
    center: tuple[float, float]  # part centre in image coordinates

    @property
    def pivot_s(self) -> tuple[float, float]:
        """Part centre inside the resized area."""
        return (self.center[0] - self.x0) * self.s, (self.center[1] - self.y0) * self.s

    @property
    def template_slice(self) -> tuple[slice, slice]:
        end = int(round(self.side * self.s)) - self.radius_s
        return slice(self.radius_s, end), slice(self.radius_s, end)


def make_window(part: Part, cfg: MatchConfig, image_scale: float, working_diameter: int | None = None) -> Window:
    """Search window for ``part``; ``image_scale`` is image width / 4032."""
    diameter = max(part.diameter, 8.0)
    half = int(np.ceil(diameter * cfg.window_frac)) + 2
    radius = int(round(max(cfg.min_search_px * image_scale, cfg.search_frac * diameter)))
    if part.kind == "structure":  # large rigid body: a small search is enough
        radius = int(round(cfg.min_search_px * image_scale))
    s = min(1.0, (working_diameter or cfg.working_diameter) / diameter)
    radius_s = max(3, int(round(radius * s)))
    radius = int(round(radius_s / s))
    cx, cy = part.center
    x0, y0 = int(round(cx)) - half - radius, int(round(cy)) - half - radius
    return Window(x0, y0, 2 * (half + radius) + 1, half, radius, s, radius_s, part.center)


def crop(image: np.ndarray, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    """Crop with edge replication when the box leaves the image."""
    h, w = image.shape[:2]
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x0 + width - w), max(0, y0 + height - h)
    piece = image[max(0, y0):min(h, y0 + height), max(0, x0):min(w, x0 + width)]
    if left or top or right or bottom:
        piece = cv2.copyMakeBorder(piece, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return piece


def area_of(image: np.ndarray, win: Window, resize: bool = True) -> np.ndarray:
    """The search area of ``image``, at working scale unless ``resize`` is False."""
    piece = crop(image, win.x0, win.y0, win.side, win.side)
    if not resize or win.s >= 1.0:
        return piece
    size = int(round(win.side * win.s))
    return cv2.resize(piece, (size, size), interpolation=cv2.INTER_AREA)


def mask_of(part: Part, win: Window, resize: bool = True) -> np.ndarray:
    """The part mask placed inside the search area (float 0..1)."""
    canvas = np.zeros((win.side, win.side), np.float32)
    bx0, by0, bx1, by1 = part.bbox
    ox, oy = bx0 - win.x0, by0 - win.y0
    sx0, sy0 = max(0, -ox), max(0, -oy)
    sx1 = min(bx1 - bx0, win.side - ox)
    sy1 = min(by1 - by0, win.side - oy)
    canvas[oy + sy0:oy + sy1, ox + sx0:ox + sx1] = part.mask[sy0:sy1, sx0:sx1]
    if resize and win.s < 1.0:
        size = int(round(win.side * win.s))
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return canvas


def masked_zncc(area: np.ndarray, template: np.ndarray, mask: np.ndarray, floor: float) -> np.ndarray:
    """Zero-mean normalised cross-correlation restricted to ``mask``.

    ``floor`` is the noise standard deviation (image units); it keeps featureless
    regions (bare or painted-over plate) from producing spurious high scores.
    """
    m = mask.astype(np.float32)
    n = float(m.sum())
    t = (template - float((template * m).sum()) / n) * m
    numerator = cv2.matchTemplate(area, t, cv2.TM_CCORR)
    s1 = cv2.matchTemplate(area, m, cv2.TM_CCORR)
    s2 = cv2.matchTemplate(area * area, m, cv2.TM_CCORR)
    variance = np.maximum(s2 - s1 * s1 / n, 0.0)
    penalty = n * floor * floor
    return numerator / np.sqrt((variance + penalty) * (float((t * t).sum()) + penalty))


def peak(response: np.ndarray) -> tuple[float, float, float]:
    """Maximum of a response map with parabolic sub-pixel refinement."""
    _, value, _, (x, y) = cv2.minMaxLoc(response)
    fx, fy = float(x), float(y)
    if 0 < x < response.shape[1] - 1:
        left, right = response[y, x - 1], response[y, x + 1]
        curvature = left - 2 * value + right
        if curvature < -1e-9:
            fx += float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
    if 0 < y < response.shape[0] - 1:
        up, down = response[y - 1, x], response[y + 1, x]
        curvature = up - 2 * value + down
        if curvature < -1e-9:
            fy += float(np.clip(0.5 * (up - down) / curvature, -0.5, 0.5))
    return float(value), fx, fy


def search_pose(reference: np.ndarray, test: np.ndarray, part: Part, win: Window, cfg: MatchConfig,
                rotate: bool, rescale: bool) -> Pose:
    """Find the reference appearance of ``part`` in ``test`` (both float gray in 0..1)."""
    ref_s, test_s = area_of(reference, win), area_of(test, win)
    mask_s = mask_of(part, win)
    inner = win.template_slice
    size = ref_s.shape[::-1]

    def evaluate(angle: float, scale: float) -> tuple[float, float, float, float]:
        if angle == 0.0 and scale == 1.0:
            template, mask = ref_s[inner], mask_s[inner]
        else:  # warp the whole area so that the template is filled with real neighbouring pixels
            m = cv2.getRotationMatrix2D(win.pivot_s, angle, scale)
            template = cv2.warpAffine(ref_s, m, size, borderMode=cv2.BORDER_REPLICATE)[inner]
            mask = cv2.warpAffine(mask_s, m, size)[inner]
        response = masked_zncc(test_s, template, mask > 0.5, cfg.noise_floor)
        value, x, y = peak(response)
        return value, (x - win.radius_s) / win.s, (y - win.radius_s) / win.s, float(
            response[win.radius_s, win.radius_s])

    value, dx, dy, identity = evaluate(0.0, 1.0)
    unrotated = best = (value, 0.0, 1.0, dx, dy)
    if rotate and value < cfg.identity_score:
        for step, span in ((cfg.coarse_angle_step, 180.0), (cfg.fine_angle_step, cfg.coarse_angle_step),
                           (cfg.fine_angle_step / 4, cfg.fine_angle_step)):
            centre = best[1]
            for angle in np.arange(centre - span, centre + span + 1e-6, step):
                wrapped = float((angle + 180.0) % 360.0 - 180.0)
                v, x, y, _ = evaluate(wrapped, 1.0)
                if v > best[0]:
                    best = (v, wrapped, 1.0, x, y)
        if best[0] - unrotated[0] < cfg.min_rotation_gain:
            best = unrotated  # rotation not observable (e.g. a symmetric part): do not invent one
    if rescale:
        scales = np.round(np.arange(cfg.scale_min, cfg.scale_max + 1e-6, cfg.scale_step), 4)
        results = [evaluate(best[1], float(sc)) for sc in scales]
        i = int(np.argmax([r[0] for r in results]))
        if results[i][0] > best[0]:
            refined = float(scales[i])
            if 0 < i < len(scales) - 1:
                left, mid, right = results[i - 1][0], results[i][0], results[i + 1][0]
                curvature = left - 2 * mid + right
                if curvature < -1e-9:
                    refined += float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5)) * cfg.scale_step
            best = (results[i][0], best[1], refined, results[i][1], results[i][2])

    score, angle, scale, dx, dy = best
    if win.s < 1.0 and part.kind != "structure":
        dx, dy = _refine_translation(reference, test, part, win, cfg, angle, scale, dx, dy)
    return Pose(float(score), float(dx), float(dy), float(angle), float(scale), identity)


def _refine_translation(reference: np.ndarray, test: np.ndarray, part: Part, win: Window, cfg: MatchConfig,
                        angle: float, scale: float, dx: float, dy: float) -> tuple[float, float]:
    """Polish the translation at full resolution in a few-pixel neighbourhood."""
    ref_full = area_of(reference, win, resize=False)
    mask_full = mask_of(part, win, resize=False)
    pivot = (win.center[0] - win.x0, win.center[1] - win.y0)
    m = cv2.getRotationMatrix2D(pivot, angle, scale)
    r = win.radius
    inner = slice(r, win.side - r)
    template = cv2.warpAffine(ref_full, m, (win.side, win.side), borderMode=cv2.BORDER_REPLICATE)[inner, inner]
    mask = cv2.warpAffine(mask_full, m, (win.side, win.side))[inner, inner] > 0.5
    reach = int(np.ceil(1.0 / win.s)) + 2
    ix, iy = int(round(dx)), int(round(dy))
    side = template.shape[0] + 2 * reach
    area = crop(test, win.x0 + r + ix - reach, win.y0 + r + iy - reach, side, side)
    value, x, y = peak(masked_zncc(area, template, mask, cfg.noise_floor))
    if abs(x - reach) >= reach - 0.5 or abs(y - reach) >= reach - 0.5:
        return dx, dy  # the peak sits on the border: keep the coarse estimate
    return ix + x - reach, iy + y - reach


def align_to_reference(image: np.ndarray, win: Window, pose: Pose) -> np.ndarray:
    """Resample the search area of ``image`` so the matched part sits at its expected pose."""
    full = area_of(image, win, resize=False)
    pivot = (win.center[0] - win.x0, win.center[1] - win.y0)
    m = cv2.getRotationMatrix2D(pivot, pose.angle, pose.scale)
    m[:, 2] += (pose.dx, pose.dy)
    return cv2.warpAffine(full, m, (win.side, win.side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
