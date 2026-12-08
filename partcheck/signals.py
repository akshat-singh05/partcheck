"""Independent pieces of evidence that a part is installed. Each is a pure function.

==============  ==================  =========================================================
signal          needs golden photo  question it answers
==============  ==================  =========================================================
golden          yes                 Does this spot still look like the known-good sample?
cad_edges       no                  Do the edge directions of the CAD render appear here?
outline         no                  Can the expected silhouette be traced in the photo?
contrast        no                  Does the spot differ from the bare surface around it?
peer            no                  Does it look like its identical siblings in this photo?
==============  ==================  =========================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from partcheck.matching import Pose, Window, align_to_reference, area_of, mask_of, peak
from partcheck.masks import Part

EDGE_SOFT_K = 60.0  # Sobel magnitude at which an edge counts as "half strength"
HIST_BINS = 24
HIST_RANGE = (-80.0, 120.0)


@dataclass
class Photo:
    """A photo with the derived channels every signal needs (computed once)."""

    rgb: np.ndarray
    lab: np.ndarray  # float32 OpenCV LAB (L 0..255, a/b offset by 128)
    gray: np.ndarray  # float32 0..1, contrast-normalised luminance
    gray8: np.ndarray  # uint8 version of ``gray``


def prepare_photo(rgb: np.ndarray) -> Photo:
    """Illumination normalisation: CLAHE on the L channel of LAB."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return Photo(rgb, lab.astype(np.float32), clahe.astype(np.float32) / 255.0, clahe)


# --------------------------------------------------------------------------- appearance


def _box(array: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return array[y0:y1, x0:x1]


def _eroded(mask: np.ndarray) -> np.ndarray:
    """Erode a little so that edge pixels do not dominate; keep the mask if it would vanish."""
    out = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return out if out.sum() > 0.3 * mask.sum() else mask


def relative_histogram(lightness: np.ndarray, mask: np.ndarray, surface_level: float) -> np.ndarray:
    """Histogram of lightness *relative to the surrounding surface* (illumination tolerant)."""
    values = np.clip(lightness[mask] - surface_level, HIST_RANGE[0], HIST_RANGE[1] - 1e-3)
    hist = np.histogram(values, bins=HIST_BINS, range=HIST_RANGE)[0].astype(np.float32)
    return hist / max(hist.sum(), 1.0)


def histogram_intersection(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.minimum(a, b).sum())


def surface_level(photo: Photo, ring_box: tuple[int, int, int, int], ring: np.ndarray) -> float:
    return float(np.median(_box(photo.lab, ring_box)[..., 0][ring]))


def appearance(photo: Photo, part: Part, ring_box: tuple[int, int, int, int], ring: np.ndarray
               ) -> tuple[np.ndarray, float]:
    """``(histogram, contrast)`` of the part region at its expected position.

    Contrast combines the colour difference to the surrounding surface with the
    extra texture inside the part. Bare or painted-over surface gives about zero.
    """
    level = surface_level(photo, ring_box, ring)
    mask = _eroded(part.mask)
    inside = _box(photo.lab, part.bbox)
    outside = _box(photo.lab, ring_box)[ring]
    delta = [float(np.median(inside[..., c][mask]) - np.median(outside[:, c])) for c in range(3)]
    colour = float(np.sqrt(delta[0] ** 2 + (2 * delta[1]) ** 2 + (2 * delta[2]) ** 2))
    texture = max(0.0, float(inside[..., 0][mask].std() - outside[:, 0].std()))
    return relative_histogram(inside[..., 0], mask, level), colour + texture


def peer_similarity(hist: np.ndarray, siblings: list[np.ndarray]) -> float:
    """Median similarity to identical parts elsewhere in the same photo."""
    return float(np.median([histogram_intersection(hist, s) for s in siblings]))


# --------------------------------------------------------------------------- golden sample


def golden_similarity(reference: Photo, test: Photo, part: Part, win: Window, pose: Pose,
                      ring_box: tuple[int, int, int, int], ring: np.ndarray) -> dict[str, float]:
    """SSIM and histogram similarity of the pose-compensated crop against the golden sample."""
    ref_crop = area_of(reference.gray, win)
    aligned = align_to_reference(test.gray, win, pose)
    if win.s < 1.0:
        aligned = cv2.resize(aligned, ref_crop.shape[::-1], interpolation=cv2.INTER_AREA)
    mask = mask_of(part, win) > 0.5
    _, ssim_map = structural_similarity(ref_crop, aligned, data_range=1.0, full=True, win_size=7)

    mask_full = mask_of(part, win, resize=False) > 0.5
    ref_l = area_of(reference.lab[..., 0], win, resize=False)
    test_l = align_to_reference(test.lab[..., 0], win, pose)
    h_ref = relative_histogram(ref_l, mask_full, surface_level(reference, ring_box, ring))
    h_test = relative_histogram(test_l, mask_full, surface_level(test, ring_box, ring))
    return {
        "zncc": pose.score,
        "ssim": float(ssim_map[mask].mean()),
        "hist": histogram_intersection(h_ref, h_test),
    }


# --------------------------------------------------------------------------- CAD structure


def _sobel(image: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma)
    return cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)


def cad_edge_template(cad_gray: np.ndarray, part: Part, win: Window, internal_weight: float
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Double-angle orientation image of the CAD edges belonging to ``part``.

    Colour is useless here (the render is dark teal, the part is silver), so only
    edge positions and directions are kept. Directions are stored as ``cos 2t``
    and ``sin 2t`` so that contrast polarity does not matter. The silhouette has
    weight 1; edges inside the render count ``internal_weight`` (lighting, texture
    and the arbitrary tightening angle of a bolt make them less reliable).
    """
    area = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(area_of(cad_gray, win))
    mask = (mask_of(part, win) > 0.5).astype(np.uint8)
    band = cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0
    outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    internal = (cv2.Canny(cv2.GaussianBlur(area, (0, 0), 1.4), 40, 100) > 0) & band
    cad_x, cad_y = _sobel(area, 0.8)
    mask_x, mask_y = _sobel(mask.astype(np.float32), 1.5)
    theta = np.arctan2(np.where(outline, mask_y, cad_y), np.where(outline, mask_x, cad_x))
    weight = np.where(outline, 1.0, np.where(internal, internal_weight, 0.0)).astype(np.float32)
    inner = win.template_slice
    return (np.cos(2 * theta) * weight)[inner].astype(np.float32), (np.sin(2 * theta) * weight)[inner].astype(
        np.float32)


def _orientation_field(gray8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = _sobel(gray8, 1.2)
    magnitude = cv2.magnitude(gx, gy)
    strength = magnitude / (magnitude + EDGE_SOFT_K)
    theta = np.arctan2(gy, gx)
    spread = lambda f: cv2.GaussianBlur(f.astype(np.float32), (0, 0), 1.5)  # +-2 px tolerance
    return spread(strength * np.cos(2 * theta)), spread(strength * np.sin(2 * theta))


def match_cad_edges(template: tuple[np.ndarray, np.ndarray], test: Photo, win: Window,
                    angles: np.ndarray) -> Pose:
    """Slide (and rotate) the CAD edge template over the photo. Score is in about -0.2..0.6."""
    field = _orientation_field(area_of(test.gray8, win))
    tc, ts = template
    count = float(np.sqrt(tc * tc + ts * ts).sum()) + 1e-6
    pivot = (win.pivot_s[0] - win.radius_s, win.pivot_s[1] - win.radius_s)
    best = Pose(-1.0)
    for angle in angles:
        if angle:
            m = cv2.getRotationMatrix2D(pivot, float(angle), 1.0)
            wc = cv2.warpAffine(tc, m, tc.shape[::-1])
            ws = cv2.warpAffine(ts, m, ts.shape[::-1])
            # rotating the picture by +a (screen CCW) turns every direction by -a in image coordinates
            c, s = np.cos(np.deg2rad(-2 * angle)), np.sin(np.deg2rad(-2 * angle))
            rc, rs = (wc * c - ws * s).astype(np.float32), (wc * s + ws * c).astype(np.float32)
        else:
            rc, rs = tc, ts
        response = (cv2.matchTemplate(field[0], rc, cv2.TM_CCORR) +
                    cv2.matchTemplate(field[1], rs, cv2.TM_CCORR)) / count
        value, x, y = peak(response)
        if value > best.score:
            best = Pose(value, (x - win.radius_s) / win.s, (y - win.radius_s) / win.s, float(angle))
    return best


def outline_support(test: Photo, part: Part, win: Window, pose: Pose, tolerance: int = 6) -> float:
    """Fraction of the expected silhouette that has a matching image edge close by.

    ``pose`` places the silhouette (found by the CAD edge matcher). A point counts
    when, within ``tolerance`` working pixels along its normal, there is a strong
    edge whose direction agrees with the normal to within 30 degrees.
    """
    mask = (mask_of(part, win) > 0.5).astype(np.uint8)
    if part.kind == "washer" and part.partner is not None:
        hull = cv2.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32))
        mask = np.zeros_like(mask)
        cv2.fillConvexPoly(mask, hull, 1)  # outer ring only; the inner edge belongs to the bolt
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    contour = max(contours, key=len)[:, 0, :].astype(np.float32)
    n = len(contour)
    idx = np.arange(0, n, max(1, n // 120))
    tangent = contour[(idx + 4) % n] - contour[(idx - 4) % n]
    normals = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-6
    m = cv2.getRotationMatrix2D(win.pivot_s, pose.angle, 1.0)
    points = contour[idx] @ m[:, :2].T + m[:, 2] + (pose.dx * win.s, pose.dy * win.s)
    normals = normals @ m[:, :2].T

    gx, gy = _sobel(area_of(test.gray8, win), 1.2)
    offsets = np.arange(-tolerance, tolerance + 1, dtype=np.float32)
    xs = (points[:, :1] + normals[:, :1] * offsets).astype(np.float32)
    ys = (points[:, 1:] + normals[:, 1:] * offsets).astype(np.float32)
    sx = cv2.remap(gx, xs, ys, cv2.INTER_LINEAR)
    sy = cv2.remap(gy, xs, ys, cv2.INTER_LINEAR)
    across = np.abs(sx * normals[:, :1] + sy * normals[:, 1:])
    agrees = (across > EDGE_SOFT_K) & (across > np.cos(np.deg2rad(30)) * np.hypot(sx, sy))
    return float(agrees.any(axis=1).mean())
