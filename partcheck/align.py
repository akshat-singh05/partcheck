"""Light alignment check and refinement.

The supplied photos, CAD render and mask share one camera pose, so nothing heavy
is needed. Two cheap corrections are estimated, logged, and applied **only if
they measurably improve the alignment score**:

* ``align_photo``: test photo -> golden photo (ORB features + RANSAC homography);
* ``register_cad``: CAD/mask -> photo (search for the box outline along its normals).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from partcheck.config import AlignConfig

log = logging.getLogger(__name__)


@dataclass
class Alignment:
    """Outcome of one alignment step."""

    method: str
    applied: bool
    score_before: float
    score_after: float
    residual_px: float
    shift_px: float
    homography: list[list[float]] | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def matrix(self) -> np.ndarray:
        return np.eye(3) if self.homography is None or not self.applied else np.array(self.homography)


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _masked_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    x, y = a[mask], b[mask]
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))


def _mean_corner_shift(h: np.ndarray, shape: tuple[int, int]) -> float:
    rows, cols = shape
    corners = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]).reshape(-1, 1, 2)
    return float(np.linalg.norm(cv2.perspectiveTransform(corners, h) - corners, axis=2).mean())


def align_photo(reference: np.ndarray, test: np.ndarray, region: np.ndarray, cfg: AlignConfig
                ) -> tuple[np.ndarray, Alignment]:
    """Align ``test`` (gray) to ``reference`` (gray) using features inside ``region``.

    Returns the homography that maps test pixels into the reference frame (identity
    when no improvement is found) and the report.
    """
    s = cfg.scale
    ref_s = cv2.resize(reference, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    test_s = cv2.resize(test, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    region_s = cv2.resize(region.astype(np.uint8), ref_s.shape[::-1], interpolation=cv2.INTER_NEAREST)
    grad_ref = _gradient_magnitude(ref_s)
    before = _masked_corr(grad_ref, _gradient_magnitude(test_s), region_s > 0)
    none = Alignment("orb-ransac", False, before, before, 0.0, 0.0)

    orb = cv2.ORB_create(nfeatures=cfg.orb_features, fastThreshold=7)
    k1, d1 = orb.detectAndCompute(ref_s, region_s)
    search = cv2.dilate(region_s, np.ones((31, 31), np.uint8))
    k2, d2 = orb.detectAndCompute(test_s, search)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        log.warning("alignment: not enough features, keeping the photo as it is")
        return np.eye(3), none
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 12:
        return np.eye(3), none
    dst = np.float32([k1[m.queryIdx].pt for m in matches]) / s
    src = np.float32([k2[m.trainIdx].pt for m in matches]) / s
    cv2.setRNGSeed(0)  # deterministic RANSAC
    h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_px)
    if h is None or inliers is None or inliers.sum() < 12:
        return np.eye(3), none
    keep = inliers[:, 0] > 0
    projected = cv2.perspectiveTransform(src[keep].reshape(-1, 1, 2), h)[:, 0]
    residual = float(np.median(np.linalg.norm(projected - dst[keep], axis=1)))
    shift = _mean_corner_shift(h, reference.shape)

    scale_m = np.diag([s, s, 1.0])
    warped = cv2.warpPerspective(test_s, scale_m @ h @ np.linalg.inv(scale_m), ref_s.shape[::-1],
                                 borderMode=cv2.BORDER_REPLICATE)
    after = _masked_corr(grad_ref, _gradient_magnitude(warped), region_s > 0)
    apply = after > before + cfg.min_score_gain and shift <= cfg.max_shift_px
    result = Alignment("orb-ransac", bool(apply), before, after, residual, shift, h.tolist())
    log.info("photo alignment: score %.4f -> %.4f, residual %.2f px, shift %.1f px, %s",
             before, after, residual, shift, "applied" if apply else "not needed")
    return (h if apply else np.eye(3)), result


def _outline_points(binary: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and unit normals along every long contour of a binary image."""
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    points, normals = [], []
    for contour in contours:
        c = contour[:, 0, :].astype(np.float32)
        if len(c) < 8 * step:
            continue
        idx = np.arange(0, len(c), step)
        tangent = c[(idx + 7) % len(c)] - c[(idx - 7) % len(c)]
        n = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        length = np.linalg.norm(n, axis=1)
        ok = length > 1e-3
        points.append(c[idx][ok])
        normals.append(n[ok] / length[ok, None])
    if not points:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    return np.concatenate(points), np.concatenate(normals)


def _search_normals(grad: tuple[np.ndarray, np.ndarray], points: np.ndarray, normals: np.ndarray,
                    radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance (along each normal) to the strongest image edge, and its strength."""
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    xs = points[:, :1] + normals[:, :1] * offsets
    ys = points[:, 1:] + normals[:, 1:] * offsets
    gx = cv2.remap(grad[0], xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    gy = cv2.remap(grad[1], xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    response = np.abs(gx * normals[:, :1] + gy * normals[:, 1:])
    response *= np.exp(-0.5 * (offsets / (0.8 * radius)) ** 2)  # prefer nearby edges
    best = response.argmax(axis=1)
    return offsets[best], response[np.arange(len(best)), best]


def register_cad(host_mask: np.ndarray, photo: np.ndarray, cfg: AlignConfig) -> tuple[np.ndarray, Alignment]:
    """Refine the CAD/mask -> photo overlay using only the host structure outline.

    Fasteners are deliberately excluded (``host_mask`` has them filled in), so a
    missing or moved fastener cannot drag the registration with it.
    """
    smooth = cv2.GaussianBlur(photo.astype(np.float32), (0, 0), 2.0)
    grad = (cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    scale = photo.shape[1] / 4032.0
    radius = max(8, int(cfg.cad_search_px * scale))
    step = max(4, int(cfg.cad_sample_step * scale))
    inlier = max(2.0, cfg.cad_inlier_px * scale)
    points, normals = _outline_points(host_mask.astype(np.uint8), step)
    if len(points) < 40:
        return np.eye(3), Alignment("outline-search", False, 0.0, 0.0, 0.0, 0.0)

    def evaluate(h: np.ndarray, reach: int = radius
                 ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        moved = cv2.perspectiveTransform(points.reshape(-1, 1, 2), h)[:, 0]
        ahead = cv2.perspectiveTransform((points + 10 * normals).reshape(-1, 1, 2), h)[:, 0] - moved
        ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
        distance, strength = _search_normals(grad, moved, ahead, reach)
        keep = strength > np.percentile(strength, 25)
        return float((np.abs(distance[keep]) <= inlier).mean()), moved, ahead, distance, keep

    before = evaluate(np.eye(3))[0]
    h = np.eye(3)
    for reach in (2 * radius, radius, radius):  # coarse to fine
        _, moved, ahead, distance, keep = evaluate(h, reach)
        target = moved[keep] + ahead[keep] * distance[keep, None]
        cv2.setRNGSeed(0)
        delta, _mask = cv2.findHomography(moved[keep], target, cv2.RANSAC, inlier)
        if delta is None:
            break
        h = delta @ h
    after, moved, ahead, distance, keep = evaluate(h)
    close = np.abs(distance[keep]) <= inlier
    residual = float(np.median(np.abs(distance[keep][close]))) if close.any() else float(radius)
    shift = _mean_corner_shift(h, photo.shape)
    apply = after > before + cfg.cad_min_gain and shift <= cfg.max_shift_px
    result = Alignment("outline-search", bool(apply), before, after, residual, shift, h.tolist())
    log.info("CAD registration: outline support %.2f -> %.2f, residual %.2f px, %s",
             before, after, residual, "applied" if apply else "not applied")
    return (h if apply else np.eye(3)), result


def warp(image: np.ndarray, h: np.ndarray, nearest: bool = False) -> np.ndarray:
    """Warp an image with ``h``; returns the input unchanged for the identity."""
    if np.allclose(h, np.eye(3)):
        return image
    return cv2.warpPerspective(image, h, (image.shape[1], image.shape[0]),
                               flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT if nearest else cv2.BORDER_REPLICATE)
