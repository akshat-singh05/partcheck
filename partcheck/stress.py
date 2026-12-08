"""Robustness stress test: do verdicts survive realistic capture changes?

The supplied test photos are pixel-identical to the golden photo outside the
edited spot, which flatters any golden-sample method. This perturbs the test
photo only (exposure, noise, blur, compression, small camera motion) and checks
that every verdict and displacement flag stays the same as on the clean photo.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from partcheck.pipeline import Inspection, Inspector


def _gain(rgb: np.ndarray, gains: tuple[float, float, float]) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) * np.array(gains, np.float32), 0, 255).astype(np.uint8)


def _gamma(rgb: np.ndarray, gamma: float) -> np.ndarray:
    table = np.round(255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(rgb, table)


def _noise(rgb: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.default_rng(0).normal(0.0, sigma, rgb.shape).astype(np.float32)
    return np.clip(rgb + noise, 0, 255).astype(np.uint8)


def _jpeg(rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, data = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if ok else rgb


def _move(rgb: np.ndarray, dx: float = 0, dy: float = 0, angle: float = 0, scale: float = 1.0) -> np.ndarray:
    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    matrix[:, 2] += (dx, dy)
    return cv2.warpAffine(rgb, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


PERTURBATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "darker (x0.70)": lambda im: _gain(im, (0.70, 0.70, 0.70)),
    "brighter (x1.30)": lambda im: _gain(im, (1.30, 1.30, 1.30)),
    "warm white balance": lambda im: _gain(im, (1.10, 1.00, 0.88)),
    "gamma 0.7": lambda im: _gamma(im, 0.7),
    "gamma 1.4": lambda im: _gamma(im, 1.4),
    "sensor noise (sigma 8)": lambda im: _noise(im, 8.0),
    "defocus blur (sigma 2.5)": lambda im: cv2.GaussianBlur(im, (0, 0), 2.5),
    "JPEG quality 40": lambda im: _jpeg(im, 40),
    "camera shift 25 px": lambda im: _move(im, dx=22, dy=-12),
    "camera roll 0.8 deg": lambda im: _move(im, angle=0.8),
    "camera distance +2%": lambda im: _move(im, scale=1.02),
}


def signature(inspection: Inspection) -> dict[int, tuple[str, bool, bool]]:
    """``stencil -> (verdict, displaced flag, flagged for human review)``."""
    return {r.part.stencil: (r.verdict, r.displaced, r.review) for r in inspection.results
            if r.confidence is not None}


def run_stress(inspector: Inspector, images: dict[str, np.ndarray],
               progress: Callable[[str], None] = lambda _: None) -> list[dict]:
    """One row per perturbation with the number of decisions that changed."""
    baseline = {name: signature(inspector.inspect(rgb, name)) for name, rgb in images.items()}
    rows = []
    for label, perturb in PERTURBATIONS.items():
        progress(label)
        total = wrong_verdict = wrong_flag = caught = 0
        changes: list[str] = []
        for name, rgb in images.items():
            result = signature(inspector.inspect(perturb(rgb), name))
            for stencil, (verdict, flagged, _) in baseline[name].items():
                total += 1
                new_verdict, new_flag, review = result[stencil]
                if new_verdict != verdict:
                    wrong_verdict += 1
                    caught += review
                    changes.append(f"{name}#{stencil} {verdict}->{new_verdict}")
                elif new_flag != flagged:
                    wrong_flag += 1
                    changes.append(f"{name}#{stencil} displaced {flagged}->{new_flag}")
        rows.append({"perturbation": label, "decisions": total, "verdict_changes": wrong_verdict,
                     "changes_flagged_for_review": caught, "location_flag_changes": wrong_flag,
                     "details": "; ".join(changes)})
    return rows
