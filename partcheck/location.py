"""Problem 2 prototype: is a present part where it should be, and the right size?

Measures the displacement, rotation and scale of each fastener against its
expected pose and converts pixels to millimetres using one known dimension
(the washer outer diameter, an editable assumption).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from partcheck.config import LocationConfig
from partcheck.masks import Part
from partcheck.matching import Pose

OK = "OK"
DISPLACED = "DISPLACED"
WRONG_SIZE = "WRONG_SIZE"
UNCERTAIN = "UNCERTAIN"
NOT_CHECKED = "NOT_CHECKED"


@dataclass
class Location:
    status: str
    method: str = ""
    dx_px: float = 0.0
    dy_px: float = 0.0
    offset_px: float = 0.0
    offset_mm: float | None = None
    rotation_deg: float | None = None  # None when rotation cannot be judged
    scale: float | None = None
    match_score: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def mm_per_pixel(parts: list[Part], cfg: LocationConfig) -> float | None:
    """Scale from the large washers: assumed outer diameter / fitted ellipse major axis.

    The major axis is the dimension least affected by the viewing angle. The value
    holds for the plane carrying the washers; deeper parts are approximations.
    """
    axes = []
    for part in parts:
        if part.evaluable and part.kind == "washer" and not part.name.lower().startswith("small"):
            _, (a, b), _ = cv2.fitEllipse(part.hull().astype(np.float32))
            axes.append(max(a, b))
    if not axes:
        return None
    return cfg.washer_outer_diameter_mm / float(np.median(axes))


def assess(part: Part, pose: Pose, method: str, mm_px: float | None, cfg: LocationConfig,
           image_scale: float) -> Location:
    """Compare a measured pose with the expected one.

    ``method`` is ``"golden"`` (matched against the known-good photo) or
    ``"cad_edges"`` (matched against the CAD render only).
    """
    if part.kind == "structure":
        return Location(NOT_CHECKED, method, reasons=["defines the reference frame (see alignment residual)"])
    offset = float(np.hypot(pose.dx, pose.dy))
    offset_mm = offset * mm_px if mm_px else None
    result = Location(OK, method, pose.dx, pose.dy, offset, offset_mm, match_score=pose.score)
    golden = method == "golden"
    if golden:
        result.scale = pose.scale
        result.rotation_deg = pose.angle
        if pose.score < cfg.min_match_score:
            result.status = UNCERTAIN
            result.reasons.append(f"weak match ({pose.score:.2f}), pose not trustworthy")
            return result
    tolerance_mm = cfg.offset_tol_mm if golden else cfg.cad_only_offset_tol_mm
    # without a known dimension fall back to a pixel tolerance of the same size on this kind of image
    measured, limit, unit = ((offset_mm, tolerance_mm, "mm") if offset_mm is not None
                             else (offset, tolerance_mm * 14.0 * image_scale, "px"))
    if measured > limit:
        result.status = DISPLACED
        result.reasons.append(f"offset {measured:.2f} {unit} > {limit:.2f} {unit}")
    if golden and abs(pose.angle) > cfg.rotation_tol_deg:
        result.status = DISPLACED
        result.reasons.append(f"rotated {pose.angle:+.0f} deg (tolerance {cfg.rotation_tol_deg:.0f} deg)")
    if golden and abs(pose.scale - 1.0) > cfg.scale_tol:
        result.status = WRONG_SIZE if result.status == OK else result.status
        result.reasons.append(f"size ratio {pose.scale:.3f} outside 1 ± {cfg.scale_tol:.2f}")
    return result
