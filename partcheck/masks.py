"""Per-part mask cleaning, visibility, nesting relations and readable names."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from partcheck.config import Config, TypeRule
from partcheck.io import PartSpec

log = logging.getLogger(__name__)


@dataclass
class Part:
    """A CAD part as seen from this camera view."""

    stencil: int
    name: str
    node_id: int
    kind: str
    label: str
    raw_px: int
    visible_px: int
    evaluable: bool
    reason: str = ""
    display_name: str = ""
    bbox: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1 (exclusive)
    mask: np.ndarray | None = None  # boolean crop of ``bbox``
    centroid: tuple[float, float] | None = None
    center: tuple[float, float] | None = None  # centre of the convex hull (geometric centre)
    diameter: float = 0.0  # largest extent seen from ``center`` times two
    partner: int | None = None  # washer <-> the fastener sitting on it
    outline_hull: np.ndarray | None = None  # cached convex hull, image coordinates

    def full_mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Boolean mask of this part at image size."""
        out = np.zeros(shape, bool)
        if self.mask is not None:
            x0, y0, x1, y1 = self.bbox
            out[y0:y1, x0:x1] = self.mask
        return out

    def hull(self) -> np.ndarray:
        """Convex hull of the visible mask in image coordinates, shape ``(n, 2)``."""
        if self.outline_hull is None:
            contours, _ = cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            points = np.concatenate(contours) + np.array(self.bbox[:2], np.int32)
            self.outline_hull = cv2.convexHull(points.astype(np.int32))[:, 0, :]
        return self.outline_hull


def classify(name: str, rules: list[TypeRule]) -> tuple[str, str]:
    """Return ``(kind, label)`` for a raw CAD part name."""
    for rule in rules:
        if re.search(rule.pattern, name, re.IGNORECASE):
            return rule.kind, rule.label
    return "other", "Part"


def clean_component(binary: np.ndarray, kernel: int, offset: tuple[int, int] = (0, 0)
                    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Morphological opening followed by 'keep the largest connected component'.

    Removes the anti-aliasing slivers and stray pixels found in stencil renders.
    ``offset`` is the image position of ``binary``'s top-left corner. Returns the cropped
    component and its bounding box in image coordinates, or ``None`` if nothing survives.
    """
    crop = np.pad(binary.astype(np.uint8), kernel)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    opened = cv2.morphologyEx(crop, cv2.MORPH_OPEN, se)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
    if count <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh = stats[best, :4]
    comp = labels[by:by + bh, bx:bx + bw] == best
    ox, oy = int(offset[0] + bx - kernel), int(offset[1] + by - kernel)
    return comp, (ox, oy, ox + int(bw), oy + int(bh))


def silhouette_sliver(part: Part, stencil: np.ndarray) -> tuple[float, float]:
    """``(width, background_fraction)``: thickest part of the mask, and how much of its rim is background."""
    x0, y0, x1, y1 = part.bbox
    pad = 6
    crop = stencil[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    mask = np.zeros(crop.shape, np.uint8)
    oy, ox = y0 - max(0, y0 - pad), x0 - max(0, x0 - pad)
    mask[oy:oy + part.mask.shape[0], ox:ox + part.mask.shape[1]] = part.mask
    width = 2.0 * float(cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5).max())
    rim = (cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0) & (mask == 0)
    return width, float((crop[rim] == 0).mean()) if rim.any() else 0.0


def build_parts(stencil: np.ndarray, specs: list[PartSpec], cfg: Config) -> list[Part]:
    """Turn the stencil image and the JSON entries into :class:`Part` objects."""
    scale = stencil.shape[1] / cfg.visibility.reference_width
    kernel = max(3, int(round(cfg.visibility.open_kernel * scale)) | 1)
    min_px = cfg.visibility.min_visible_px * scale * scale
    parts: list[Part] = []
    boxes = ndimage.find_objects(stencil, max_label=max(s.stencil for s in specs))  # one pass over the mask
    for spec in specs:
        kind, label = classify(spec.name, cfg.types)
        slices = boxes[spec.stencil - 1] if spec.stencil > 0 else None
        raw, comp = 0, None
        if slices is not None:
            binary = stencil[slices] == spec.stencil
            raw = int(binary.sum())
            comp = clean_component(binary, kernel, (slices[1].start, slices[0].start))
        visible = int(comp[0].sum()) if comp else 0
        part = Part(spec.stencil, spec.name, spec.node_id, kind, label, raw, visible, visible >= min_px)
        if comp:
            part.mask, part.bbox = comp
            ys, xs = np.nonzero(part.mask)
            part.centroid = (float(xs.mean() + part.bbox[0]), float(ys.mean() + part.bbox[1]))
            hull = part.hull()
            m = cv2.moments(hull)
            part.center = ((m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] > 0 else part.centroid)
            part.diameter = float(2.0 * np.linalg.norm(hull - np.array(part.center), axis=1).max())
        if not part.evaluable:
            if raw == 0:
                part.reason = "fully occluded in this view (0 px)"
            elif visible == 0:
                part.reason = f"only stray or sliver pixels ({raw} px, none survive cleaning)"
            else:
                part.reason = f"too little visible ({visible} px < {int(min_px)} px)"
        else:
            width, background = silhouette_sliver(part, stencil)
            if (width < cfg.visibility.min_silhouette_width_px * scale
                    and background > cfg.visibility.silhouette_background_frac):
                part.evaluable = False
                part.reason = (f"only a thin sliver on the object outline ({width:.0f} px wide, "
                               f"{background:.0%} against background): needs another camera view")
        parts.append(part)
    _link_nested(parts)
    _name_parts(parts)
    log.info("%d parts: %d evaluable, %d not evaluable", len(parts),
             sum(p.evaluable for p in parts), sum(not p.evaluable for p in parts))
    return parts


def _link_nested(parts: list[Part]) -> None:
    """Pair each washer with the fastener whose centre lies inside the washer outline."""
    washers = [p for p in parts if p.evaluable and p.kind == "washer"]
    hexes = [p for p in parts if p.evaluable and p.kind == "hex"]
    for washer in washers:
        hull = washer.hull().astype(np.int32)
        inside = [h for h in hexes
                  if h.partner is None and cv2.pointPolygonTest(hull, h.center, False) > 0]
        if inside:
            best = min(inside, key=lambda h: np.hypot(h.center[0] - washer.center[0], h.center[1] - washer.center[1]))
            washer.partner, best.partner = best.stencil, washer.stencil
            if best.label == "Hex fastener":
                best.label = "Bolt head"


def _position_words(fx: float, fy: float) -> str:
    """Describe a relative position (0..1) as top/center/bottom x left/center/right."""
    vertical = "top" if fy < 0.34 else "bottom" if fy > 0.66 else "center"
    horizontal = "left" if fx < 0.34 else "right" if fx > 0.66 else "center"
    if vertical == horizontal == "center":
        return "center"
    return f"{vertical}-{horizontal}"


def _name_parts(parts: list[Part]) -> None:
    """Derive readable names from part type and location (nothing is hard-coded per image).

    Parts that come in a family of three or more (washers, bolt heads) are placed
    relative to their family; single parts relative to the largest visible part.
    """
    visible = [p for p in parts if p.evaluable]
    host = max(visible, key=lambda p: p.visible_px, default=None)
    families = Counter(p.label for p in visible)
    for part in parts:
        if not part.evaluable:
            part.display_name = f"{part.label} #{part.stencil}"
            continue
        if part is host and part.kind == "structure":
            part.display_name = part.label
            continue
        if families[part.label] >= 3:
            pts = np.array([p.center for p in visible if p.label == part.label])
            lo, hi = pts.min(axis=0), pts.max(axis=0)
        else:
            lo = np.array(host.bbox[:2], float)
            hi = np.array(host.bbox[2:], float)
        fx, fy = (np.array(part.center) - lo) / np.maximum(hi - lo, 1.0)
        part.display_name = f"{part.label} – {_position_words(float(fx), float(fy))}"
    seen: Counter[str] = Counter()
    totals = Counter(p.display_name for p in parts)
    for part in parts:
        if totals[part.display_name] > 1:
            seen[part.display_name] += 1
            part.display_name = f"{part.display_name} ({seen[part.display_name]})"


def host_ring(part: Part, parts: list[Part], stencil: np.ndarray, pad_frac: float = 0.28
              ) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Ring of host-surface pixels around a part (and the part it is nested with).

    Returns the crop box and a boolean ring mask for that box. A removed or painted
    over part looks like exactly this ring.
    """
    group = [part] + [p for p in parts if p.stencil == part.partner]
    hulls = [p.hull() for p in group]
    pts = np.concatenate(hulls)
    size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    scale = stencil.shape[1] / 4032.0
    outer = int(min(max(size * pad_frac, 24 * scale), 120 * scale))  # capped for very large parts
    inner = max(3, outer // 3)
    h, w = stencil.shape
    x0, y0 = max(0, int(pts[:, 0].min()) - outer), max(0, int(pts[:, 1].min()) - outer)
    x1, y1 = min(w, int(pts[:, 0].max()) + outer + 1), min(h, int(pts[:, 1].max()) + outer + 1)
    body = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for hull in hulls:
        cv2.fillConvexPoly(body, (hull - (x0, y0)).astype(np.int32), 1)
    distance = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5)  # linear time, unlike a large dilation
    ring = (distance > inner) & (distance <= outer)
    crop = stencil[y0:y1, x0:x1]
    structure = [p.stencil for p in parts if p.kind == "structure" and p.stencil != part.stencil]
    host = ring & np.isin(crop, structure)
    if host.sum() < 200:  # silhouette parts or the box itself: fall back to every surrounding pixel
        host = ring & (crop != part.stencil)
    return (x0, y0, x1, y1), host
