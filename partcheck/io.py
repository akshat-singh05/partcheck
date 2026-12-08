"""Loaders for photos, CAD renders, stencil masks and the part-name map."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import cv2
import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PartSpec:
    """One entry of the part-name to stencil-value map."""

    name: str
    stencil: int
    node_id: int = 0


def flatten_alpha(rgba: np.ndarray) -> np.ndarray:
    """Convert RGBA to RGB without letting hidden colour leak into the result.

    Fully opaque pixels are copied unchanged. The few transparent speckles that
    editing tools leave behind are filled from their neighbours; images with
    large transparent areas are composited over mid grey instead.
    """
    rgb = np.ascontiguousarray(rgba[..., :3]).copy()
    alpha = rgba[..., 3]
    holes = alpha < 255
    if not holes.any():
        return rgb
    if holes.mean() < 0.01:
        filled = cv2.inpaint(rgb, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    else:
        filled = np.full_like(rgb, 128)
    a = (alpha[holes].astype(np.float32) / 255.0)[:, None]
    rgb[holes] = np.round(a * rgb[holes] + (1.0 - a) * filled[holes]).astype(np.uint8)
    log.debug("flattened %d non-opaque pixels", int(holes.sum()))
    return rgb


def load_rgb(source: str | Path | IO[bytes]) -> np.ndarray:
    """Load any supported image as an ``H x W x 3`` RGB array (EXIF rotation applied)."""
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            return flatten_alpha(np.asarray(im.convert("RGBA")))
        return np.array(im.convert("RGB"))


def load_mask(path: str | Path) -> np.ndarray:
    """Load a stencil mask. Stencil values live in the first (red) channel."""
    with Image.open(path) as im:
        arr = np.array(im if im.mode in ("L", "P") else im.convert("RGB"))
    return arr if arr.ndim == 2 else arr[..., 0].copy()


def load_parts(path: str | Path, mask_name: str | None = None) -> list[PartSpec]:
    """Parse the ``{mask_file: [{NodeId, Name, StencilValue}]}`` JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        keys = {k.lower(): k for k in data}
        if mask_name and mask_name.lower() in keys:
            entries = data[keys[mask_name.lower()]]
        elif len(data) == 1:
            entries = next(iter(data.values()))
        else:
            raise ValueError(f"{path}: no entry for mask '{mask_name}' among {list(data)}")
    else:
        entries = data
    parts = [PartSpec(name=str(e["Name"]), stencil=int(e["StencilValue"]), node_id=int(e.get("NodeId", 0)))
             for e in entries]
    values = [p.stencil for p in parts]
    if len(values) != len(set(values)):
        raise ValueError(f"{path}: duplicate stencil values")
    return sorted(parts, key=lambda p: p.stencil)


def save_image(path: str | Path, rgb: np.ndarray, width: int | None = None) -> Path:
    """Save an RGB array, optionally downscaled to ``width`` pixels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(rgb)
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.save(path, quality=90, optimize=True)
    else:
        im.save(path, optimize=False, compress_level=6)
    return path
