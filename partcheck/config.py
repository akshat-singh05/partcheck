"""Typed configuration, YAML loading and file naming conventions.

Every tunable number of the pipeline lives here (with its default) and can be
overridden from a YAML file, so new samples never require code changes.
Pixel quantities are expressed for an image ``VisibilityConfig.reference_width``
wide and are rescaled automatically for other resolutions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class SampleConfig:
    """Files that make up one inspection sample (one CAD view)."""

    name: str
    cad: Path
    mask: Path
    parts: Path
    reference: Path | None = None
    tests: list[Path] = field(default_factory=list)


@dataclass
class TypeRule:
    """Map a raw CAD part name (regular expression) to a part kind and a readable label."""

    pattern: str
    kind: str  # "washer" | "hex" | "structure" | "other"
    label: str


def default_type_rules() -> list[TypeRule]:
    """Naming rules for the supplied CAD export; first match wins."""
    return [
        TypeRule(r"small_washer", "washer", "Small washer"),
        TypeRule(r"washer", "washer", "Washer"),
        TypeRule(r"hex\s*nut", "hex", "Hex fastener"),
        TypeRule(r"m8.*nut", "hex", "M8 nut"),
        TypeRule(r"m10.*nut", "hex", "M10 nut"),
        TypeRule(r"nut|bolt|screw", "hex", "Fastener"),
        TypeRule(r"^box", "structure", "Box body"),
        TypeRule(r"cover", "structure", "Side cover"),
        TypeRule(r"plate", "structure", "Plate"),
    ]


@dataclass
class VisibilityConfig:
    """When is a part visible enough to be judged at all?"""

    min_visible_px: int = 1500
    open_kernel: int = 5
    # A part seen only as a thin sliver sticking out past the object outline cannot be verified:
    # a few pixels of pose error move it off the part and onto the background.
    min_silhouette_width_px: int = 48
    silhouette_background_frac: float = 0.3
    reference_width: int = 4032


@dataclass
class AlignConfig:
    """Light alignment check and refinement (never a heavy registration)."""

    enabled: bool = True
    scale: float = 0.35
    orb_features: int = 3000
    ransac_px: float = 3.0
    min_score_gain: float = 0.005
    max_shift_px: float = 250.0
    # pose gate: below these scores the photo is not from the CAD viewpoint, so no part is judged.
    # Measured: >=0.95 (golden) / >=0.58 (CAD outline) on perturbed photos, <=0.12 / <=0.42 on wrong ones.
    min_pose_score_golden: float = 0.60
    min_pose_score_cad: float = 0.50
    cad_search_px: int = 40
    cad_sample_step: int = 12
    cad_inlier_px: float = 4.0
    cad_min_gain: float = 0.02


@dataclass
class MatchConfig:
    """Local pose search (translation, rotation, scale) around the expected part position."""

    working_diameter: int = 120
    window_frac: float = 0.58
    search_frac: float = 0.22
    min_search_px: int = 30
    coarse_angle_step: float = 12.0
    fine_angle_step: float = 2.0
    identity_score: float = 0.985
    scale_min: float = 0.92
    scale_max: float = 1.08
    scale_step: float = 0.02
    noise_floor: float = 0.012
    min_rotation_gain: float = 0.02  # a rotation is reported only if it explains the photo this much better
    structure_working_diameter: int = 420
    cad_working_diameter: int = 80  # CAD edge matching is more tolerant at lower resolution
    cad_internal_weight: float = 0.35  # CAD-render inner edges relative to the silhouette (weight 1)


@dataclass
class ScoringConfig:
    """Calibration ramps ``[low, high]`` map raw measurements to evidence scores in [0, 1]."""

    threshold: float = 0.5
    review_margin: float = 0.12
    weights_golden: dict[str, float] = field(
        default_factory=lambda: {"golden": 0.60, "peer": 0.15, "cad_edges": 0.10, "contrast": 0.10, "outline": 0.05}
    )
    weights_cad_only: dict[str, float] = field(
        default_factory=lambda: {"peer": 0.55, "cad_edges": 0.20, "contrast": 0.10, "outline": 0.15}
    )
    ramps: dict[str, list[float]] = field(
        default_factory=lambda: {
            "zncc": [0.40, 0.90],
            "ssim": [0.25, 0.80],
            "hist": [0.30, 0.80],
            "peer": [0.30, 0.55],
            "contrast_abs": [4.0, 22.0],
            "relative": [0.35, 0.90],
            "cad_edges_washer": [0.12, 0.26],
            "cad_edges_hex": [0.07, 0.19],
            "cad_edges_structure": [0.08, 0.20],
            "cad_edges_other": [0.07, 0.19],
            "outline": [0.25, 0.65],
            "deep": [0.55, 0.92],
        }
    )
    deep_weight: float = 0.20
    # CAD-only mode: a sibling is used as an example only if its own edges, contrast and silhouette
    # average at least this (otherwise several missing parts would "confirm" each other)
    peer_exemplar_min: float = 0.5


@dataclass
class LocationConfig:
    """Problem 2 prototype: tolerances and the pixel-to-millimetre assumption."""

    washer_outer_diameter_mm: float = 20.0  # ASSUMPTION - edit to the real washer size
    offset_tol_mm: float = 0.6
    rotation_tol_deg: float = 10.0
    scale_tol: float = 0.07
    min_match_score: float = 0.70
    cad_only_offset_tol_mm: float = 2.5


@dataclass
class Config:
    """Complete pipeline configuration."""

    sample: SampleConfig
    types: list[TypeRule] = field(default_factory=default_type_rules)
    visibility: VisibilityConfig = field(default_factory=VisibilityConfig)
    align: AlignConfig = field(default_factory=AlignConfig)
    match: MatchConfig = field(default_factory=MatchConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    location: LocationConfig = field(default_factory=LocationConfig)


def _build(cls: type, data: dict[str, Any], where: str) -> Any:
    """Instantiate a dataclass from a mapping, rejecting unknown keys (catches typos)."""
    if not isinstance(data, dict):
        raise ValueError(f"'{where}' must be a mapping, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"unknown key(s) in '{where}': {', '.join(unknown)}")
    defaults = cls()
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        current = getattr(defaults, key)
        if is_dataclass(current):
            kwargs[key] = _build(type(current), value, f"{where}.{key}")
        elif isinstance(current, dict):
            kwargs[key] = {**current, **value}  # partial overrides keep the other defaults
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    """Load a YAML configuration. Relative file paths are resolved against ``data_dir``."""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "sample" not in raw:
        raise ValueError(f"{path} has no 'sample' section")
    block = dict(raw.pop("sample"))
    data_dir = (path.parent / block.pop("data_dir", ".")).resolve()

    def resolve(name: str | None) -> Path | None:
        return None if name is None else (data_dir / name).resolve()

    unknown = sorted(set(block) - {"name", "cad", "mask", "parts", "reference", "tests"})
    if unknown:
        raise ValueError(f"unknown key(s) in 'sample': {', '.join(unknown)}")
    missing = [k for k in ("cad", "mask", "parts") if k not in block]
    if missing:
        raise ValueError(f"'sample' is missing: {', '.join(missing)}")
    sample = SampleConfig(
        name=block.get("name", path.stem),
        cad=resolve(block["cad"]),
        mask=resolve(block["mask"]),
        parts=resolve(block["parts"]),
        reference=resolve(block.get("reference")),
        tests=[resolve(t) for t in block.get("tests", [])],
    )

    cfg = Config(sample=sample)
    if "types" in raw:
        cfg.types = [TypeRule(**rule) for rule in raw.pop("types")]
    for key, value in raw.items():
        if key not in {"visibility", "align", "match", "scoring", "location"}:
            raise ValueError(f"unknown top-level key: {key}")
        setattr(cfg, key, _build(type(getattr(cfg, key)), value or {}, key))
    return cfg


def _first(directory: Path, pattern: str) -> Path | None:
    """First image (by name) in ``directory`` whose file name matches ``pattern``."""
    rx = re.compile(pattern, re.IGNORECASE)
    for p in sorted(directory.iterdir()):
        if p.suffix.lower() in IMAGE_SUFFIXES and rx.match(p.name):
            return p
    return None


def _json_for_mask(directory: Path, mask: Path) -> Path | None:
    """JSON part map whose top-level key names the mask file."""
    for p in sorted(directory.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and any(k.lower() == mask.name.lower() for k in data):
            return p
    return None


def discover_samples(data_dir: str | Path) -> list[SampleConfig]:
    """Find samples in a folder using either naming convention.

    * assignment text: ``<id>_Real.jpeg``, ``<id>_CAD.png``, ``<id>_Mask.png``,
      ``<id>_PartNamesToPixelMap.json`` (extra ``<id>_Real*`` files become tests);
    * supplied data: ``BG_<id>.png`` (golden photo), ``BG_<id>_*.png`` (tests),
      ``FG_<id>.png``, ``Mask_<id>_<view>.bmp`` and a JSON keyed by the mask name.
    """
    d = Path(data_dir).resolve()
    samples: list[SampleConfig] = []
    for mask in sorted(d.iterdir()):
        if mask.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        m_assign = re.match(r"(.+)_Mask$", mask.stem, re.IGNORECASE)
        m_supplied = re.match(r"Mask_([^_]+)(?:_[^_]+)?$", mask.stem, re.IGNORECASE)
        if m_assign:
            sid = re.escape(m_assign.group(1))
            cad = _first(d, rf"{sid}_CAD\.")
            parts = d / f"{m_assign.group(1)}_PartNamesToPixelMap.json"
            parts = parts if parts.exists() else _json_for_mask(d, mask)
            reals = [p for p in sorted(d.iterdir())
                     if p.suffix.lower() in IMAGE_SUFFIXES and re.match(rf"{sid}_Real", p.stem, re.IGNORECASE)]
            reference, tests = None, reals
            if len(reals) > 1:
                reference = reals[0]
        elif m_supplied:
            sid = re.escape(m_supplied.group(1))
            cad = _first(d, rf"FG_{sid}\.")
            parts = _json_for_mask(d, mask)
            reference = _first(d, rf"BG_{sid}\.")
            tests = [p for p in sorted(d.iterdir())
                     if p.suffix.lower() in IMAGE_SUFFIXES and re.match(rf"BG_{sid}(_.*)?$", p.stem, re.IGNORECASE)]
        else:
            continue
        if cad and parts:
            samples.append(SampleConfig(name=mask.stem, cad=cad, mask=mask, parts=parts,
                                        reference=reference, tests=tests))
    return samples
