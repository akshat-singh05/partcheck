"""Orchestration: load a sample once, then inspect any number of test photos."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from partcheck import align, location, scorer, signals
from partcheck.config import Config
from partcheck.io import load_mask, load_parts, load_rgb
from partcheck.masks import Part, build_parts, host_ring
from partcheck.matching import Pose, Window, align_to_reference, area_of, make_window, search_pose

log = logging.getLogger(__name__)

GOLDEN = "golden"
CAD_ONLY = "cad_only"
WORKERS = min(8, os.cpu_count() or 1)  # parts are independent and OpenCV releases the GIL
POSE_REASON = "photo does not match the expected camera viewpoint"


@dataclass
class PartResult:
    part: Part
    verdict: str
    confidence: float | None = None
    scores: dict[str, float] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    raw: dict[str, float] = field(default_factory=dict)
    review: bool = False
    location: location.Location | None = None
    # measurements kept so thresholds can be changed without re-analysing the photo
    reference_raw: dict[str, float] | None = None
    pose: Pose | None = None
    pose_method: str = ""

    @property
    def displaced(self) -> bool:
        return self.location is not None and self.location.status in (location.DISPLACED, location.WRONG_SIZE)


@dataclass
class Inspection:
    """Everything produced for one test photo."""

    sample: str
    image_name: str
    mode: str
    threshold: float
    results: list[PartResult]
    alignment: dict[str, dict]
    mm_per_px: float | None
    runtime_s: float
    test_rgb: np.ndarray  # aligned to the reference frame
    cad_rgb: np.ndarray  # registered to the same frame
    stencil: np.ndarray
    reference_rgb: np.ndarray | None
    pose_ok: bool = True  # False: the photo does not match the CAD viewpoint, nothing was judged
    pose_score: float = 1.0
    pose_minimum: float = 0.0

    def counts(self) -> dict[str, int]:
        verdicts = [r.verdict for r in self.results]
        return {
            "present": verdicts.count(scorer.PRESENT),
            "absent": verdicts.count(scorer.ABSENT),
            "not_evaluable": verdicts.count(scorer.NOT_EVALUABLE),
            "displaced": sum(r.displaced for r in self.results),
        }

    def by_stencil(self) -> dict[int, PartResult]:
        return {r.part.stencil: r for r in self.results}


def judge(result: PartResult, golden: bool, cfg: Config, mm_px: float | None, image_scale: float) -> PartResult:
    """Turn the stored measurements of an evaluable part into a verdict (and a location check)."""
    part = result.part
    scores = scorer.calibrate(result.raw, result.reference_raw, part.kind, cfg.scoring)
    decision = scorer.decide(scores, golden, cfg.scoring)
    where = None
    if decision.verdict == scorer.PRESENT and result.pose is not None:
        where = location.assess(part, result.pose, result.pose_method, mm_px, cfg.location, image_scale)
    return replace(result, verdict=decision.verdict, confidence=decision.confidence, scores=decision.scores,
                   weights=decision.weights, review=decision.review, location=where)


def rescore(inspection: Inspection, cfg: Config) -> Inspection:
    """Apply different thresholds or tolerances to an existing inspection (instant)."""
    parts = [r.part for r in inspection.results]
    mm_px = location.mm_per_pixel(parts, cfg.location)
    image_scale = inspection.stencil.shape[1] / 4032.0
    results = [r if r.verdict == scorer.NOT_EVALUABLE
               else judge(r, inspection.mode == GOLDEN, cfg, mm_px, image_scale) for r in inspection.results]
    return replace(inspection, results=results, threshold=cfg.scoring.threshold, mm_per_px=mm_px)


@dataclass
class _Frame:
    """CAD data registered to one photo frame, plus the per-part geometry derived from it."""

    stencil: np.ndarray
    cad_rgb: np.ndarray
    parts: list[Part]
    rings: dict[int, tuple[tuple[int, int, int, int], np.ndarray]]
    windows: dict[int, Window]  # golden-sample matching
    cad_windows: dict[int, Window]  # CAD edge matching
    templates: dict[int, tuple[np.ndarray, np.ndarray]]
    registration: align.Alignment
    mm_per_px: float | None


class Inspector:
    """Verify the presence and placement of every CAD part in real photos.

    ``mode="golden"`` compares against a known-good photo (strongest check).
    ``mode="cad_only"`` needs nothing but the CAD render, mask and part map.
    """

    def __init__(self, cfg: Config, mode: str = GOLDEN, deep: bool = False,
                 reference_rgb: np.ndarray | None = None) -> None:
        if mode not in (GOLDEN, CAD_ONLY):
            raise ValueError(f"mode must be '{GOLDEN}' or '{CAD_ONLY}', got '{mode}'")
        self.cfg, self.mode = cfg, mode
        self.specs = load_parts(cfg.sample.parts, cfg.sample.mask.name)
        self.stencil = load_mask(cfg.sample.mask)
        self.cad_rgb = load_rgb(cfg.sample.cad)
        if self.cad_rgb.shape[:2] != self.stencil.shape:
            raise ValueError("CAD render and mask must have the same size")
        self.image_scale = self.stencil.shape[1] / 4032.0
        self.cad_parts = build_parts(self.stencil, self.specs, cfg)
        self.deep = None
        if deep:
            from partcheck.deep import DeepEmbedder  # lazy: torch is an optional extra

            self.deep = DeepEmbedder()
        self.reference: signals.Photo | None = None
        self.frame: _Frame | None = None
        self.reference_values: dict[int, dict[str, float]] = {}
        self.reference_histograms: dict[int, np.ndarray] = {}
        if mode == GOLDEN:
            if reference_rgb is None:
                if cfg.sample.reference is None:
                    raise ValueError("golden mode needs a reference photo; use mode='cad_only' without one")
                reference_rgb = load_rgb(cfg.sample.reference)
            self.reference = signals.prepare_photo(self._fit(reference_rgb, "reference"))
            self.frame = self._build_frame(self.reference)
            for part in self.frame.parts:
                if part.evaluable:
                    raw, _, histogram = self._structural(self.reference, self.frame, part)
                    self.reference_values[part.stencil] = raw
                    self.reference_histograms[part.stencil] = histogram

    # ------------------------------------------------------------------ preparation

    def _fit(self, rgb: np.ndarray, what: str) -> np.ndarray:
        h, w = self.stencil.shape
        if rgb.shape[:2] == (h, w):
            return rgb
        if abs(rgb.shape[1] / rgb.shape[0] - w / h) > 0.01:
            raise ValueError(f"{what} photo is {rgb.shape[1]}x{rgb.shape[0]}; its aspect ratio does not match "
                             f"the mask ({w}x{h})")
        log.warning("%s photo resized from %dx%d to %dx%d", what, rgb.shape[1], rgb.shape[0], w, h)
        return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

    def _host_outline(self, parts: list[Part], stencil: np.ndarray) -> np.ndarray:
        """Structure silhouette with the fasteners filled in (so they cannot steer registration)."""
        ids = [p.stencil for p in parts if p.evaluable]
        filled = np.isin(stencil, ids).astype(np.uint8)
        return cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    def _build_frame(self, photo: signals.Photo) -> _Frame:
        """Register CAD and mask to ``photo`` and precompute per-part geometry."""
        h = np.eye(3)
        registration = align.Alignment("outline-search", False, 0.0, 0.0, 0.0, 0.0)
        if self.cfg.align.enabled:
            h, registration = align.register_cad(self._host_outline(self.cad_parts, self.stencil), photo.gray8,
                                                 self.cfg.align)
        stencil = align.warp(self.stencil, h, nearest=True)
        cad_rgb = align.warp(self.cad_rgb, h)
        parts = self.cad_parts if registration.applied is False else build_parts(stencil, self.specs, self.cfg)
        cad_gray = cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2GRAY)
        rings, windows, cad_windows, templates = {}, {}, {}, {}
        match = self.cfg.match
        for part in parts:
            if not part.evaluable:
                continue
            large = part.kind == "structure"
            sv = part.stencil
            rings[sv] = host_ring(part, parts, stencil)
            windows[sv] = make_window(part, match, self.image_scale,
                                      match.structure_working_diameter if large else None)
            cad_windows[sv] = make_window(part, match, self.image_scale,
                                          match.structure_working_diameter if large else match.cad_working_diameter)
            templates[sv] = signals.cad_edge_template(cad_gray, part, cad_windows[sv], match.cad_internal_weight)
        return _Frame(stencil, cad_rgb, parts, rings, windows, cad_windows, templates, registration,
                      location.mm_per_pixel(parts, self.cfg.location))

    # ------------------------------------------------------------------ measurements

    def _structural(self, photo: signals.Photo, frame: _Frame, part: Part
                    ) -> tuple[dict[str, float], Pose, np.ndarray]:
        """Reference-free measurements: CAD edges, outline, contrast and the appearance histogram."""
        sv = part.stencil
        win = frame.cad_windows[sv]
        angles = np.arange(-30.0, 31.0, 5.0) if part.kind == "hex" else np.array([0.0])
        pose = signals.match_cad_edges(frame.templates[sv], photo, win, angles)
        histogram, contrast = signals.appearance(photo, part, *frame.rings[sv])
        raw = {"cad_edges": pose.score, "outline": signals.outline_support(photo, part, win, pose),
               "contrast": contrast}
        return raw, pose, histogram

    def _golden(self, photo: signals.Photo, frame: _Frame, part: Part) -> tuple[dict[str, float], Pose]:
        win = frame.windows[part.stencil]
        movable = part.kind != "structure"
        pose = search_pose(self.reference.gray, photo.gray, part, win, self.cfg.match,
                           rotate=movable, rescale=movable)
        raw = signals.golden_similarity(self.reference, photo, part, win, pose, *frame.rings[part.stencil])
        raw["zncc_at_expected"] = pose.identity_score
        if self.deep is not None:
            ref_crop = area_of(self.reference.rgb, win, resize=False)
            test_crop = align_to_reference(photo.rgb, win, pose)
            raw["deep"] = self.deep.similarity(ref_crop, test_crop)
        return raw, pose

    def _compare_with_siblings(self, parts: list[Part], measured: dict[int, dict[str, float]],
                               histograms: dict[int, np.ndarray]) -> None:
        """Add the ``peer`` measurement: does a part look like other, real parts of its type?

        Examples come from the golden photo when there is one. Without it, only
        siblings with evidence of their own count, so bare surfaces cannot
        vouch for each other.
        """
        for part in parts:
            siblings = [o for o in parts if o.label == part.label and o.stencil != part.stencil]
            if part.kind == "structure" or len(siblings) < 2:
                continue
            if self.mode == GOLDEN:
                examples = [self.reference_histograms[o.stencil] for o in siblings]
            else:
                examples = [histograms[o.stencil] for o in siblings
                            if scorer.is_exemplar(measured[o.stencil], o.kind, self.cfg.scoring)]
            if examples:
                measured[part.stencil]["peer"] = signals.peer_similarity(histograms[part.stencil], examples)

    # ------------------------------------------------------------------ inspection

    def _pose_check(self, alignments: dict[str, dict]) -> tuple[float, float]:
        """How well the (aligned) photo matches the expected viewpoint, and the minimum accepted."""
        if not self.cfg.align.enabled:
            return 1.0, 0.0
        golden = self.mode == GOLDEN
        report = alignments["photo_to_reference" if golden else "cad_to_photo"]
        score = report["score_after"] if report["applied"] else report["score_before"]
        minimum = self.cfg.align.min_pose_score_golden if golden else self.cfg.align.min_pose_score_cad
        return float(score), float(minimum)

    def inspect(self, test_rgb: np.ndarray, image_name: str = "test") -> Inspection:
        """Judge every part of the part map in ``test_rgb``."""
        start = time.perf_counter()
        test_rgb = self._fit(test_rgb, image_name)
        alignments: dict[str, dict] = {}
        if self.mode == GOLDEN:
            frame = self.frame
            if self.cfg.align.enabled:
                region = np.isin(frame.stencil, [p.stencil for p in frame.parts if p.kind == "structure"
                                                 and p.evaluable])
                gray_test = cv2.cvtColor(test_rgb, cv2.COLOR_RGB2LAB)[..., 0]
                gray_ref = cv2.cvtColor(self.reference.rgb, cv2.COLOR_RGB2LAB)[..., 0]
                h, report = align.align_photo(gray_ref, gray_test, region, self.cfg.align)
                test_rgb = align.warp(test_rgb, h)
                alignments["photo_to_reference"] = report.to_dict()
            photo = signals.prepare_photo(test_rgb)
        else:
            photo = signals.prepare_photo(test_rgb)
            frame = self._build_frame(photo)
        alignments["cad_to_photo"] = frame.registration.to_dict()

        measured: dict[int, dict[str, float]] = {}
        histograms: dict[int, np.ndarray] = {}
        poses: dict[int, tuple[Pose, str]] = {}
        evaluable = [p for p in frame.parts if p.evaluable]

        def measure(part: Part) -> tuple[dict[str, float], Pose, str, np.ndarray]:
            raw, pose, histogram = self._structural(photo, frame, part)
            method = "cad_edges"
            if self.mode == GOLDEN:
                golden_raw, pose = self._golden(photo, frame, part)
                raw.update(golden_raw)
                method = "golden"
            return raw, pose, method, histogram

        workers = 1 if self.deep is not None else WORKERS
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for part, (raw, pose, method, histogram) in zip(evaluable, pool.map(measure, evaluable)):
                measured[part.stencil], histograms[part.stencil] = raw, histogram
                poses[part.stencil] = (pose, method)

        self._compare_with_siblings(evaluable, measured, histograms)

        results: list[PartResult] = []
        golden = self.mode == GOLDEN
        for part in frame.parts:
            if not part.evaluable:
                results.append(PartResult(part, scorer.NOT_EVALUABLE))
                continue
            pose, method = poses[part.stencil]
            pending = PartResult(part, scorer.ABSENT, raw=measured[part.stencil], pose=pose, pose_method=method,
                                 reference_raw=self.reference_values.get(part.stencil) if golden else None)
            results.append(judge(pending, golden, self.cfg, frame.mm_per_px, self.image_scale))

        score, minimum = self._pose_check(alignments)
        if score < minimum:  # refuse to judge rather than report a whole assembly as missing
            log.warning("%s: pose check failed (%.2f < %.2f), no part was judged", image_name, score, minimum)
            results = [r if r.verdict == scorer.NOT_EVALUABLE else
                       PartResult(replace(r.part, evaluable=False, reason=POSE_REASON), scorer.NOT_EVALUABLE)
                       for r in results]

        reference_rgb = self.reference.rgb if self.reference is not None else None
        inspection = Inspection(self.cfg.sample.name, image_name, self.mode, self.cfg.scoring.threshold, results,
                                alignments, frame.mm_per_px, time.perf_counter() - start, photo.rgb,
                                frame.cad_rgb, frame.stencil, reference_rgb, score >= minimum, score, minimum)
        log.info("%s [%s]: %s in %.2fs", image_name, self.mode, inspection.counts(), inspection.runtime_s)
        return inspection
