"""Calibrate raw measurements, fuse them into a confidence and decide the verdict.

Fusion is a plain weighted mean so every decision can be audited by hand; there
is no trained model (four images are not enough to train one honestly).
"""

from __future__ import annotations

from dataclasses import dataclass

from partcheck.config import ScoringConfig

PRESENT = "PRESENT"
ABSENT = "ABSENT"
NOT_EVALUABLE = "NOT_EVALUABLE"


@dataclass
class Decision:
    verdict: str
    confidence: float
    scores: dict[str, float]  # calibrated evidence, each in [0, 1]
    weights: dict[str, float]  # effective weights actually used
    review: bool  # close to the threshold: send to a human


def ramp(value: float, low_high: list[float]) -> float:
    """Linear calibration: ``low`` -> 0, ``high`` -> 1, clipped."""
    low, high = low_high
    return float(min(1.0, max(0.0, (value - low) / (high - low))))


def calibrate(raw: dict[str, float], reference: dict[str, float] | None, kind: str,
              cfg: ScoringConfig) -> dict[str, float]:
    """Turn raw measurements into evidence scores.

    ``reference`` holds the same measurements taken on the golden sample. When it
    is given, structural cues are judged relative to what a good part scores, and
    a cue that cannot even recognise the part on the golden sample is dropped.
    """
    r = cfg.ramps
    scores: dict[str, float] = {}
    if "zncc" in raw:
        scores["golden"] = (ramp(raw["zncc"], r["zncc"]) + ramp(raw["ssim"], r["ssim"]) +
                            ramp(raw["hist"], r["hist"])) / 3.0
    if "peer" in raw:
        scores["peer"] = ramp(raw["peer"], r["peer"])
    absolute = {"cad_edges": r.get(f"cad_edges_{kind}", r["cad_edges_other"]),
                "contrast": r["contrast_abs"], "outline": r["outline"]}
    for key, limits in absolute.items():
        if key not in raw:
            continue
        if reference is None:
            scores[key] = ramp(raw[key], limits)
        elif reference[key] > limits[0]:
            scores[key] = ramp(raw[key] / reference[key], r["relative"])
    if "deep" in raw:
        scores["deep"] = ramp(raw["deep"], r["deep"])
    return scores


def is_exemplar(raw: dict[str, float], kind: str, cfg: ScoringConfig) -> bool:
    """Does a part show enough evidence of its own to serve as an example for its siblings?"""
    scores = calibrate(raw, None, kind, cfg)
    own = [scores[k] for k in ("cad_edges", "contrast", "outline") if k in scores]
    return bool(own) and sum(own) / len(own) >= cfg.peer_exemplar_min


def decide(scores: dict[str, float], golden_mode: bool, cfg: ScoringConfig) -> Decision:
    """Weighted mean over the available signals, then threshold."""
    table = dict(cfg.weights_golden if golden_mode else cfg.weights_cad_only)
    if "deep" in scores:
        table["deep"] = cfg.deep_weight
    used = {k: table[k] for k in scores if table.get(k, 0) > 0}
    total = sum(used.values())
    if total <= 0:
        raise ValueError("no usable signal: check the weights in the configuration")
    weights = {k: v / total for k, v in used.items()}
    confidence = float(sum(scores[k] * w for k, w in weights.items()))
    verdict = PRESENT if confidence >= cfg.threshold else ABSENT
    return Decision(verdict, confidence, scores, weights, abs(confidence - cfg.threshold) < cfg.review_margin)
