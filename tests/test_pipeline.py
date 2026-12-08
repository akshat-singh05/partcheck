"""Ground-truth and behaviour tests. Run with ``pytest`` from the project root."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from partcheck import report, scorer, viz
from partcheck.config import discover_samples, load_config
from partcheck.io import flatten_alpha, load_mask, load_parts, load_rgb
from partcheck.pipeline import CAD_ONLY, GOLDEN, Inspection, Inspector, rescore

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "sample_00.yaml"

EVALUABLE = {2, 6, 7, 8, 9, 10, 16, 22, 23, 24, 25, 26, 32}
NOT_EVALUABLE = set(range(1, 33)) - EVALUABLE
# image -> (absent stencils, displaced stencils); everything else evaluable is present and in place
TRUTH = {
    "BG_00.png": (set(), set()),
    "BG_00_TestImage.png": ({10, 24}, set()),
    "BG_00_TestImage2.png": (set(), {10, 24}),
    "BG_00_TestImage3.png": ({25}, set()),
}


@pytest.fixture(scope="session")
def cfg():
    return load_config(CONFIG)


@pytest.fixture(scope="session")
def photos(cfg) -> dict[str, np.ndarray]:
    return {p.name: load_rgb(p) for p in cfg.sample.tests}


@pytest.fixture(scope="session")
def inspectors(cfg) -> dict[str, Inspector]:
    return {mode: Inspector(cfg, mode=mode) for mode in (GOLDEN, CAD_ONLY)}


@pytest.fixture(scope="session")
def results(inspectors, photos) -> dict[tuple[str, str], Inspection]:
    return {(mode, name): inspector.inspect(rgb, name)
            for mode, inspector in inspectors.items() for name, rgb in photos.items()}


def stencils(inspection: Inspection, verdict: str) -> set[int]:
    return {r.part.stencil for r in inspection.results if r.verdict == verdict}


# ------------------------------------------------------------------------- ground truth


def test_config_lists_the_four_cases(cfg):
    assert {p.name for p in cfg.sample.tests} == set(TRUTH)


@pytest.mark.parametrize("name", TRUTH)
def test_golden_verdicts(results, name):
    inspection = results[GOLDEN, name]
    absent, _ = TRUTH[name]
    assert inspection.pose_ok
    assert stencils(inspection, scorer.ABSENT) == absent
    assert stencils(inspection, scorer.PRESENT) == EVALUABLE - absent
    assert stencils(inspection, scorer.NOT_EVALUABLE) == NOT_EVALUABLE


@pytest.mark.parametrize("name", TRUTH)
def test_golden_location_flags(results, name):
    inspection = results[GOLDEN, name]
    assert {r.part.stencil for r in inspection.results if r.displaced} == TRUTH[name][1]


@pytest.mark.parametrize("name", TRUTH)
def test_cad_only_verdicts(results, name):
    """CAD-only mode is judged on presence only: it cannot resolve millimetre shifts."""
    inspection = results[CAD_ONLY, name]
    assert stencils(inspection, scorer.ABSENT) == TRUTH[name][0]
    assert stencils(inspection, scorer.NOT_EVALUABLE) == NOT_EVALUABLE


def test_displaced_parts_are_measured(results):
    parts = results[GOLDEN, "BG_00_TestImage2.png"].by_stencil()
    for stencil in (10, 24):
        loc = parts[stencil].location
        assert loc.offset_mm > 0.6 and abs(loc.rotation_deg) > 45


def test_washer_and_bolt_head_are_judged_independently(results):
    parts = results[GOLDEN, "BG_00_TestImage3.png"].by_stencil()
    assert parts[25].verdict == scorer.ABSENT
    assert parts[7].verdict == scorer.PRESENT


# ------------------------------------------------------------------------- behaviour


def test_wrong_viewpoint_is_not_reported_as_missing_parts(inspectors, photos):
    mirrored = photos["BG_00.png"][:, ::-1].copy()
    for inspector in inspectors.values():
        inspection = inspector.inspect(mirrored, "mirrored")
        assert not inspection.pose_ok
        assert inspection.counts()["absent"] == 0
        assert inspection.counts()["not_evaluable"] == 32


def test_small_camera_shift_and_exposure_change(inspectors, photos):
    rgb = photos["BG_00_TestImage.png"]
    changed = np.clip(np.roll(rgb, (-14, 25), axis=(0, 1)) * 0.75, 0, 255).astype(np.uint8)
    inspection = inspectors[GOLDEN].inspect(changed, "changed")
    assert stencils(inspection, scorer.ABSENT) == {10, 24}


def test_many_missing_parts_do_not_vouch_for_each_other(inspectors, photos):
    """All five washer + bolt positions painted over: look-alike bare patches must not pass."""
    golden = inspectors[GOLDEN]
    parts = {p.stencil: p for p in golden.frame.parts}
    image = photos["BG_00.png"].copy()
    for washer in (6, 7, 8, 9, 10):
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, parts[washer].hull().astype(np.int32), 255)
        inner = cv2.dilate(mask, np.ones((61, 61), np.uint8)) > 0
        ring = (cv2.dilate(mask, np.ones((121, 121), np.uint8)) > 0) & ~inner & parts[2].full_mask(mask.shape)
        image[inner] = np.median(image[ring], axis=0)
    for inspector in inspectors.values():
        inspection = inspector.inspect(image, "all removed")
        assert stencils(inspection, scorer.ABSENT) == {6, 7, 8, 9, 10, 22, 23, 24, 25, 26}


def test_deterministic(inspectors, photos, results):
    again = inspectors[GOLDEN].inspect(photos["BG_00_TestImage3.png"], "BG_00_TestImage3.png")
    first = results[GOLDEN, "BG_00_TestImage3.png"]
    assert [r.confidence for r in again.results] == [r.confidence for r in first.results]


def test_rescore_applies_new_threshold(cfg, results):
    base = results[GOLDEN, "BG_00_TestImage3.png"]
    assert rescore(base, cfg).counts() == base.counts()
    strict = load_config(CONFIG)
    strict.scoring.threshold = 0.2
    assert rescore(base, strict).counts()["absent"] == 0


# ------------------------------------------------------------------------- inputs


def test_part_map_and_mask(cfg):
    parts = load_parts(cfg.sample.parts, cfg.sample.mask.name)
    assert [p.stencil for p in parts] == list(range(1, 33))
    mask = load_mask(cfg.sample.mask)
    assert mask.shape == load_rgb(cfg.sample.cad).shape[:2]


def test_display_names_come_from_position(results):
    parts = results[GOLDEN, "BG_00.png"].by_stencil()
    assert parts[10].part.display_name == "Washer – top-right"
    assert parts[24].part.display_name == "Bolt head – top-right"
    assert parts[25].part.display_name == "Bolt head – top-left"
    assert parts[10].part.name == "large_washer_1"  # the CAD name is kept


def test_alpha_is_flattened_explicitly():
    rgba = np.full((40, 40, 4), (10, 200, 30, 255), np.uint8)
    rgba[5, 5] = (255, 0, 255, 0)  # hidden magenta must not leak into the result
    rgb = flatten_alpha(rgba)
    assert rgb.shape == (40, 40, 3)
    assert np.abs(rgb[5, 5].astype(int) - (10, 200, 30)).max() <= 2


def test_unknown_config_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("sample: {cad: a.png, mask: b.png, parts: c.json}\nscoring: {treshold: 0.4}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="treshold"):
        load_config(path)


@pytest.mark.parametrize("names", [
    ("7_Real.jpeg", "7_CAD.png", "7_Mask.png", "7_PartNamesToPixelMap.json"),
    ("BG_07.png", "FG_07.png", "Mask_07_00.bmp", "parts.json"),
])
def test_both_naming_conventions_are_discovered(tmp_path, names):
    real, cad, mask, parts = names
    for name in (real, cad, mask):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    (tmp_path / parts).write_text(json.dumps({mask: [{"NodeId": 1, "Name": "box", "StencilValue": 1}]}),
                                  encoding="utf-8")
    (sample,) = discover_samples(tmp_path)
    assert (sample.cad.name, sample.mask.name, sample.parts.name) == (cad, mask, parts)
    assert real in {p.name for p in [*sample.tests, sample.reference] if p}


# ------------------------------------------------------------------------- outputs


def test_reports_and_figures(results, tmp_path):
    inspection = results[GOLDEN, "BG_00_TestImage.png"]
    data = json.loads(report.write_json(inspection, tmp_path / "report.json").read_text(encoding="utf-8"))
    assert data["counts"] == {"present": 11, "absent": 2, "not_evaluable": 19, "displaced": 0}
    assert report.write_csv([inspection], tmp_path / "report.csv").stat().st_size > 0
    written = viz.render_all(inspection, tmp_path, width=900)
    assert set(written) == {"annotated_real", "annotated_cad", "panel", "zoom", "location"}


def test_app_renders_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not app.exception
    assert any("FAIL" in m.value for m in app.markdown)
