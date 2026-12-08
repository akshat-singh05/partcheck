"""Web front end for partcheck: ``streamlit run app.py``.

The photo is analysed once per (sample, mode, photo); threshold and tolerance
sliders only re-score the stored measurements, so they respond immediately.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import html
import importlib.util
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from partcheck import report, scorer, viz
from partcheck.config import Config, load_config
from partcheck.io import load_rgb
from partcheck.pipeline import CAD_ONLY, GOLDEN, Inspection, Inspector, PartResult, rescore

ROOT = Path(__file__).parent
CONFIG_DIR = ROOT / "configs"
UPLOAD = "Upload a photo"
FIGURE_WIDTH = 2000
DEFAULT_PHOTO_HINT = "TestImage"  # open on a photo that shows a finding
VERDICT_LABEL = {"present": "Present", "absent": "Absent", "displaced": "Displaced",
                 "not_evaluable": "Not evaluable"}
BADGE = {"present": "green", "absent": "red", "displaced": "orange", "not_evaluable": "gray"}
ORDER = {"absent": 0, "displaced": 1, "present": 2, "not_evaluable": 3}

CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px;}
header[data-testid="stHeader"] {background: transparent;}
.pc-brand {font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.2; color: #FFFFFF;}
.pc-brand span {color: #A5B4FC;}
.pc-tagline {color: #C7D2FE; font-size: 0.9rem;}
.pc-head {background: linear-gradient(120deg, #4338CA 0%, #6D28D9 100%); border-radius: 18px;
          padding: 1.15rem 1.4rem; box-shadow: 0 10px 24px rgba(67,56,202,0.18);}
.pc-title {font-size: 1.65rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1.2; color: #FFFFFF;}
.pc-sub {color: #E0E7FF; font-size: 0.92rem; margin-top: 0.2rem;}
.pc-banner {border-radius: 14px; padding: 0.85rem 1.1rem; margin: 0.9rem 0; border: 1px solid;
            border-left-width: 6px; display: flex; gap: 0.9rem; align-items: center; flex-wrap: wrap;}
.pc-banner b {font-size: 1.02rem; letter-spacing: 0.05em;}
.pc-banner span {color: #334155; font-size: 0.94rem;}
.pc-fail {background: #FEF2F2; border-color: #DC2626;} .pc-fail b {color: #B91C1C;}
.pc-warn {background: #FFFBEB; border-color: #D97706;} .pc-warn b {color: #B45309;}
.pc-pass {background: #F0FDF4; border-color: #16A34A;} .pc-pass b {color: #15803D;}
.pc-kpis {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.9rem; margin-bottom: 0.8rem;}
.pc-kpi {background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 4px solid var(--accent);
         border-radius: 14px; padding: 0.8rem 1.1rem; box-shadow: 0 2px 8px rgba(15,23,42,0.05);}
.pc-kpi .label {color: #64748B; font-size: 0.74rem; font-weight: 700; text-transform: uppercase;
                letter-spacing: 0.09em;}
.pc-kpi .value {font-size: 2.2rem; font-weight: 800; color: var(--accent); line-height: 1.15;}
.pc-kpi .hint {color: #64748B; font-size: 0.8rem;}
.pc-kpi.alert {animation: pc-pulse 1.8s ease-in-out infinite;
  background: repeating-linear-gradient(45deg, #FEE2E2 0 8px, #FFFFFF 8px 16px);}
@keyframes pc-pulse {0%,100% {box-shadow: 0 0 0 0 rgba(220,38,38,0.0);}
                     50% {box-shadow: 0 0 0 5px rgba(220,38,38,0.20);}}
@media (max-width: 800px) {.pc-kpis {grid-template-columns: repeat(2, minmax(0, 1fr));}}
[data-testid="stMain"] [data-testid="stImage"] img {border-radius: 12px; border: 1px solid #E2E8F0;}
[data-testid="stMain"] [data-testid="stExpander"] {background: #FFFFFF; border-radius: 12px;}
[data-testid="stTabs"] [role="tablist"] {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 5px; gap: 6px; box-shadow: 0 2px 8px rgba(15,23,42,0.05);}
[data-testid="stTabs"] [role="tab"] {border-radius: 10px; padding: 0 1.1rem; height: 2.4rem;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {background: #4F46E5;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {color: #FFFFFF; font-weight: 700;}
[data-testid="stTabs"] .react-aria-SelectionIndicator, [data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {display: none;}
.pc-signal {margin-bottom: 0.55rem;}
.pc-signal .row {display: flex; justify-content: space-between; font-size: 0.85rem;}
.pc-signal .row small {color: #64748B;}
.pc-signal .track {background: #E2E8F0; border-radius: 6px; height: 9px; position: relative; margin-top: 3px;}
.pc-signal .fill {height: 9px; border-radius: 6px;}
.pc-signal .mark {position: absolute; top: -3px; width: 2px; height: 15px; background: #111827;}
</style>
"""

PIPELINE_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.35;
  node [shape=box style="rounded,filled" fillcolor="#FFFFFF" color="#4F46E5" fontcolor="#111827"
        fontname="Helvetica" fontsize=11 margin="0.14,0.08"];
  edge [color="#94A3B8" arrowsize=0.7];
  inputs [label="CAD render + stencil mask\\n+ part-name JSON"];
  photo [label="Real photo\\n(+ golden photo)"];
  parts [label="Per-part regions\\nvisible enough?"];
  align [label="Alignment check\\nand pose gate"];
  signals [label="Evidence signals\\ngolden · peer · CAD edges\\ncontrast · silhouette"];
  fuse [label="Weighted fusion\\n+ threshold"];
  place [label="Location check\\nshift · rotation · size"];
  out [label="PRESENT / ABSENT /\\nNOT EVALUABLE\\n+ audit images"];
  inputs -> parts; photo -> align; parts -> align; align -> signals; signals -> fuse; fuse -> place; place -> out;
}
"""


# ---------------------------------------------------------------------------- cached work


@st.cache_resource(show_spinner="Preparing CAD model, mask and golden photo…")
def get_inspector(config_path: str, mode: str, deep: bool) -> Inspector:
    return Inspector(load_config(config_path), mode=mode, deep=deep)


@st.cache_resource(show_spinner="Inspecting the photo…", max_entries=8)
def get_inspection(config_path: str, mode: str, deep: bool, photo_id: str, name: str,
                   _source: Path | bytes) -> Inspection:
    source = io.BytesIO(_source) if isinstance(_source, bytes) else _source
    return get_inspector(config_path, mode, deep).inspect(load_rgb(source), name)


@st.cache_data(show_spinner="Drawing…", max_entries=24)
def figure(key: str, kind: str, _inspection: Inspection) -> bytes:
    builders = {
        "real": lambda: viz.annotated(_inspection, "real", FIGURE_WIDTH),
        "cad": lambda: viz.annotated(_inspection, "cad", FIGURE_WIDTH),
        "panel": lambda: viz.side_by_side(_inspection, FIGURE_WIDTH),
        "location": lambda: viz.location_view(_inspection, FIGURE_WIDTH),
    }
    buffer = io.BytesIO()
    builders[kind]().save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


# ---------------------------------------------------------------------------- sidebar


def sidebar() -> tuple[str, str, bool, Path | bytes | None, str, Config]:
    """Collect every choice. Returns (config, mode, deep, photo, photo name, tuned config)."""
    with st.sidebar:
        st.markdown('<div class="pc-brand">Part<span>Check</span></div>'
                    '<div class="pc-tagline">CAD vs real part verification</div>', unsafe_allow_html=True)
        st.divider()
        configs = sorted(CONFIG_DIR.glob("*.yaml"))
        if not configs:
            st.error("No sample configuration found in configs/.")
            st.stop()
        config_path = st.selectbox("Sample", configs, format_func=lambda p: p.stem)
        cfg = load_config(config_path)

        tests = {p.name: p for p in cfg.sample.tests}
        options = [*tests, UPLOAD]
        default = next((i for i, name in enumerate(options) if DEFAULT_PHOTO_HINT in name), 0)
        choice = st.selectbox("Real photo", options, index=default)
        photo: Path | bytes | None = tests.get(choice)
        name = choice
        if choice == UPLOAD:
            upload = st.file_uploader("Photo taken from the CAD viewpoint", type=["png", "jpg", "jpeg", "bmp"])
            photo, name = (upload.getvalue(), upload.name) if upload else (None, "")
        if photo is not None:
            st.image(io.BytesIO(photo) if isinstance(photo, bytes) else str(photo), width="stretch")

        st.divider()
        has_golden = cfg.sample.reference is not None
        cad_only = st.toggle("CAD-only mode (no golden reference)", value=not has_golden, disabled=not has_golden,
                             help="Judge the photo from the CAD render, mask and part map alone.")
        has_torch = importlib.util.find_spec("torch") is not None
        deep = st.toggle("Deep features (ResNet-18)", disabled=cad_only or not has_torch,
                         help="Extra golden-vs-test similarity signal. Needs requirements-deep.txt."
                         if not has_torch else "Extra golden-vs-test similarity signal (slower).")
        mode = CAD_ONLY if cad_only else GOLDEN
        tuned = tolerance_controls(cfg, mode)
    return str(config_path), mode, deep and not cad_only, photo, name, tuned


def tolerance_controls(cfg: Config, mode: str) -> Config:
    """Sliders that re-score the stored measurements."""
    tuned = copy.deepcopy(cfg)
    offset_field = "offset_tol_mm" if mode == GOLDEN else "cad_only_offset_tol_mm"
    with st.expander("Thresholds and tolerances"):
        tuned.scoring.threshold = st.slider("Presence threshold", 0.20, 0.80, float(cfg.scoring.threshold), 0.01,
                                            help="Fused confidence needed to call a part present.")
        tuned.scoring.review_margin = st.slider("Review margin", 0.0, 0.30, float(cfg.scoring.review_margin), 0.01,
                                                help="Confidences this close to the threshold go to a human.")
        tolerance = st.slider("Position tolerance (mm)", 0.2, 5.0, float(getattr(cfg.location, offset_field)), 0.1,
                              key=f"offset_{mode}")
        setattr(tuned.location, offset_field, tolerance)
        if mode == GOLDEN:
            tuned.location.rotation_tol_deg = st.slider("Rotation tolerance (°)", 2.0, 45.0,
                                                        float(cfg.location.rotation_tol_deg), 1.0)
            tuned.location.scale_tol = st.slider("Size tolerance (fraction)", 0.02, 0.20,
                                                 float(cfg.location.scale_tol), 0.01)
        tuned.location.washer_outer_diameter_mm = st.number_input(
            "Washer outer diameter (mm)", 5.0, 100.0, float(cfg.location.washer_outer_diameter_mm), 0.5,
            help="Assumed real size; converts pixels to millimetres.")
    return tuned


# ---------------------------------------------------------------------------- headline


def headline(inspection: Inspection) -> None:
    mode = "golden-sample mode" if inspection.mode == GOLDEN else "CAD-only mode"
    st.markdown(f'<div class="pc-head"><div class="pc-title">Assembly inspection</div><div class="pc-sub">'
                f'{html.escape(inspection.sample)} · {html.escape(inspection.image_name)} · {mode} · '
                f'analyzed in {inspection.runtime_s:.1f} s</div></div>', unsafe_allow_html=True)

    counts = inspection.counts()
    evaluated = counts["present"] + counts["absent"]
    review = sum(r.review for r in inspection.results)
    if not inspection.pose_ok:
        tone, title = "warn", "CANNOT VERIFY"
        text = (f"This photo does not match the CAD viewpoint (pose score {inspection.pose_score:.2f}, needs "
                f"{inspection.pose_minimum:.2f}). No part was judged.")
    elif counts["absent"] or counts["displaced"]:
        tone, title = "fail", "FAIL"
        findings = [f"{r.part.display_name} {viz.status_of(r)}" for r in inspection.results
                    if viz.status_of(r) in ("absent", "displaced")]
        text = " · ".join(findings)
    elif review:
        tone, title = "warn", "REVIEW"
        text = f"{review} part(s) are close to the threshold and need a human look."
    else:
        tone, title = "pass", "PASS"
        text = (f"All {evaluated} evaluable parts are present and within tolerance. "
                f"{counts['not_evaluable']} parts cannot be seen from this view.")
    st.markdown(f'<div class="pc-banner pc-{tone}"><b>{title}</b><span>{html.escape(text)}</span></div>',
                unsafe_allow_html=True)

    cards = [
        ("Present", counts["present"], "#16A34A", f"of {evaluated} evaluable parts", ""),
        ("Absent", counts["absent"], "#DC2626", "in CAD, not in the photo", " alert" if counts["absent"] else ""),
        ("Not evaluable", counts["not_evaluable"], "#64748B",
         "hidden from this view" if inspection.pose_ok else "photo could not be registered", ""),
        ("Displaced", counts["displaced"], "#D97706", "present, but moved or rotated", ""),
    ]
    st.markdown('<div class="pc-kpis">' + "".join(
        f'<div class="pc-kpi{extra}" style="--accent:{colour}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="hint">{hint}</div></div>'
        for label, value, colour, hint, extra in cards) + "</div>", unsafe_allow_html=True)
    if inspection.mode == CAD_ONLY and inspection.pose_ok:
        st.caption("CAD-only mode has no known-good photo to compare with: expect smaller margins, and shifts below "
                   "the position tolerance (default 2.5 mm) or rotations are not detected.")


# ---------------------------------------------------------------------------- tabs


def figure_tab(key: str, kind: str, inspection: Inspection, caption: str) -> None:
    data = figure(key, kind, inspection)
    st.image(data, width="stretch")
    left, right = st.columns([5, 1], vertical_alignment="center")
    left.caption(caption)
    right.download_button("Download image", data, f"{Path(inspection.image_name).stem}_{kind}.jpg", "image/jpeg",
                          width="stretch", on_click="ignore", key=f"download_{kind}")


def table_rows(results: list[PartResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        loc = r.location
        rows.append({
            "#": r.part.stencil,
            "Part": r.part.display_name,
            "Verdict": [VERDICT_LABEL[viz.status_of(r)]],
            "Confidence": None if r.confidence is None else 100 * r.confidence,
            "Review": r.review,
            "Shift (mm)": loc.offset_mm if loc else None,
            "Rotation (°)": loc.rotation_deg if loc else None,
            "Visible px": r.part.visible_px,
            "CAD name": r.part.name,
        })
    return pd.DataFrame(rows)


def signal_bars(result: PartResult, threshold: float) -> str:
    def bar(title: str, note: str, value: float, mark: bool = False) -> str:
        colour = "#16A34A" if value >= threshold else "#DC2626"
        line = f'<div class="mark" style="left:{threshold:.0%}"></div>' if mark else ""
        return (f'<div class="pc-signal"><div class="row"><span>{title} <small>{note}</small></span>'
                f'<b>{value:.2f}</b></div><div class="track"><div class="fill" '
                f'style="width:{value:.0%};background:{colour}"></div>{line}</div></div>')

    parts = [bar(viz.SIGNAL_TITLE[k], f"weight {result.weights.get(k, 0):.0%}", v)
             for k, v in result.scores.items()]
    parts.append(bar("<b>Presence confidence</b>", f"threshold {threshold:.2f}", result.confidence, mark=True))
    return "".join(parts)


def evidence(inspection: Inspection, result: PartResult) -> None:
    status = viz.status_of(result)
    label = (f":{BADGE[status]}-badge[{VERDICT_LABEL[status]}] **{result.part.display_name}** · "
             f"stencil {result.part.stencil} · {result.confidence:.0%}" + (" · needs review" if result.review else ""))
    with st.expander(label, expanded=status in ("absent", "displaced")):
        crops = viz.part_crops(inspection, result, 360)
        columns = st.columns([1] * len(crops) + [1.5])
        for column, (title, crop) in zip(columns, crops.items()):
            column.image(crop, caption=title, width="stretch")
        columns[-1].markdown(signal_bars(result, inspection.threshold), unsafe_allow_html=True)
        raw = ", ".join(f"{k} {v:.3f}" for k, v in result.raw.items())
        st.caption(f"CAD name `{result.part.name}` · raw measurements: {raw}")
        if result.location and result.location.reasons:
            st.caption("Location: " + "; ".join(result.location.reasons))


def csv_bytes(inspection: Inspection) -> bytes:
    rows = [report.csv_row(inspection, r) for r in inspection.results]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def part_table(inspection: Inspection) -> None:
    evaluated = [r for r in inspection.results if r.confidence is not None]
    hidden = [r for r in inspection.results if r.confidence is None]
    views = {"Evaluated": evaluated, "All parts": inspection.results}
    left, middle, right = st.columns([4, 1, 1], vertical_alignment="bottom")
    view = left.segmented_control("Show", list(views), default="Evaluated", required=True,
                                  format_func=lambda v: f"{v} ({len(views[v])})")
    stem = Path(inspection.image_name).stem
    middle.download_button("report.json", json.dumps(report.to_dict(inspection), indent=2), f"{stem}_report.json",
                           "application/json", width="stretch", on_click="ignore")
    right.download_button("report.csv", csv_bytes(inspection), f"{stem}_report.csv", "text/csv", width="stretch",
                          on_click="ignore")
    results = sorted(views[view], key=lambda r: (ORDER[viz.status_of(r)], r.part.stencil))
    if not results:
        st.info("No part could be evaluated in this photo.")
    else:
        st.dataframe(
            table_rows(results), hide_index=True, width="stretch", placeholder="–",
            height="content" if len(results) <= 16 else 640,
            column_config={
                "#": st.column_config.NumberColumn(width="small", help="Stencil value in the mask"),
                "Part": st.column_config.TextColumn(width="medium"),
                "Verdict": st.column_config.MultiselectColumn(
                    options=list(VERDICT_LABEL.values()), color=["green", "red", "orange", "gray"]),
                "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
                "Review": st.column_config.CheckboxColumn(width="small"),
                "Shift (mm)": st.column_config.NumberColumn(format="%.2f"),
                "Rotation (°)": st.column_config.NumberColumn(format="%.1f"),
            })
        st.caption("Click a column header to sort.")

    if evaluated:
        st.subheader("Evidence per part")
        for result in sorted(evaluated, key=lambda r: (ORDER[viz.status_of(r)], r.confidence)):
            evidence(inspection, result)
    if hidden:
        with st.expander(f"Why {len(hidden)} parts are not evaluable"):
            st.dataframe(pd.DataFrame([{"#": r.part.stencil, "Part": r.part.display_name, "CAD name": r.part.name,
                                        "Visible px": r.part.visible_px, "Reason": r.part.reason} for r in hidden]),
                         hide_index=True, width="stretch")


def location_tab(key: str, inspection: Inspection) -> None:
    st.markdown("**Problem 2 prototype.** Each present fastener is searched around its expected position; the best "
                "match gives its shift, rotation and size. Parts outside tolerance are flagged as displaced.")
    scale = (f"{inspection.mm_per_px:.4f} mm per pixel, from the assumed washer outer diameter"
             if inspection.mm_per_px else "no scale reference, pixel units only")
    figure_tab(key, "location", inspection,
               f"Scale: {scale}. A single 2D view cannot measure depth or true 3D position.")
    st.info("A production system would add camera calibration, 6-DoF CAD registration, trained segmentation and "
            "metric dimension checks. The design is in docs/ARCHITECTURE.md.", icon=":material/architecture:")


def about() -> None:
    with st.expander("About the method", icon=":material/info:"):
        st.graphviz_chart(PIPELINE_DOT, width="stretch")
        st.markdown(
            "- The **mask** says where each part should appear; parts with too few visible pixels are "
            "*not evaluable*, never *missing*.\n"
            "- **Golden mode** compares every part with the same spot in a known-good photo, searching small "
            "shifts and rotations so that a moved part is still recognized as present.\n"
            "- **CAD-only mode** relies on sibling consistency, CAD edge structure, contrast and silhouette. The "
            "render's colors are never compared with the photo's.\n"
            "- Every signal is a number between 0 and 1; their weighted mean is the presence confidence.")


# ---------------------------------------------------------------------------- page


def main() -> None:
    st.set_page_config(page_title="PartCheck", page_icon=":material/precision_manufacturing:", layout="wide")
    st.html(CSS)
    config_path, mode, deep, photo, name, tuned = sidebar()
    if photo is None:
        st.markdown('<div class="pc-head"><div class="pc-title">Assembly inspection</div></div>',
                    unsafe_allow_html=True)
        st.info("Upload a photo of the assembly, taken from the same viewpoint as the CAD render.",
                icon=":material/upload_file:")
        about()
        return

    photo_id = (hashlib.sha1(photo).hexdigest() if isinstance(photo, bytes)
                else f"{photo}:{photo.stat().st_mtime_ns}")
    try:
        base = get_inspection(config_path, mode, deep, photo_id, name, photo)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"Could not inspect **{name}**: {error}")
        return
    inspection = rescore(base, tuned)
    tolerances = (tuned.scoring, tuned.location)
    key = hashlib.sha1(f"{config_path}|{mode}|{deep}|{photo_id}|{tolerances}".encode()).hexdigest()

    headline(inspection)
    tabs = st.tabs(["Real", "CAD", "Side-by-side", "Part table", "Location check (Problem 2)"], key="tab",
                   on_change="rerun")
    real, cad, panel, table, place = tabs
    if real.open:
        with real:
            figure_tab(key, "real", inspection,
                       "Green: present in CAD and photo. Red hatched: absent. Amber: moved. Gray dashed: not evaluable.")
    if cad.open:
        with cad:
            figure_tab(key, "cad", inspection, "The expected parts on the CAD render, colored by the verdict.")
    if panel.open:
        with panel:
            what = ("difference from the golden photo" if inspection.mode == GOLDEN
                    else "missing evidence per part")
            figure_tab(key, "panel", inspection, f"CAD render, annotated photo and {what}.")
    if table.open:
        with table:
            part_table(inspection)
    if place.open:
        with place:
            location_tab(key, inspection)
    about()


main()
