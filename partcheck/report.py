"""Machine-readable reports (JSON, CSV) and the terminal summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from partcheck import scorer
from partcheck.pipeline import Inspection, PartResult
from partcheck.viz import status_of

SIGNALS = ("golden", "peer", "cad_edges", "contrast", "outline", "deep")
STYLE = {"present": "green", "absent": "bold red", "displaced": "bold yellow", "not_evaluable": "dim"}


def _round(value, digits: int = 4):
    if isinstance(value, float):
        return round(value, digits) + 0.0  # turns -0.0 into 0.0
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    return value


def part_record(result: PartResult, threshold: float) -> dict:
    """Everything known about one part, enough to audit its verdict by hand."""
    part = result.part
    return {
        "stencil": part.stencil,
        "node_id": part.node_id,
        "name": part.name,
        "display_name": part.display_name,
        "type": part.kind,
        "verdict": result.verdict,
        "confidence": _round(result.confidence) if result.confidence is not None else None,
        "margin": _round(result.confidence - threshold) if result.confidence is not None else None,
        "needs_review": result.review,
        "reason": part.reason or None,
        "visible_px": part.visible_px,
        "raw_px": part.raw_px,
        "bbox": list(part.bbox) if part.bbox else None,
        "centroid": _round(list(part.centroid), 1) if part.centroid else None,
        "signals": {
            "scores": _round(result.scores),
            "weights": _round(result.weights),
            "raw": _round(result.raw),
        },
        "location": _round(result.location.to_dict()) if result.location else None,
    }


def to_dict(inspection: Inspection) -> dict:
    return {
        "sample": inspection.sample,
        "image": inspection.image_name,
        "mode": inspection.mode,
        "presence_threshold": inspection.threshold,
        "counts": inspection.counts(),
        "pose_check": {"passed": inspection.pose_ok, "score": _round(inspection.pose_score),
                       "minimum": inspection.pose_minimum},
        "mm_per_px": _round(inspection.mm_per_px, 6) if inspection.mm_per_px else None,
        "alignment": _round(inspection.alignment, 6),
        "parts": [part_record(r, inspection.threshold) for r in inspection.results],
    }


def write_json(inspection: Inspection, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(inspection), indent=2), encoding="utf-8")
    return path


def csv_row(inspection: Inspection, result: PartResult) -> dict:
    loc = result.location
    row = {
        "image": inspection.image_name,
        "mode": inspection.mode,
        "stencil": result.part.stencil,
        "name": result.part.name,
        "display_name": result.part.display_name,
        "verdict": result.verdict,
        "confidence": "" if result.confidence is None else f"{result.confidence:.4f}",
        "needs_review": result.review,
        "visible_px": result.part.visible_px,
    }
    row.update({f"score_{k}": f"{result.scores[k]:.4f}" if k in result.scores else "" for k in SIGNALS})
    row.update({
        "location_status": loc.status if loc else "",
        "dx_px": f"{loc.dx_px:.2f}" if loc else "",
        "dy_px": f"{loc.dy_px:.2f}" if loc else "",
        "offset_mm": f"{loc.offset_mm:.3f}" if loc and loc.offset_mm is not None else "",
        "rotation_deg": f"{loc.rotation_deg:.1f}" if loc and loc.rotation_deg is not None else "",
        "scale": f"{loc.scale:.4f}" if loc and loc.scale is not None else "",
        "reason": result.part.reason or ("; ".join(loc.reasons) if loc else ""),
    })
    return row


def write_csv(inspections: list[Inspection], path: Path) -> Path:
    rows = [csv_row(i, r) for i in inspections for r in i.results]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:  # BOM: Excel shows dashes correctly
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def margins(inspections: list[Inspection]) -> dict[str, float | None]:
    """How far the verdicts are from flipping: weakest PRESENT and strongest ABSENT confidence."""
    present = [r.confidence for i in inspections for r in i.results if r.verdict == scorer.PRESENT]
    absent = [r.confidence for i in inspections for r in i.results if r.verdict == scorer.ABSENT]
    return {"lowest_present": min(present) if present else None, "highest_absent": max(absent) if absent else None}


def print_inspection(inspection: Inspection, console: Console) -> None:
    counts = inspection.counts()
    title = (f"{inspection.image_name}  [{inspection.mode}]  "
             f"present {counts['present']} · absent {counts['absent']} · displaced {counts['displaced']} · "
             f"not evaluable {counts['not_evaluable']}")
    table = Table(title=title, title_justify="left", header_style="bold")
    for name, justify in (("#", "right"), ("Part", "left"), ("Verdict", "left"), ("Conf.", "right"),
                          ("golden", "right"), ("peer", "right"), ("edges", "right"), ("contr.", "right"),
                          ("outl.", "right"), ("Location", "left")):
        table.add_column(name, justify=justify, no_wrap=True)
    for result in inspection.results:
        if result.verdict == scorer.NOT_EVALUABLE:
            continue
        status = status_of(result)
        loc = result.location
        where = ""
        if loc and result.displaced:
            where = f"{loc.status} {loc.offset_mm or 0:.2f} mm"
            if loc.rotation_deg is not None:
                where += f" {loc.rotation_deg:+.0f}°"
        elif loc:
            where = {"OK": "ok", "NOT_CHECKED": "-", "UNCERTAIN": "uncertain"}.get(loc.status, loc.status)
        verdict = result.verdict + (" (review)" if result.review else "")
        cells = [f"{result.scores[k]:.2f}" if k in result.scores else "-" for k in SIGNALS[:5]]
        table.add_row(str(result.part.stencil), result.part.display_name, f"[{STYLE[status]}]{verdict}[/]",
                      f"{result.confidence:.2f}", *cells, where)
    console.print(table)
    if not inspection.pose_ok:
        console.print(f"[bold red]POSE CHECK FAILED[/] (score {inspection.pose_score:.2f} < "
                      f"{inspection.pose_minimum:.2f}): not the CAD viewpoint, no part was judged.\n")
        return
    hidden = [str(r.part.stencil) for r in inspection.results if r.verdict == scorer.NOT_EVALUABLE]
    console.print(f"[dim]Not evaluable in this view (stencils): {', '.join(hidden)}[/]\n")


def print_batch(inspections: list[Inspection], console: Console) -> None:
    table = Table(title="Batch summary", title_justify="left", header_style="bold")
    for name in ("Image", "Present", "Absent", "Displaced", "Not eval.", "Absent parts", "Displaced parts"):
        table.add_column(name, justify="left" if "part" in name or name == "Image" else "right")
    for inspection in inspections:
        c = inspection.counts()
        absent = ", ".join(r.part.display_name for r in inspection.results if r.verdict == scorer.ABSENT)
        moved = ", ".join(r.part.display_name for r in inspection.results if r.displaced)
        table.add_row(inspection.image_name, str(c["present"]), str(c["absent"]), str(c["displaced"]),
                      str(c["not_evaluable"]), absent or "-", moved or "-")
    console.print(table)
    m = margins(inspections)
    if m["lowest_present"] is not None:
        text = f"Decision margins (threshold {inspections[0].threshold:.2f}): lowest PRESENT {m['lowest_present']:.2f}"
        if m["highest_absent"] is not None:
            text += f", highest ABSENT {m['highest_absent']:.2f}"
        console.print(text)
