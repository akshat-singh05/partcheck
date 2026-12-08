"""All rendering: overlays, labels, comparison panel, zoom strips and the location view.

Layout is computed in "design units" for a 2000 px wide figure and multiplied by
``u = width / 2000``, so the same code renders screen-sized and full-resolution
outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

from partcheck import location, scorer
from partcheck.pipeline import GOLDEN, Inspection, PartResult

FONT_DIR = Path(__file__).parent / "assets" / "fonts"

GREEN = (22, 163, 74)
RED = (220, 38, 38)
AMBER = (217, 119, 6)
GREY = (100, 116, 139)
BG = (255, 255, 255)  # figure background
PANEL = (246, 247, 251)
LINE = (226, 232, 240)
TEXT = (17, 24, 39)
MUTED = (100, 116, 139)
WHITE = (255, 255, 255)
HIDDEN_ON_PHOTO = (226, 232, 240)  # dashed outline of parts that cannot be judged

STATUS_COLOUR = {"present": GREEN, "absent": RED, "displaced": AMBER, "not_evaluable": GREY}
STATUS_TITLE = {"present": "Present", "absent": "Absent", "displaced": "Displaced",
                "not_evaluable": "Not evaluable"}
SIGNAL_TITLE = {"golden": "Golden-sample similarity", "peer": "Matches sibling parts",
                "cad_edges": "CAD edge agreement", "contrast": "Stands out from surface",
                "outline": "Silhouette found", "deep": "Deep feature similarity"}


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), max(6, size))


def status_of(result: PartResult) -> str:
    if result.verdict == scorer.NOT_EVALUABLE:
        return "not_evaluable"
    if result.verdict == scorer.ABSENT:
        return "absent"
    return "displaced" if result.displaced else "present"


def describe(result: PartResult) -> str:
    """Short second line of a label."""
    status = status_of(result)
    if status == "not_evaluable":
        return "Not evaluable"
    if status == "displaced":
        loc = result.location
        text = f"Displaced · {loc.offset_mm:.1f} mm" if loc.offset_mm is not None else "Displaced"
        if loc.rotation_deg is not None and abs(loc.rotation_deg) >= 1:
            text += f", {loc.rotation_deg:+.0f}°"
        return text
    return f"{STATUS_TITLE[status]} · {result.confidence:.0%}"


# ---------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class View:
    """A crop of the image frame rendered at a chosen width."""

    x0: int
    y0: int
    x1: int
    y1: int
    width: int

    @property
    def s(self) -> float:
        return self.width / (self.x1 - self.x0)

    @property
    def height(self) -> int:
        return int(round((self.y1 - self.y0) * self.s))

    def image(self, rgb: np.ndarray, nearest: bool = False) -> np.ndarray:
        h, w = rgb.shape[:2]
        piece = rgb[max(0, self.y0):min(h, self.y1), max(0, self.x0):min(w, self.x1)]
        pad = (max(0, -self.y0), max(0, self.y1 - h), max(0, -self.x0), max(0, self.x1 - w))
        if any(pad):
            piece = cv2.copyMakeBorder(piece, *pad, cv2.BORDER_CONSTANT, value=BG)
        mode = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if self.s < 1 else cv2.INTER_CUBIC)
        return cv2.resize(piece, (self.width, self.height), interpolation=mode)

    def points(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points, np.float32) - (self.x0, self.y0)) * self.s


def object_box(inspection: Inspection, pad_x: float, pad_top: float, pad_bottom: float) -> tuple[int, int, int, int]:
    """Bounding box of the inspected object, padded (fractions of its size)."""
    boxes = ([r.part.bbox for r in inspection.results if r.verdict != scorer.NOT_EVALUABLE]
             or [r.part.bbox for r in inspection.results if r.part.bbox is not None])
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w, h = x1 - x0, y1 - y0
    return int(x0 - pad_x * w), int(y0 - pad_top * h), int(x1 + pad_x * w), int(y1 + pad_bottom * h)


def contour_of(result: PartResult) -> list[np.ndarray]:
    """Contours (with holes) of the part mask in image coordinates."""
    part = result.part
    contours, _ = cv2.findContours(np.pad(part.mask.astype(np.uint8), 1), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :] + (part.bbox[0] - 1, part.bbox[1] - 1) for c in contours if len(c) > 5]


def pose_contour(result: PartResult) -> list[np.ndarray]:
    """Outline used by the location view: the outer circle for washers, the mask contour otherwise."""
    return [result.part.hull()] if result.part.kind == "washer" else contour_of(result)


def moved_contour(result: PartResult) -> list[np.ndarray]:
    """Where the part actually is: the expected contour transformed by the measured pose."""
    loc = result.location
    matrix = cv2.getRotationMatrix2D(result.part.center, loc.rotation_deg or 0.0, loc.scale or 1.0)
    matrix[:, 2] += (loc.dx_px, loc.dy_px)
    return [c @ matrix[:, :2].T + matrix[:, 2] for c in pose_contour(result)]


# ---------------------------------------------------------------------------- drawing primitives


def _polyline(canvas: np.ndarray, points: np.ndarray, colour: tuple, thickness: int, closed: bool = True) -> None:
    pts = np.round(points * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], closed, colour, max(1, thickness), cv2.LINE_AA, shift=4)


def _dashed(canvas: np.ndarray, points: np.ndarray, colour: tuple, thickness: int, dash: float, gap: float) -> None:
    closed = np.vstack([points, points[:1]])
    steps = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    total = along[-1]
    for start in np.arange(0.0, total, dash + gap):
        t = np.linspace(start, min(start + dash, total), 8)
        segment = np.stack([np.interp(t, along, closed[:, 0]), np.interp(t, along, closed[:, 1])], axis=1)
        _polyline(canvas, segment, colour, thickness, closed=False)


def _fill(canvas: np.ndarray, mask: np.ndarray, colour: tuple, alpha: float) -> None:
    canvas[mask] = (canvas[mask] * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)


def _view_mask(view: View, result: PartResult) -> np.ndarray:
    """Part mask at view size, resampled from its crop only (no full-image allocation)."""
    part = result.part
    (x0, y0), (x1, y1) = np.round(view.points([part.bbox[:2], part.bbox[2:]])).astype(int)
    out = np.zeros((view.height, view.width), bool)
    if x1 <= x0 or y1 <= y0:
        return out
    small = cv2.resize(part.mask.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(view.width, x1), min(view.height, y1)
    out[cy0:cy1, cx0:cx1] = small[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return out


def paint_parts(canvas: np.ndarray, view: View, inspection: Inspection, u: float) -> np.ndarray:
    """Colour-coded fills and contours: green present, red hatched absent, grey dashed not evaluable."""
    out = canvas.copy()
    order = sorted(inspection.results, key=lambda r: (r.part.kind != "structure", status_of(r) == "absent"))
    yy, xx = np.mgrid[0:out.shape[0], 0:out.shape[1]]
    hatch = ((xx + yy) % max(6, int(13 * u))) < max(2, int(4 * u))
    for result in order:
        if result.part.mask is None:
            continue
        status = status_of(result)
        colour = STATUS_COLOUR[status]
        structure = result.part.kind == "structure"
        if status != "not_evaluable":
            mask = _view_mask(view, result)
            alpha = 0.0 if structure else {"present": 0.34, "absent": 0.42, "displaced": 0.34}[status]
            _fill(out, mask, colour, alpha)
            if status == "absent":
                _fill(out, mask & hatch, WHITE, 0.55)
        for contour in contour_of(result):
            points = view.points(contour)
            if status == "not_evaluable":
                _dashed(out, points, HIDDEN_ON_PHOTO, int(round(2.5 * u)), 10 * u, 7 * u)
            else:
                thick = 5 if status == "absent" else 2 if structure else 3
                if status == "absent":
                    _polyline(out, points, WHITE, int(round((thick + 3) * u)))
                _polyline(out, points, colour, int(round(thick * u)))
    return out


def _wrap(text: str, f: ImageFont.FreeTypeFont, width: float) -> list[str]:
    lines, current = [], ""
    for word in text.split(" "):
        candidate = f"{current} {word}".strip()
        if f.getlength(candidate) <= width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    return lines + [current] if current else lines


def header(width: int, u: float, title: str, subtitle: str, counts: dict[str, int]) -> Image.Image:
    """Title bar with one count chip per status."""
    bar = Image.new("RGB", (width, int(104 * u)), BG)
    draw = ImageDraw.Draw(bar)
    draw.text((32 * u, 18 * u), title, font=font(int(32 * u), True), fill=TEXT)
    draw.text((33 * u, 64 * u), subtitle, font=font(int(19 * u)), fill=MUTED)
    chip_font = font(int(21 * u), True)
    x = width - 32 * u
    for key in ("not_evaluable", "displaced", "absent", "present"):
        text = f"{STATUS_TITLE[key]}  {counts[key]}"
        w = chip_font.getlength(text) + 56 * u
        x -= w
        draw.rounded_rectangle((x, 30 * u, x + w, 76 * u), radius=23 * u, fill=PANEL,
                               outline=STATUS_COLOUR[key], width=max(1, int(2 * u)))
        draw.ellipse((x + 18 * u, 46 * u, x + 32 * u, 60 * u), fill=STATUS_COLOUR[key])
        draw.text((x + 40 * u, 53 * u), text, font=chip_font, fill=TEXT, anchor="lm")
        x -= 12 * u
    return bar


def footer(width: int, u: float, inspection: Inspection, note: str = "") -> Image.Image:
    """Legend plus the list of parts that cannot be judged from this view."""
    hidden = [r.part.display_name for r in inspection.results if r.verdict == scorer.NOT_EVALUABLE]
    body = font(int(18 * u))
    if not inspection.pose_ok:
        hidden = []
        note = (f"POSE CHECK FAILED (score {inspection.pose_score:.2f}, needs {inspection.pose_minimum:.2f}): this "
                "photo was not taken from the CAD viewpoint, so no part was judged. " + note)
    lines = _wrap("Not evaluable from this view (never reported as missing): " + ", ".join(hidden), body,
                  width - 64 * u) if hidden else []
    if note:
        lines += _wrap(note, body, width - 64 * u)
    height = int((66 + 27 * len(lines) + 10) * u)
    bar = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(bar)
    x, y = 32 * u, 34 * u
    items = [("present", "present in CAD and photo"), ("absent", "absent in photo (hatched)"),
             ("displaced", "present but moved or rotated"), ("not_evaluable", "occluded / too little visible")]
    for key, text in items:
        draw.rounded_rectangle((x, y - 11 * u, x + 22 * u, y + 11 * u), radius=5 * u, fill=STATUS_COLOUR[key])
        draw.text((x + 32 * u, y), text, font=font(int(19 * u)), fill=TEXT, anchor="lm")
        x += 32 * u + font(int(19 * u)).getlength(text) + 44 * u
    for i, line in enumerate(lines):
        draw.text((32 * u, (66 + 27 * i) * u), line, font=body, fill=MUTED)
    return bar


def stack(images: list[Image.Image], gap: int = 0) -> Image.Image:
    width = max(i.width for i in images)
    out = Image.new("RGB", (width, sum(i.height for i in images) + gap * (len(images) - 1)), BG)
    y = 0
    for image in images:
        out.paste(image, (0, y))
        y += image.height + gap
    return out


# ---------------------------------------------------------------------------- labelled overview


def _anchor(result: PartResult, side: str) -> tuple[float, float]:
    """A point *on the part* for its leader line."""
    part = result.part
    if part.kind == "structure":  # a clear spot low on the face, away from fasteners
        small = cv2.resize(np.pad(part.mask.astype(np.uint8), 1), None, fx=0.1, fy=0.1,
                           interpolation=cv2.INTER_NEAREST)
        distance = np.minimum(cv2.distanceTransform(small, cv2.DIST_L2, 3), 14)
        h, w = small.shape
        weight = np.zeros_like(distance)
        columns = slice(int(0.68 * w), int(0.86 * w)) if side == "right" else slice(int(0.14 * w), int(0.32 * w))
        weight[int(0.66 * h):int(0.78 * h), columns] = 1
        y, x = np.unravel_index(int(np.argmax(distance * weight)), distance.shape)
        return part.bbox[0] + x * 10.0, part.bbox[1] + y * 10.0
    ys, xs = np.nonzero(part.mask)
    if part.kind == "washer":
        keep = xs <= np.percentile(xs, 14) if side == "left" else xs >= np.percentile(xs, 86)
        xs, ys = xs[keep], ys[keep]
        i = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        return float(xs[i] + part.bbox[0]), float(ys[i] + part.bbox[1])
    return part.centroid


def _spread(tops: list[float], height: float, gap: float, low: float, high: float) -> list[float]:
    """Push label boxes apart (input sorted) while keeping them inside ``[low, high]``."""
    out = list(tops)
    floor = low
    for i, top in enumerate(out):
        out[i] = max(top, floor)
        floor = out[i] + height + gap
    ceiling = high
    for i in range(len(out) - 1, -1, -1):
        out[i] = min(out[i], ceiling - height)
        ceiling = out[i] - gap
    return out


def _labels(image: Image.Image, view: View, inspection: Inspection, u: float) -> Image.Image:
    """Label cards in the free margins left and right of the object, with leader lines."""
    shown = [r for r in inspection.results if r.part.mask is not None]
    box = object_box(inspection, 0, 0, 0)
    middle = (box[0] + box[2]) / 2
    left_edge = view.points([[box[0], 0]])[0][0]
    right_edge = view.points([[box[2], 0]])[0][0]
    title_font, sub_font = font(int(21 * u), True), font(int(18 * u))
    card_h, gap = 62 * u, 10 * u

    sides: dict[str, list[PartResult]] = {"left": [], "right": []}
    for result in shown:
        side = "right" if result.part.kind == "structure" else "left" if result.part.center[0] < middle else "right"
        sides[side].append(result)

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cards = []
    for side, results in sides.items():
        anchored = sorted(((view.points([_anchor(r, side)])[0], r) for r in results), key=lambda a: a[0][1])
        tops = _spread([a[1] - card_h / 2 for a, _ in anchored], card_h, gap, 12 * u, image.height - 12 * u)
        for (anchor, result), top in zip(anchored, tops):
            title, sub = result.part.display_name, describe(result)
            w = max(title_font.getlength(title), sub_font.getlength(sub)) + 40 * u
            if side == "left":
                x = max(12 * u, left_edge - 52 * u - w)
                start, elbow = (x + w, top + card_h / 2), (left_edge - 24 * u, top + card_h / 2)
            else:
                x = min(image.width - w - 12 * u, right_edge + 52 * u)
                start, elbow = (x, top + card_h / 2), (right_edge + 24 * u, top + card_h / 2)
            colour = STATUS_COLOUR[status_of(result)]
            path = [start, elbow, (float(anchor[0]), float(anchor[1]))]
            draw.line(path, fill=(255, 255, 255, 220), width=max(1, int(6 * u)), joint="curve")
            draw.line(path, fill=colour + (255,), width=max(1, int(2.5 * u)), joint="curve")
            cards.append((x, top, w, title, sub, colour, anchor))
    for x, top, w, title, sub, colour, anchor in cards:
        draw.rounded_rectangle((x, top, x + w, top + card_h), radius=10 * u, fill=BG + (242,),
                               outline=colour + (255,), width=max(1, int(2 * u)))
        draw.text((x + 18 * u, top + 9 * u), title, font=title_font, fill=TEXT)
        draw.text((x + 18 * u, top + 35 * u), sub, font=sub_font, fill=colour)
        r = 6 * u
        draw.ellipse((anchor[0] - r, anchor[1] - r, anchor[0] + r, anchor[1] + r), fill=colour + (255,),
                     outline=(255, 255, 255, 255), width=max(1, int(2 * u)))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def _brighten_cad(cad: np.ndarray) -> np.ndarray:
    """The render is very dark; lift it so contours and fills stay readable."""
    return cv2.convertScaleAbs(cad, alpha=1.7, beta=6)


def _mode_text(inspection: Inspection) -> str:
    return "golden-sample mode" if inspection.mode == GOLDEN else "CAD-only mode (no golden photo)"


def annotated(inspection: Inspection, base: str = "real", width: int = 2000) -> Image.Image:
    """Labelled overlay on the real photo (``base="real"``) or the CAD render (``base="cad"``)."""
    u = width / 2000
    x0, y0, x1, y1 = object_box(inspection, 0.40, 0.04, 0.05)
    view = View(x0, y0, x1, y1, width)
    source = inspection.test_rgb if base == "real" else _brighten_cad(inspection.cad_rgb)
    canvas = paint_parts(view.image(source), view, inspection, u)
    image = _labels(Image.fromarray(canvas), view, inspection, u)
    title = "Real photo: part presence" if base == "real" else "CAD model: expected parts, colored by result"
    subtitle = f"{inspection.sample} · {inspection.image_name} · {_mode_text(inspection)}"
    return stack([header(width, u, title, subtitle, inspection.counts()), image, footer(width, u, inspection)])


# ---------------------------------------------------------------------------- side-by-side panel


def difference_map(inspection: Inspection) -> np.ndarray:
    """Heat overlay: structural difference to the golden photo, or missing evidence in CAD-only mode."""
    gray = cv2.cvtColor(inspection.test_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    small = (w // 4, h // 4)
    base = cv2.resize(gray, small, interpolation=cv2.INTER_AREA)
    if inspection.mode == GOLDEN and inspection.reference_rgb is not None:
        ref = cv2.resize(cv2.cvtColor(inspection.reference_rgb, cv2.COLOR_RGB2GRAY), small,
                         interpolation=cv2.INTER_AREA)
        _, similarity = structural_similarity(ref, base, data_range=255, full=True, win_size=11)
        heat = np.clip((1.0 - cv2.GaussianBlur(similarity.astype(np.float32), (0, 0), 3)) * 1.8, 0, 1)
        region = np.isin(inspection.stencil, [r.part.stencil for r in inspection.results if r.part.mask is not None])
        region = cv2.resize(region.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST)
        heat *= cv2.GaussianBlur(cv2.dilate(region, np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 4)
    else:
        heat = np.zeros(base.shape, np.float32)
        for result in inspection.results:
            if result.confidence is not None and result.part.kind != "structure":
                mask = cv2.resize(result.part.full_mask((h, w)).astype(np.uint8), small,
                                  interpolation=cv2.INTER_NEAREST) > 0
                heat[mask] = 1.0 - result.confidence
    colours = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO),
                           cv2.COLOR_BGR2RGB)
    alpha = np.clip(heat * 2.2, 0, 0.92)[..., None]
    mixed = (np.dstack([base] * 3) * 0.55 * (1 - alpha) + colours * alpha).astype(np.uint8)
    return cv2.resize(mixed, (w, h), interpolation=cv2.INTER_LINEAR)


def _badges(image: Image.Image, view: View, inspection: Inspection, u: float) -> Image.Image:
    """Numbered dots (stencil values) that tie the pictures to the table underneath."""
    draw = ImageDraw.Draw(image)
    f = font(int(17 * u), True)
    for result in inspection.results:
        part = result.part
        if part.mask is None or part.kind == "structure":
            continue
        if part.kind == "washer" and part.partner is not None:  # sit on the ring, not on the bolt
            x, y = part.center[0] - 0.40 * part.diameter, part.center[1] - 0.36 * part.diameter
        elif part.partner is not None:
            x, y = part.center
        else:
            x, y = part.center[0] + 0.45 * part.diameter + 18, part.center[1] - 0.2 * part.diameter
        cx, cy = view.points([[x, y]])[0]
        r = 15 * u
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=BG, outline=STATUS_COLOUR[status_of(result)],
                     width=max(2, int(3 * u)))
        draw.text((cx, cy), str(part.stencil), font=f, fill=TEXT, anchor="mm")
    return image


def _key_table(width: int, u: float, inspection: Inspection) -> Image.Image:
    rows = [r for r in inspection.results if r.part.mask is not None]
    columns = 3
    per_column = int(np.ceil(len(rows) / columns))
    row_h = 36 * u
    image = Image.new("RGB", (width, int(per_column * row_h + 28 * u)), BG)
    draw = ImageDraw.Draw(image)
    column_w = (width - 48 * u) / columns
    name_font, value_font = font(int(19 * u)), font(int(18 * u), True)
    for i, result in enumerate(rows):
        x = 24 * u + (i // per_column) * column_w
        y = 14 * u + (i % per_column) * row_h + row_h / 2
        colour = STATUS_COLOUR[status_of(result)]
        draw.ellipse((x, y - 14 * u, x + 28 * u, y + 14 * u), fill=PANEL, outline=colour, width=max(2, int(3 * u)))
        draw.text((x + 14 * u, y), str(result.part.stencil), font=font(int(14 * u), True), fill=TEXT, anchor="mm")
        draw.text((x + 40 * u, y), result.part.display_name, font=name_font, fill=TEXT, anchor="lm")
        draw.text((x + column_w - 30 * u, y), describe(result), font=value_font, fill=colour, anchor="rm")
    return image


def side_by_side(inspection: Inspection, width: int = 2000) -> Image.Image:
    """CAD | annotated photo | difference heatmap, with header, key and legend."""
    u = width / 2000
    gap = int(12 * u)
    panel_w = (width - 4 * gap) // 3
    view = View(*object_box(inspection, 0.045, 0.045, 0.05), panel_w)
    real_title = "Real photo (annotated)"
    heat_title = ("Difference from golden photo" if inspection.mode == GOLDEN
                  else "Missing evidence per part (CAD-only)")
    panels = [
        ("CAD render", paint_parts(view.image(_brighten_cad(inspection.cad_rgb)), view, inspection, u * 0.8), True),
        (real_title, paint_parts(view.image(inspection.test_rgb), view, inspection, u * 0.8), True),
        (heat_title, view.image(difference_map(inspection)), False),
    ]
    body = Image.new("RGB", (width, view.height + int(46 * u)), BG)
    draw = ImageDraw.Draw(body)
    for i, (title, pixels, badges) in enumerate(panels):
        x = gap + i * (panel_w + gap)
        image = Image.fromarray(pixels)
        if badges:
            image = _badges(image, view, inspection, u * 0.9)
        body.paste(image, (x, int(46 * u)))
        draw.text((x + panel_w / 2, 23 * u), title, font=font(int(22 * u), True), fill=TEXT, anchor="mm")
    title = "CAD vs real part verification"
    subtitle = f"{inspection.sample} · {inspection.image_name} · {_mode_text(inspection)}"
    return stack([header(width, u, title, subtitle, inspection.counts()), body,
                  _key_table(width, u, inspection), footer(width, u, inspection)])


# ---------------------------------------------------------------------------- per-part evidence


def part_crops(inspection: Inspection, result: PartResult, size: int) -> dict[str, np.ndarray]:
    """Square crops (CAD, golden, test) around a part with its expected outline."""
    part = result.part
    half = int(max(part.diameter * 0.75, 60))
    cx, cy = (int(round(v)) for v in part.center)
    view = View(cx - half, cy - half, cx + half, cy + half, size)
    sources = {"CAD": _brighten_cad(inspection.cad_rgb)}
    if inspection.reference_rgb is not None and inspection.mode == GOLDEN:
        sources["Golden"] = inspection.reference_rgb
    sources["Test"] = inspection.test_rgb
    colour = STATUS_COLOUR[status_of(result)]
    crops = {}
    for name, source in sources.items():
        crop = view.image(source).copy()
        for contour in contour_of(result):
            if name == "Test":
                _dashed(crop, view.points(contour), colour, max(2, size // 130), size / 28, size / 45)
        crops[name] = crop
    return crops


def zoom_strip(inspection: Inspection, width: int = 2000) -> Image.Image | None:
    """One evidence row per part that is absent, displaced or close to the threshold."""
    flagged = [r for r in inspection.results
               if r.confidence is not None and (status_of(r) in ("absent", "displaced") or r.review)]
    if not flagged:
        return None
    u = width / 2000
    size = int(330 * u)
    rows = []
    for result in flagged:
        colour = STATUS_COLOUR[status_of(result)]
        row = Image.new("RGB", (width, size + int(92 * u)), PANEL)
        draw = ImageDraw.Draw(row)
        draw.rectangle((0, 0, 10 * u, row.height), fill=colour)
        draw.text((32 * u, 14 * u), result.part.display_name, font=font(int(26 * u), True), fill=TEXT)
        draw.text((32 * u, 48 * u), f"stencil {result.part.stencil} · {result.part.name}", font=font(int(17 * u)),
                  fill=MUTED)
        draw.text((width - 32 * u, 30 * u), describe(result), font=font(int(26 * u), True), fill=colour,
                  anchor="rm")
        x = 32 * u
        for name, crop in part_crops(inspection, result, size).items():
            row.paste(Image.fromarray(crop), (int(x), int(80 * u)))
            tag = font(int(18 * u), True)
            draw.rounded_rectangle((x + 8 * u, 88 * u, x + 22 * u + tag.getlength(name), 118 * u), radius=6 * u,
                                   fill=BG)
            draw.text((x + 15 * u, 103 * u), name, font=tag, fill=TEXT, anchor="lm")
            x += size + 14 * u
        _signal_bars(draw, result, inspection, x + 24 * u, 90 * u, width - 32 * u - (x + 24 * u), u)
        rows.append(row)
    u_title = Image.new("RGB", (width, int(70 * u)), BG)
    ImageDraw.Draw(u_title).text(
        (32 * u, 35 * u), f"Evidence for flagged parts · {inspection.image_name} · threshold {inspection.threshold:.0%}",
        font=font(int(27 * u), True), fill=TEXT, anchor="lm")
    return stack([u_title] + rows, gap=int(10 * u))


def _signal_bars(draw: ImageDraw.ImageDraw, result: PartResult, inspection: Inspection, x: float, y: float,
                 width: float, u: float) -> None:
    name_font, value_font = font(int(18 * u)), font(int(18 * u), True)
    label_w = 270 * u
    bar_w = width - label_w - 80 * u
    items = [(SIGNAL_TITLE[k], v, f"weight {result.weights.get(k, 0):.0%}") for k, v in result.scores.items()]
    items.append(("Presence confidence", result.confidence, "fused"))
    for i, (title, value, note) in enumerate(items):
        top = y + i * 43 * u
        final = i == len(items) - 1
        draw.text((x, top + 8 * u), title, font=value_font if final else name_font, fill=TEXT, anchor="lm")
        draw.text((x, top + 27 * u), note, font=font(int(13 * u)), fill=MUTED, anchor="lm")
        draw.rounded_rectangle((x + label_w, top + 4 * u, x + label_w + bar_w, top + 24 * u), radius=10 * u,
                               fill=LINE)
        colour = GREEN if value >= inspection.threshold else RED
        if value > 0.02:
            draw.rounded_rectangle((x + label_w, top + 4 * u, x + label_w + bar_w * value, top + 24 * u),
                                   radius=10 * u, fill=colour)
        if final:
            tx = x + label_w + bar_w * inspection.threshold
            draw.line((tx, top - 1 * u, tx, top + 29 * u), fill=TEXT, width=max(1, int(2 * u)))
        draw.text((x + label_w + bar_w + 16 * u, top + 14 * u), f"{value:.2f}", font=value_font, fill=TEXT,
                  anchor="lm")


# ---------------------------------------------------------------------------- location view (Problem 2)


def _arrow(canvas: np.ndarray, start: np.ndarray, end: np.ndarray, colour: tuple, thickness: int,
           head: float) -> None:
    """Arrow with a white halo and a head of fixed size (offsets can be only a few pixels long)."""
    vector = np.asarray(end, float) - np.asarray(start, float)
    length = float(np.hypot(*vector))
    if length < 1:
        return
    direction = vector / length
    normal = np.array([-direction[1], direction[0]])
    head = min(head, max(length * 0.9, head * 0.6))
    base = np.asarray(end, float) - direction * head
    triangle = np.round(np.array([end, base + normal * head * 0.55, base - normal * head * 0.55])).astype(np.int32)
    p0, p1 = (tuple(int(v) for v in np.round(p)) for p in (start, base))
    cv2.line(canvas, p0, p1, WHITE, thickness + 4, cv2.LINE_AA)
    cv2.polylines(canvas, [triangle], True, WHITE, 4, cv2.LINE_AA)
    cv2.line(canvas, p0, p1, colour, thickness, cv2.LINE_AA)
    cv2.fillPoly(canvas, [triangle], colour, cv2.LINE_AA)


def _rotation_arc(canvas: np.ndarray, centre: np.ndarray, radius: float, degrees: float, thickness: int) -> None:
    """Curved arrow starting at 12 o'clock, turning the way the part turned."""
    start, end = -90.0, -90.0 - degrees  # OpenCV angles run clockwise on screen, ours counter-clockwise
    c = tuple(int(v) for v in np.round(centre))
    cv2.ellipse(canvas, c, (int(radius), int(radius)), 0, min(start, end), max(start, end), AMBER, thickness,
                cv2.LINE_AA)
    a = np.deg2rad(end)
    tip = centre + radius * np.array([np.cos(a), np.sin(a)])
    travel = np.array([-np.sin(a), np.cos(a)]) * np.sign(end - start)
    _arrow(canvas, tip - travel * thickness * 4, tip + travel * thickness * 2, AMBER, thickness, thickness * 4.5)


def _paint_pose(canvas: np.ndarray, view: View, result: PartResult, u: float, close_up: bool = False) -> None:
    """Ghost outline of the expected position, outline and arrow of the measured one."""
    for contour in pose_contour(result):
        _dashed(canvas, view.points(contour), WHITE, max(1, int((3 if close_up else 2) * u)), 9 * u, 7 * u)
    for contour in moved_contour(result):
        _polyline(canvas, view.points(contour), AMBER, max(2, int((4 if close_up else 3) * u)))
    loc = result.location
    centre = result.part.center
    start = view.points([centre])[0]
    end = view.points([(centre[0] + loc.dx_px, centre[1] + loc.dy_px)])[0]
    if close_up and loc.rotation_deg is not None and abs(loc.rotation_deg) >= 3:
        _rotation_arc(canvas, start, 0.27 * result.part.diameter * view.s, loc.rotation_deg, max(2, int(4 * u)))
    _arrow(canvas, start, end, RED, max(2, int(4 * u)), (18 if close_up else 11) * u)
    cv2.circle(canvas, tuple(int(v) for v in np.round(start)), max(3, int(5 * u)), WHITE, -1, cv2.LINE_AA)


def location_view(inspection: Inspection, width: int = 2000) -> Image.Image:
    """Where each present fastener is, compared with where it is expected."""
    u = width / 2000
    measured = [r for r in inspection.results
                if r.location is not None and r.location.status != location.NOT_CHECKED]
    moved = [r for r in measured if r.displaced]
    left_w = int(width * 0.50)
    view = View(*object_box(inspection, 0.03, 0.03, 0.04), left_w)
    canvas = view.image(inspection.test_rgb).copy()
    for result in measured:
        if result.displaced:
            _paint_pose(canvas, view, result, u)
        else:
            for contour in contour_of(result):
                _polyline(canvas, view.points(contour), GREEN, max(1, int(2 * u)))
    overview = _badges(Image.fromarray(canvas), view, inspection, u)

    right_w = width - left_w
    column = Image.new("RGB", (right_w, overview.height), PANEL)
    draw = ImageDraw.Draw(column)
    y = 20 * u
    if moved:  # one close-up per flagged part
        per_row = 2 if len(moved) <= 4 else 3
        gap = 22 * u
        size = int((right_w - gap * (per_row + 1)) / per_row)
        rows = int(np.ceil(len(moved) / per_row))
        size = int(min(size, (overview.height * 0.56) / rows - 130 * u * (1 if rows == 1 else 0.6)))
        for i, result in enumerate(moved):
            x = gap + (i % per_row) * (size + gap)
            top = y + (i // per_row) * (size + 138 * u)
            centre = result.part.center
            half = int(result.part.diameter * 0.66)
            zoom = View(int(centre[0]) - half, int(centre[1]) - half, int(centre[0]) + half, int(centre[1]) + half,
                        size)
            crop = zoom.image(inspection.test_rgb).copy()
            _paint_pose(crop, zoom, result, u, close_up=True)
            column.paste(Image.fromarray(crop), (int(x), int(top)))
            loc = result.location
            ty = top + size + 10 * u
            draw.text((x, ty), result.part.display_name, font=font(int(22 * u), True), fill=AMBER)
            shift = f"shift {loc.offset_mm:.2f} mm" if loc.offset_mm is not None else "shift"
            dx, dy = round(loc.dx_px) or 0, round(loc.dy_px) or 0  # no "-0"
            lines = [f"{shift}  (Δx {dx:+d}, Δy {dy:+d} px)"]
            if loc.rotation_deg is not None:
                lines.append(f"rotation {loc.rotation_deg:+.1f}°   size ×{loc.scale:.3f}")
            lines.append(f"match score {loc.match_score:.2f}")
            for line in lines:
                ty += 29 * u
                draw.text((x, ty), line, font=font(int(18 * u)), fill=TEXT)
        y += rows * (size + 138 * u) + 8 * u
    else:
        message, colour = (("All measured parts are within tolerance.", GREEN) if measured
                           else ("Nothing could be measured in this photo.", GREY))
        draw.text((24 * u, y), message, font=font(int(24 * u), True), fill=colour)
        y += 60 * u

    heads = ["Part", "Shift", "Rotation", "Size", "Status"]
    stops = [24, 430, 590, 730, 850]
    for head, stop in zip(heads, stops):
        draw.text((stop * u, y), head, font=font(int(17 * u), True), fill=MUTED)
    y += 28 * u
    row_h = min(31 * u, (overview.height - y - 8 * u) / max(1, len(measured)))
    status_text = {location.OK: "OK", location.DISPLACED: "Displaced", location.WRONG_SIZE: "Wrong size",
                   location.UNCERTAIN: "Uncertain"}
    for result in measured:
        loc = result.location
        colour = AMBER if result.displaced else GREEN if loc.status == location.OK else GREY
        cells = [
            f"{result.part.stencil}  {result.part.display_name}",
            f"{loc.offset_mm:.2f} mm" if loc.offset_mm is not None else f"{loc.offset_px:.0f} px",
            f"{loc.rotation_deg:+.1f}°" if loc.rotation_deg is not None else "n/a",
            f"×{loc.scale:.3f}" if loc.scale is not None else "n/a",
            status_text[loc.status],
        ]
        for cell, stop in zip(cells, stops):
            draw.text((stop * u, y), cell, font=font(int(17 * u)), fill=colour if stop == stops[-1] else TEXT)
        y += row_h

    body = Image.new("RGB", (width, overview.height), PANEL)
    body.paste(overview, (0, 0))
    body.paste(column, (left_w, 0))
    scale_text = (f"scale {inspection.mm_per_px:.4f} mm/px, ASSUMING the washer outer diameter set in the config"
                  if inspection.mm_per_px else "no scale reference: pixel units only")
    method = ("measured against the golden photo" if inspection.mode == GOLDEN else
              "measured against the CAD silhouette only (coarse: about ±2 mm, rotation not judged)")
    note = Image.new("RGB", (width, int(92 * u)), BG)
    nd = ImageDraw.Draw(note)
    nd.text((32 * u, 30 * u), "White dashed = expected position · amber = measured position · red arrow = shift of "
            "the centre · amber arc = rotation · green = within tolerance", font=font(int(19 * u)), fill=TEXT,
            anchor="lm")
    nd.text((32 * u, 64 * u), f"Pose {method}; {scale_text}.", font=font(int(18 * u)), fill=MUTED, anchor="lm")
    return stack([header(width, u, "Location and size check (Problem 2 prototype)",
                         f"{inspection.sample} · {inspection.image_name} · {_mode_text(inspection)}",
                         inspection.counts()), body, note])


# ---------------------------------------------------------------------------- debug


def mask_overlay(photo: np.ndarray, inspection: Inspection, width: int = 2000) -> Image.Image:
    """Coloured stencil mask over the photo with stencil numbers (sanity check of the inputs)."""
    u = width / 2000
    view = View(*object_box(inspection, 0.12, 0.05, 0.08), width)
    canvas = view.image(photo).copy()
    stencil = view.image(inspection.stencil, nearest=True)
    palette = np.random.default_rng(7).integers(50, 255, size=(256, 3)).astype(np.float32)
    selected = stencil > 0
    canvas[selected] = (0.45 * canvas[selected] + 0.55 * palette[stencil[selected]]).astype(np.uint8)
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    for result in inspection.results:
        if result.part.mask is not None:
            x, y = view.points([result.part.centroid])[0]
            draw.text((x, y), str(result.part.stencil), font=font(int(28 * u), True), fill=WHITE, anchor="mm",
                      stroke_width=max(2, int(3 * u)), stroke_fill=TEXT)
    return image


# ---------------------------------------------------------------------------- batch writer


def render_all(inspection: Inspection, out_dir: Path, width: int = 2000, full_res: bool = False) -> dict[str, Path]:
    """Write every figure for one test image. Full-resolution copies go to ``out_dir/full``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "annotated_real": lambda w: annotated(inspection, "real", w),
        "annotated_cad": lambda w: annotated(inspection, "cad", w),
        "panel": lambda w: side_by_side(inspection, w),
        "zoom": lambda w: zoom_strip(inspection, w),
        "location": lambda w: location_view(inspection, w),
    }
    written: dict[str, Path] = {}
    x0, _, x1, _ = object_box(inspection, 0.40, 0.04, 0.05)
    for name, build in builders.items():
        image = build(width)
        path = out_dir / f"{name}.png"
        if image is None:
            path.unlink(missing_ok=True)  # no stale figure from an earlier run
            continue
        image.save(path, compress_level=4)
        written[name] = path
        if full_res:
            full = out_dir / "full" / f"{name}.jpg"
            full.parent.mkdir(exist_ok=True)
            build(max(width, x1 - x0)).save(full, quality=92)
    return written
