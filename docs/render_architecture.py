"""Render ``docs/architecture.png`` (no Graphviz or Node needed): ``python docs/render_architecture.py``."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "partcheck" / "assets" / "fonts"

INK, PANEL, TEXT, MUTED = (11, 17, 32), (23, 32, 51), (248, 250, 252), (148, 163, 184)
BLUE, AMBER, GREEN, VIOLET, LINE = (56, 189, 248), (245, 158, 11), (34, 197, 94), (167, 139, 250), (100, 116, 139)

W, H = 2400, 1580
BOX_W = 620
COLUMNS = (70, 890, 1710)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def box(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, accent: tuple, number: str, title: str,
        lines: list[str]) -> None:
    draw.rounded_rectangle((x, y, x + w, y + h), radius=20, fill=PANEL, outline=accent, width=3)
    left = x + 28
    if number:
        draw.ellipse((x + 24, y + 20, x + 72, y + 68), fill=accent)
        draw.text((x + 48, y + 44), number, font=font(26, True), fill=INK, anchor="mm")
        left = x + 92
    draw.text((left, y + 44), title, font=font(28, True), fill=TEXT, anchor="lm")
    for i, line in enumerate(lines):
        draw.text((x + 28, y + 94 + 34 * i), line, font=font(21), fill=MUTED)


def arrow(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]], colour: tuple = LINE, label: str = "",
          at: tuple[int, int] | None = None, anchor: str = "mm") -> None:
    draw.line(points, fill=colour, width=5, joint="curve")
    (x0, y0), (x1, y1) = points[-2], points[-1]
    dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    draw.polygon([(x1, y1), (x1 - 20 * dx - 12 * dy, y1 - 20 * dy - 12 * dx),
                  (x1 - 20 * dx + 12 * dy, y1 - 20 * dy + 12 * dx)], fill=colour)
    if label and at:
        draw.multiline_text(at, label, font=font(19), fill=TEXT, anchor=anchor, align="center", spacing=6)


def render(path: Path) -> None:
    image = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(image)
    draw.text((70, 54), "Presence, location and dimension verification against CAD", font=font(42, True), fill=TEXT,
              anchor="lm")
    draw.text((70, 104), "Production design (Problem 2). Numbers match the sections of ARCHITECTURE.md.",
              font=font(23), fill=MUTED, anchor="lm")

    left, middle, right = COLUMNS
    top, mid, low, loop = 160, 480, 900, 1330

    box(draw, left, top, BOX_W, 244, VIOLET, "7", "View plan and station",
        ["Coverage matrix from CAD renders", "Greedy set cover picks the views", "Fixed cameras or turntable",
         "Diffuse light, ArUco fixture"])
    box(draw, middle, top, BOX_W, 244, VIOLET, "", "CAD assembly",
        ["STEP model, part IDs and classes", "Mounting surfaces and axes", "Versioned tolerance table",
         "(nominal, lower, upper, datum)"])
    box(draw, right, top, BOX_W, 244, VIOLET, "", "Synthetic data factory",
        ["BlenderProc, domain randomization", "Missing / moved / wrong / extra parts", "Free pixel labels",
         "+ few real labels (SAM 2 assisted)"])

    box(draw, left, mid, BOX_W, 290, BLUE, "1", "Capture and calibration",
        ["ChArUco intrinsics (OpenCV)", "Undistortion, locked exposure", "Fiducials give scale and",
         "first pose", "Daily gauge-artifact check"])
    box(draw, middle, mid, BOX_W, 290, BLUE, "2", "Pose and CAD registration",
        ["Coarse: markers, PnP keypoints", "or FoundationPose", "Refine: CAD edges to image edges",
         "Gate: high residual = cannot verify", "Re-render with Open3D / PyTorch3D"])
    box(draw, right, mid, BOX_W, 290, BLUE, "3", "Detection and segmentation",
        ["Mask R-CNN or YOLOv8-seg", "SAM 2 boundary refinement", "PatchCore for unknown defects",
         "Golden-sample check runs beside", "it; disagreement goes to review"])

    box(draw, right, low, BOX_W, 290, AMBER, "4", "Location check",
        ["Hungarian assignment on IoU +", "centroid distance + class", "Unmatched: ABSENT or EXTRA",
         "Back-project onto CAD surface", "or depth: offsets in mm"])
    box(draw, middle, low, BOX_W, 290, AMBER, "5", "Dimension check",
        ["Rectify to the part plane", "Sub-pixel circle, hexagon, line fits", "Compare with tolerance table",
         "ISO 14253-1 rule with uncertainty U", "Stereo / structured light for height"])
    box(draw, left, low, BOX_W, 290, GREEN, "6", "Decision and report",
        ["PRESENT  ABSENT  DISPLACED", "WRONG_SIZE  UNEXPECTED_EXTRA", "NOT_EVALUABLE",
         "Assembly PASS / FAIL / REVIEW", "Audit images, JSON, MES (OPC UA)"])
    box(draw, left, loop, right + BOX_W - left, 180, VIOLET, "8", "Review and MLOps loop",
        ["Human review queue for low confidence  ·  active learning  ·  versioned data (DVC) and models (MLflow)",
         "Release gate on a frozen defect set  ·  drift monitoring  ·  latency target under 1 s per view"])

    centre = [x + BOX_W // 2 for x in COLUMNS]
    for column in range(3):
        arrow(draw, [(centre[column], top + 244), (centre[column], mid)])
    arrow(draw, [(middle, top + 115), (left + BOX_W, top + 115)])
    arrow(draw, [(middle + BOX_W, top + 115), (right, top + 115)])

    gap_a, gap_b = (left + BOX_W + middle) // 2, (middle + BOX_W + right) // 2
    arrow(draw, [(left + BOX_W, mid + 145), (middle, mid + 145)], BLUE, "images\n+ K", (gap_a, mid + 100))
    arrow(draw, [(middle + BOX_W, mid + 145), (right, mid + 145)], BLUE, "pose,\nrendered\nmask + depth",
          (gap_b, mid + 75))
    arrow(draw, [(centre[2], mid + 290), (centre[2], low)], BLUE, "instance masks + scores",
          (centre[2] - 24, mid + 355), anchor="rm")
    arrow(draw, [(right, low + 145), (middle + BOX_W, low + 145)], AMBER, "matched\nparts,\noffsets mm",
          (gap_b, low + 75))
    arrow(draw, [(middle, low + 145), (left + BOX_W, low + 145)], AMBER, "values\n± U", (gap_a, low + 100))
    arrow(draw, [(centre[0], low + 290), (centre[0], loop)], GREEN, "low confidence, inconclusive",
          (centre[0] + 24, low + 360), anchor="lm")
    edge = right + BOX_W
    arrow(draw, [(edge, loop + 90), (edge + 40, loop + 90), (edge + 40, mid + 145), (edge, mid + 145)], VIOLET)
    draw.text((edge - 10, loop - 30), "validated models  ↑", font=font(19), fill=TEXT, anchor="rm")

    image.save(path)


if __name__ == "__main__":
    render(ROOT / "docs" / "architecture.png")
