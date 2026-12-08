# PartCheck: CAD vs real part verification

Checks every part of a CAD model against a photo of the real assembly: **present**, **absent**, or **not visible from this view**, and flags parts that have **moved**.

![CAD, annotated photo and difference map: the top-left bolt head is missing, its washer is not](outputs/BG_00_TestImage3/panel.png)

*`BG_00_TestImage3`: the top-left bolt head has been removed while its washer is still there. The two nested parts are judged independently.*

## Results at a glance

Golden-sample mode (default), presence threshold 0.50. Numbers in brackets are presence confidences.

| Test image | Expected | Predicted | |
|---|---|---|---|
| `BG_00.png` | every evaluable part present | 13 present | ✅ |
| `BG_00_TestImage.png` | washer #10 and bolt head #24 absent | 11 present; #10 absent (0.18), #24 absent (0.10) | ✅ |
| `BG_00_TestImage2.png` | #10 and #24 present but moved | 13 present; #10 moved 0.72 mm, −70°; #24 moved 1.47 mm, −71° | ✅ |
| `BG_00_TestImage3.png` | bolt head #25 absent, washer #7 present | 12 present; #25 absent (0.33), #7 present (0.99) | ✅ |

Each image has 13 evaluable parts and 19 `NOT_EVALUABLE` ones. These expectations are asserted in [tests/test_pipeline.py](tests/test_pipeline.py).

The system also runs **without a golden photo** (CAD-only mode). It is a weaker fallback, reported as it is:

| | Golden mode | CAD-only mode |
|---|---|---|
| Presence verdicts correct (13 parts × 4 images) | 52 / 52 | 52 / 52 |
| Weakest PRESENT / strongest ABSENT confidence | 0.92 / 0.33 | 0.61 / **0.48** |
| Displacement in TestImage2 detected | yes | **no** (tolerance 2.5 mm) |
| Decisions changed by 11 photo perturbations, out of 572 | 0 | 10 verdicts, 1 location flag |

> Signal weights and calibration ramps were set using these same four photos, so these are **in-sample results**, not an estimate of field accuracy.

## Quick start

Python 3.12 (tested with 3.12.10 on Windows 11). Run from the project folder, ideally inside a virtual environment.

```powershell
python -m pip install -r requirements.txt
```

```powershell
python -m partcheck run --config configs/sample_00.yaml --out outputs/
```

```powershell
python -m streamlit run app.py
```

The CLI analyzes the four 12 MP photos in 12–15 s on a laptop CPU, spends about 10 s drawing, and writes for each one: `annotated_real.png`, `annotated_cad.png`, `panel.png`, `zoom.png` (flagged parts only), `location.png`, `report.json` and `report.csv`.

<details>
<summary>More commands, your own data, and troubleshooting</summary>

| Task | Command |
|---|---|
| Run the tests | `python -m pytest` |
| CAD-only mode | add `--mode cad_only` (written to `outputs/cad_only/`) |
| Full-resolution copies of the figures | add `--full-res` |
| Your own photos (batch) | add `--reference golden.jpg --test "shots/*.jpg"` |
| Auto-discover samples in a folder | `python -m partcheck run --data-dir some/folder` |
| Per-stencil visibility table | `python -m partcheck parts -c configs/sample_00.yaml` |
| Robustness stress test | `python -m partcheck stress-test -c configs/sample_00.yaml` |
| Optional deep features | `python -m pip install -r requirements-deep.txt`, then add `--deep` |

**Adding a sample:** copy [configs/sample_00.yaml](configs/sample_00.yaml) and point it at the files, or use `--data-dir`. Both naming schemes are recognized: `<id>_Real.jpeg`, `<id>_CAD.png`, `<id>_Mask.png`, `<id>_PartNamesToPixelMap.json`, and the supplied `BG_/FG_/Mask_` files with a JSON keyed by the mask name. The new photos must be taken from the viewpoint of the CAD render.

**Windows:** if Smart App Control blocks a freshly installed library on its first load (`An Application Control policy has blocked this file`), run the command again.

</details>

## Web app

![The app showing two absent parts](outputs/screenshots/01_real.png)

Pick or upload a photo, switch to CAD-only mode, and move the thresholds (verdicts update at once, without re-analyzing). Tabs: **Real**, **CAD**, **Side-by-side**, **Part table** and **Location check**.

<details>
<summary>Part table with per-part evidence</summary>

![Part table with verdict chips, confidence bars, crops and signal scores](outputs/screenshots/04_part_table.png)

</details>

## How it works

```mermaid
flowchart LR
    A["CAD render, stencil mask,<br/>part-name JSON"] --> B["Per-part masks<br/>clean, visibility, names"]
    P["Real photo<br/>(+ golden photo)"] --> C["Alignment check<br/>and pose gate"]
    B --> C --> D["Evidence signals"] --> E["Weighted mean<br/>and threshold"] --> F["Location check"] --> G["PRESENT / ABSENT /<br/>NOT_EVALUABLE<br/>figures, JSON, CSV"]
```

**1. Part regions.** Each stencil value is cleaned (morphological opening, largest connected component). Readable names such as *Bolt head – top-left* are derived from the part type and position; the CAD name is kept in every report.

**2. Alignment.** The test photo is matched to the golden photo (ORB + RANSAC) and the mask to the box outline. A correction is applied only if it measurably improves the fit, and the residual is logged. A photo from the wrong viewpoint is answered with *cannot verify*, never with "all parts missing".

**3. Evidence.** Each signal is calibrated to a score between 0 and 1:

| Signal | Question it answers | Golden | CAD-only |
|---|---|---|---|
| Golden-sample similarity | Does this spot look like the known-good photo? (NCC, SSIM, histogram, after searching small shifts and rotations) | 60% | – |
| Sibling consistency | Does this washer look like a real washer? Compared with its siblings in the golden photo, or, without one, only with siblings that show evidence of their own | 15% | 55% |
| CAD edge agreement | Do the edge directions match the CAD render? | 10% | 20% |
| Contrast to surroundings | Does it stand out from the surface around it? A painted-over part does not | 10% | 10% |
| Silhouette | Is the expected outline there? | 5% | 15% |
| Deep features (optional) | ResNet-18 similarity of golden and test crops | +0.20 | – |

**4. Decision.** The confidence is the weighted mean of the available signals; 0.50 or more is `PRESENT`, and values within 0.12 of the threshold are flagged for human review. There is no trained model: four images cannot train one honestly. Every raw measurement, score and weight is written to `report.json`, so any verdict can be checked by hand.

### Why three verdicts

19 of the 32 stencil values appear only as stray anti-aliasing pixels, thin slivers, or not at all. Calling them absent would raise 19 false alarms on a perfect assembly, so a part with fewer than 1,500 visible pixels is `NOT_EVALUABLE`.

One part needed a second rule. Stencil #27 has about 3,100 mask pixels (a bolt head peeking past the left side face in the CAD render), but **the golden photo shows only bedsheet at that spot**. Judging it would mean comparing bedsheet with bedsheet. It is a thin sliver against the background, and such slivers are also marked `NOT_EVALUABLE`.

### Why edge structure, not color, for the CAD comparison

The render is teal on black with synthetic materials; the real part is gray steel with reflections. Their colors and brightness do not correspond, but the directions of their edges do. Edges are compared modulo 180°, so light-on-dark still matches dark-on-light.

## Problem 2: correct location and dimensions

### Working prototype

![Displacement of the top-right washer and bolt head in TestImage2](outputs/BG_00_TestImage2/location.png)

Every present fastener is searched around its expected position, giving **Δx, Δy, rotation, size ratio and match score**. It is flagged when it moved more than 0.6 mm or 10°, or its size differs by more than 7%. Pixels are converted to millimetres by **assuming a 20 mm washer outer diameter** (about 0.078 mm/px); change it in the config.

### Production architecture

[**docs/ARCHITECTURE.md**](docs/ARCHITECTURE.md) covers calibration, 6-DoF pose estimation with CAD re-rendering, segmentation trained on synthetic renders, location and dimension checks with tolerances and measurement uncertainty, multi-view coverage, MLOps, trade-offs and a roadmap.

![Production architecture](docs/architecture.png)

<details>
<summary>The same flow as Mermaid</summary>

```mermaid
flowchart LR
    CAD[("CAD assembly<br/>+ tolerance table")] --> V["View planner"] --> S1["1 Capture and calibration"]
    CAD --> S2
    CAD --> SYN["Synthetic data"] --> S3
    S1 -->|"images, intrinsics"| S2["2 Pose and CAD registration"]
    S2 -->|"pose, mask, depth"| S3["3 Segmentation"]
    S3 -->|"instance masks"| S4["4 Location check"]
    S4 -->|"offsets in mm"| S5["5 Dimension check"]
    S5 -->|"values ± uncertainty"| S6["6 Decision and report"]
    S6 -->|"low confidence"| R["Review and retraining"] --> S3
```

</details>

## Robustness

The supplied test photos are digital edits: **98.7–99.7% of their pixels are identical to the golden photo**, which flatters any golden-sample method. `stress-test` therefore alters the test photos only (darker, brighter, warm light, two gammas, noise, blur, JPEG 40, 25 px shift, 0.8° roll, 2% closer) and counts decisions that change.

* **Golden mode:** none of 572 decisions changed ([data](outputs/robustness_golden.csv)).
* **CAD-only mode:** 10 verdicts changed, all on the removed bolt head #25 or the threaded stud #32. 8 of them were flagged for review; 2 were not. One location flag also changed ([data](outputs/robustness_cad_only.csv)).

**Several parts missing at once.** The supplied photos remove at most two parts, so every combination of the five washer + bolt-head positions was also painted out (31 photos, plate-colored fill like the supplied edits): neither mode missed a removed part or raised a false alarm.

## Assumptions and limitations

* **Leftover marks can pass as a part.** With a messier simulated removal that left smudges and highlights, 6 of 60 removed parts were read as present; 5 of those 6 were flagged for review.
* **Same camera pose as the CAD render.** Small shifts are corrected; other viewpoints are refused.
* **Four photos of one sample.** Real defects photographed again on a fixed station are needed before any accuracy claim.
* **Millimetres are only as good as the assumed washer size.** One 2D view cannot measure depth or true 3D size, and parts on other surfaces (the inner-wall nut) are only approximate.
* **Rotation of a round washer** is visible only through its shading and markings.
* **19 parts cannot be checked from this view.** They need more cameras.
* **An extra nut is not reported.** The real photo has a nut on the inner left wall that the mask does not contain. A check driven by the CAD part list cannot see it; the architecture handles it as `UNEXPECTED_EXTRA`.
* **Deep features are off by default.** The optional signal uses ResNet-18 (not DINOv2) and changed no verdict here; on its own it would have scored the removed bolt head #25 as present.

## Future work

1. Estimate the 6-DoF pose and re-render the CAD mask, removing the same-pose assumption.
2. Train segmentation on synthetic CAD renders; detect extra parts.
3. Measure dimensions against a tolerance table, with a Gauge R&R study.
4. Add views to cover hidden parts, and validate on newly photographed defects.

## Project layout

```
partcheck/        config, loaders, masks, alignment, signals, scorer, location, figures, reports, CLI
app.py            Streamlit UI
configs/          sample_00.yaml (files, thresholds, tolerances)
data/             supplied files, unmodified
outputs/          generated figures, reports and app screenshots
docs/             ARCHITECTURE.md, architecture.png and the script that draws it
tests/            ground truth and behavior tests
```
