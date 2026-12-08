# Problem 2: verifying location and dimensions against the CAD model

This is a design. The [last section](#what-the-prototype-already-does) says which parts of it exist in the code today.

## What has to change compared with Problem 1

Presence can be decided from one photo that shares the CAD camera pose. Location and size cannot, because:

| Question | What is missing today | What the design adds |
|---|---|---|
| Is the camera where the CAD render assumed it was? | Same-pose assumption | Calibration, 6-DoF pose estimation, re-rendering at that pose |
| How far off is a part, in millimetres? | One assumed pixel size | Metric calibration and back-projection onto CAD surfaces |
| Is it the right size? | No sub-pixel measurement | Geometric fitting with a stated measurement uncertainty |
| What about hidden parts? | 19 of 32 parts are invisible in the sample view | Planned multi-view coverage |
| What about parts that should not be there? | Only CAD parts are checked | A detector over the whole object |

## System overview

![Architecture diagram](architecture.png)

```mermaid
flowchart LR
    CAD[("CAD assembly<br/>STEP + tolerance table")]
    PLAN["7 · View planner<br/>coverage maps"]
    SYN["Synthetic data factory<br/>BlenderProc"]
    S1["1 · Capture and calibration"]
    S2["2 · Pose and CAD registration"]
    S3["3 · Detection and segmentation"]
    S4["4 · Location check"]
    S5["5 · Dimension check"]
    S6["6 · Decision and report"]
    ML["8 · Review and retraining loop"]

    CAD --> PLAN --> S1
    CAD --> S2
    CAD --> SYN --> S3
    S1 -->|"undistorted images, intrinsics"| S2
    S2 -->|"6-DoF pose, rendered mask and depth"| S3
    S3 -->|"instance masks, scores"| S4
    S4 -->|"matched parts, offsets in mm"| S5
    S5 -->|"measurements ± uncertainty"| S6
    S6 -->|"low-confidence cases"| ML
    ML -->|"validated models"| S3
```

## 1. Data and calibration layer

**In:** raw frames. **Out:** undistorted images, camera matrix `K`, a metric reference, a calibration ID.

* **Intrinsics:** ChArUco or checkerboard calibration with `cv2.calibrateCamera`; accept only below about 0.3 px reprojection error. Lock focus, zoom and exposure afterwards.
* **Station:** fixed camera mounts and a part fixture. ChArUco or ArUco markers on the fixture give scale and a first pose for free, and reveal a bumped camera immediately.
* **Light:** diffuse dome or bar lights, plus cross-polarizers to tame glare on zinc-plated hardware. Most field failures of vision inspection are lighting failures.
* **Resolution budget:** aim for a pixel size of about a quarter of the tightest tolerance or better. The sample photos are roughly 0.08 mm/px at the front face (assuming 20 mm washers), which suits tolerances of a few tenths of a millimetre with sub-pixel fitting.
* **Daily check:** image a gauge artifact of known size and refuse to run if it measures wrong.

## 2. Pose estimation and CAD registration

**In:** undistorted image, CAD mesh. **Out:** pose `T_camera←part`, residual, and renders at that pose.

1. **Coarse pose**, in order of preference: fixture markers; a keypoint network on CAD landmarks followed by `cv2.solvePnPRansac`; a model-based estimator such as FoundationPose or MegaPose when the part is placed freely.
2. **Refinement:** optimize the six pose parameters so that CAD edges rendered at the pose land on image edges (robust chamfer distance, Levenberg-Marquardt).
3. **Gate:** if the reprojection residual is too high, report *cannot verify* instead of judging parts.
4. **Re-render** the CAD at the refined pose with Open3D, PyTorch3D, nvdiffrast or Blender to get the **stencil mask, depth and normals**.

This removes the same-pose assumption: the mask that Problem 1 receives as a file is now generated for whatever pose the part actually has, together with each part's expected 3D centre, axis and visible fraction.

## 3. Per-part detection and segmentation

**In:** image regions around expected parts (and the whole object for extras). **Out:** instance masks with class and score.

* **Model:** instance segmentation, either Mask R-CNN (torchvision, permissive license) or YOLOv8-seg (faster; check the AGPL or enterprise license).
* **Training data:** thousands of synthetic renders from the CAD with domain randomization (BlenderProc: lights, materials, backgrounds, camera jitter), including **removed, shifted, rotated, wrong-size and added parts**, so labels are free and defects are not rare. A few hundred labelled real photos close the reality gap.
* **Annotation and refinement:** SAM 2 prompted with the projected CAD mask speeds up labelling and sharpens boundaries.
* **Unknown defects:** an anomaly detector trained on good samples (PatchCore, via `anomalib`) over structure surfaces catches what no class covers.
* **Fallback:** the classical golden-sample check from Problem 1 runs beside the network. Disagreement sends the part to review.

## 4. Location check

**In:** detections, expected instances from stage 2. **Out:** one match per expected part with its offset.

1. **Assignment:** Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) with cost `a·(1 − IoU) + b·centroid distance / part size + class mismatch penalty`, gated so that a distant detection can never be matched.
2. **Unmatched expected part** that should be visible → `ABSENT`. **Unmatched detection** → `UNEXPECTED_EXTRA`. The sample photos contain a real example: a nut on the inner left wall that the CAD view does not list.
3. **2D → 3D:** cast a ray through the detected centre and intersect it with the part's mounting surface from the CAD model (known after stage 2), or read a depth sensor. The offset is reported in millimetres **in the part's own coordinate frame**, which is what an assembler can act on.
4. **Rotation** only where it is observable (hex flats, slots, keyed features). A plain washer has none.

## 5. Dimension check

**In:** matched instances. **Out:** measured value, nominal, tolerance, uncertainty, pass/fail/inconclusive.

Rectify each region onto its CAD surface plane first (this removes perspective), then fit geometry to sub-pixel edges:

| Feature | Fit | Nominal and tolerance from | Sensor |
|---|---|---|---|
| Washer outer and inner diameter | ellipse / circle (`cv2.fitEllipse`, RANSAC) | CAD + tolerance table | calibrated camera |
| Nut and bolt-head width across flats (e.g. M8 vs M10) | regular hexagon | CAD + tolerance table | calibrated camera |
| Plate edges, slot width, hole spacing | line pairs, circle centres | CAD + tolerance table | calibrated camera |
| Washer seated, bolt protrusion, plate flatness | plane and height fit | CAD + tolerance table | stereo or structured light |

* The **tolerance table** is versioned data, not code: `part, feature, nominal, lower, upper, datum`, in the spirit of GD&T.
* **Decision rule (ISO 14253-1):** pass only if the value is inside tolerance by more than the measurement uncertainty `U`; fail only if it is outside by more than `U`; otherwise *inconclusive* and send to review.
* Validate with a **Gauge R&R study** against a CMM or caliper reference before any number is trusted.

## 6. Decision and reporting

| Part status | Meaning |
|---|---|
| `PRESENT` | found where expected, within tolerance |
| `ABSENT` | should be visible, not found |
| `DISPLACED` | found, position or rotation out of tolerance |
| `WRONG_SIZE` | found, dimension out of tolerance |
| `UNEXPECTED_EXTRA` | something the CAD model does not contain |
| `NOT_EVALUABLE` | no view sees enough of it |

* **Assembly result:** `FAIL` if any part is absent, displaced, wrong-size or extra; `REVIEW` if anything is inconclusive or a safety-relevant part is not evaluable; otherwise `PASS`.
* **Audit trail per unit:** serial number, raw and annotated images, per-part measurements, confidence, model, CAD, calibration and config versions. Results go to the MES over REST or OPC UA.

## 7. Multi-view coverage

One view cannot see everything: here the nuts behind the walls and stencils 29–31 are fully occluded.

* **Plan from CAD, before building the station:** render a part-ID mask from many candidate camera poses and record each part's visible pixels (a coverage matrix).
* **Choose views** by greedy set cover until every part is sufficiently visible in at least one, preferably two. Realize them as several fixed cameras, a turntable, or a robot-mounted camera.
* **Fuse** per part: use the view with the best visibility and lowest incidence angle; conflicting verdicts go to review.
* A part no view can reach (closed cavities) is listed explicitly as needing a different check, such as an endoscope or a torque-station record.

## 8. MLOps and operations

* **Human in the loop:** low-confidence and inconclusive parts appear in a review queue with crops; the operator's answer is logged as a label.
* **Active learning:** retrain on reviewed cases, disagreements between classical and learned checks, and new lighting or supplier variants.
* **Versioning and gates:** data with DVC, models with MLflow; a release must pass a frozen defect set (like `tests/test_pipeline.py` here) with agreed limits on escapes and false rejects.
* **Drift monitoring:** distribution of confidences, pose residuals, brightness and sharpness, review rate per part.
* **Latency targets per view** (design goals, not measurements): capture 0.1 s, pose 0.3 s, segmentation 0.1 s on an edge GPU (ONNX Runtime or TensorRT), measurement and report 0.3 s; under 1 s per view.

## 9. Trade-offs, limitations and roadmap

| Choice | Gain | Cost |
|---|---|---|
| Golden-sample comparison | works with one good photo, very sensitive | needs the same pose and similar light |
| Learned segmentation on synthetic data | tolerates pose, light and background | training effort, reality gap, needs monitoring |
| Classical geometric fitting for dimensions | traceable, explainable, certifiable | needs clean edges and good lighting |
| 2D cameras only | cheap, fast | weak on depth, height and tilt |
| Adding stereo or structured light | true 3D | cost; shiny metal is hard for depth sensors |

**Known hard cases:** specular highlights, dark parts on dark surfaces, thin washers seen edge-on, identical parts of slightly different grade (not visually separable), and torque or material, which a camera cannot verify at all.

**Roadmap**

| Phase | Deliverable | Exit criterion |
|---|---|---|
| 0 (this repository) | presence, coarse 2D displacement, reports, UI | correct on the supplied cases |
| 1 | fixed station, calibration, markers, pose gate | stable pose and scale across a week |
| 2 | CAD re-rendering at estimated pose, synthetic data, segmentation | agreed escape and false-reject rates on real defects |
| 3 | dimension fitting with tolerance table and uncertainty | Gauge R&R accepted |
| 4 | multi-view, review queue, monitoring, MES link | pilot line sign-off |

## What the prototype already does

| Design stage | In this repository | Not yet |
|---|---|---|
| 1 Calibration | EXIF-correct loading, light normalization | intrinsics, fiducials |
| 2 Registration | ORB homography to the golden photo, CAD outline refinement, pose gate | 6-DoF pose, re-rendering |
| 3 Detection | multi-signal classical scorer, optional ResNet-18 features | trained segmentation, extras |
| 4 Location | 2D shift, rotation and scale of each fastener, flagged against tolerances | 3D back-projection, Hungarian matching |
| 5 Dimensions | relative size of a part compared with the golden photo | metric feature fitting, tolerance table |
| 6 Reporting | JSON, CSV, annotated images, web UI | serial traceability, MES |
| 7–8 | review flag near the threshold | multi-view, retraining, monitoring |
