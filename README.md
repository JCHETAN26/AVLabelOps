# LabelOps — Intrinsic Label-QA for 3D Autonomous-Vehicle Annotations

**A deterministic engine that finds probably-wrong 3D bounding-box labels in AV datasets — each flag backed by hard evidence from the sensor data itself, not a model's opinion.**

Autonomous-driving perception stacks (e.g. [Autoware](https://autoware.org/)) are trained and evaluated on millions of human-drawn 3D boxes. When those labels are wrong — a car tagged as a truck, a box in the wrong place, a box around empty space — the model silently learns the mistake. At dataset scale nobody can check every label by hand. LabelOps reads the annotations and returns a **ranked queue of the ones most likely to be wrong**, so a reviewer inspects a handful instead of everything.

Every detector is **deterministic and sensor-grounded** (physics + per-instance consistency), so there is **no model in the trust path** and every flag is something a perception engineer can verify by looking.

---

## What it detects

| Signal | Tier | What it catches |
|---|---|---|
| **Temporal** | core | The same tracked object labeled two different classes across frames (`class_flicker`); a box that jumps a physically impossible distance between frames (`teleport`); a box that suddenly changes size (`size_jump`) |
| **Geometric** | core | A box whose dimensions fall far outside its own class's observed distribution — data-calibrated bounds (1.5× the class p99), so legitimate size diversity is *not* flagged (`size_implausible`) |
| **Cross-modal** | advisory | A box with zero LiDAR + radar returns, at a range where the sensors should see something — a candidate "ghost" box (`ghost_box`) |

The **core tier** (temporal + geometric) is high-precision; **cross-modal** ghost detection is confound-limited on camera+LiDAR fusion (monocular depth ambiguity), so it is ranked below and treated as advisory. Knowing which signals to trust is part of the design, not an afterthought.

---

## Results

All numbers come from an **injection benchmark** (the [Schubert et al., WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Schubert_Identifying_Label_Errors_in_Object_Detection_Datasets_by_Loss_Inspection_WACVW_2024_paper.html) methodology): plant known errors into clean labels, run the engine, and measure detection against the answer key. This is the accepted way to validate a label-error detector — separate from any claim of finding errors in the wild.

### Cross-dataset generalization

The same engine, **never tuned on KITTI**, reproduces its nuScenes performance on a different sensor rig and new object classes (Tram, Cyclist, Van):

| Metric | nuScenes (18,538 boxes) | KITTI (47,262 boxes) |
|---|---|---|
| Injected-error recall (core signals) | **1.00** | **1.00** |
| Ghost recall (cross-modal) | **1.00** | **1.00** |
| Clean false alarms (core tier) | **0** | **0** |
| Precision vs injected | 0.67 | 0.86 |

### Active-learning ROI — the reason it's worth adopting

If reviewers work in the engine's ranked order, they catch every error while inspecting a tiny fraction of the data (nuScenes, 5 randomized trials, ~124 injected errors among 18,538 boxes):

| Strategy | Review effort to catch **all** errors | Cumulative-gain AUC |
|---|---|---|
| **LabelOps ranking** | **~1%** of boxes | **0.995** |
| Intrinsic uncertainty (LiDAR point count) | ~97% | 0.64 |
| Random | ~99% | 0.50 |

→ roughly **90× less manual review** than checking labels in arbitrary order.

### Confounds found and fixed (the engineering, not just the metric)

- **Ego-motion confound (KITTI).** KITTI logs box positions in the *moving-vehicle* frame, so a naive port flags every object the car drives past as "teleporting" — **129 false detections**. Compensating ego-motion with the GPS/IMU (`oxts`) pose chain (`cam → velo → imu → global`) drops that to **0** with recall preserved.
- **Ghost detection on KITTI.** KITTI labels ship no LiDAR point counts. We compute them from the **raw velodyne point clouds** (point-in-oriented-box test in the camera frame), enabling cross-modal detection: **100% recall on injected ghosts, 0 false positives** across 1,286 scanned boxes.
- **Blind-spot ghosts (nuScenes).** ~54 real cars sit in the LiDAR near-field blind spot with 0 returns. An off-the-shelf camera cross-check (used only to *reject* false positives, never to create flags) suppresses all 54 while keeping the trust path deterministic.

---

## An honest note on "did it find real errors?"

No — and that's expected. The public datasets used here (nuScenes, KITTI) are professionally curated and are **clean for these error types**: both assign one class and one size per track, so temporal/geometric errors cannot occur in the ground truth by construction, and the LiDAR scan confirms no ghost boxes. That is exactly why the engine is validated by **injection** (plant known errors, measure detection) rather than by a vanity "found errors in the wild" claim. Pointed at a real team's raw, uncleaned annotations, the same detectors surface actual mistakes.

---

## Demo

`web/index.html` is a **self-contained, privacy-preserving** demo — open it in any browser. It runs a faithful JavaScript port of the core engine **client-side** (nothing is uploaded), so you can either watch it catch planted errors in nuScenes or drop in your own nuScenes annotation tables and get your real error queue. Each finding is paired with the camera view (flagged box in red) and an orbitable LiDAR point cloud.

---

## Quickstart

The engine is pure Python + NumPy. The datasets are **not** included (licensing + size) — see [Datasets](#datasets--attribution).

```bash
# Python 3.11 recommended (ML wheels). Using uv:
uv venv --python 3.11 spike/.venv
VIRTUAL_ENV=spike/.venv uv pip install -r spike/requirements-core.txt

# Run the unit tests (no dataset download needed — synthetic fixtures)
for t in test_detectors test_kitti_adapter test_active_learning test_kitti_lidar; do
  spike/.venv/bin/python tests/$t.py
done

# Injection benchmark on nuScenes
spike/.venv/bin/python -m labelops.benchmark --dataroot Dataset_AVLabel

# Cross-dataset benchmark on KITTI (labels + oxts + calib; velodyne subset optional)
spike/.venv/bin/python -m labelops.benchmark_kitti --dataroot Dataset_KITTI

# Active-learning selection study
spike/.venv/bin/python -m labelops.active_learning --dataroot Dataset_AVLabel --seeds 5

# Rebuild the self-contained demo page
spike/.venv/bin/python -m labelops.build_demo_page
```

**Tests: 24/24 passing** (12 detector + 4 KITTI adapter + 4 active-learning + 4 point-in-box), all CI-friendly with synthetic fixtures — no dataset download required.

---

## Project structure

```
labelops/
  core.py             # Annotation/Finding schema, the 3 detectors, engine, nuScenes adapter
  benchmark.py        # injection benchmark on nuScenes
  kitti.py            # KITTI Tracking adapter + ego-motion (oxts) compensation
  kitti_lidar.py      # per-box LiDAR point counts from raw velodyne (enables ghost detection)
  benchmark_kitti.py  # cross-dataset benchmark (ego confound, core tier, cross-modal)
  active_learning.py  # error-discovery lift study (ours vs random vs uncertainty)
  camera_verify.py    # off-the-shelf camera cross-check (rejects false positives only)
  precompute.py       # builds the static demo bundle
  build_demo_page.py  # inlines the bundle into a self-contained web/index.html
  demo_template.html  # the demo UI + client-side JS engine port
tests/                # 24 synthetic-fixture unit tests, no downloads
web/index.html        # self-contained demo (open in a browser)
docs/BUILD_PLAN.md    # architecture / build plan
```

---

## Datasets & attribution

Datasets are gitignored and must be obtained from their sources under their own licenses:

- **nuScenes** — [nuscenes.org](https://www.nuscenes.org/), © Motional, licensed **CC BY-NC-SA 4.0** (non-commercial). A few downsized nuScenes camera frames are inlined in `web/index.html` for demonstration under non-commercial research use.
- **KITTI Tracking** — [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/eval_tracking.php), licensed **CC BY-NC-SA 3.0** (non-commercial).

This project is for **non-commercial research and portfolio demonstration**.

---

## Methodology references

- Schubert et al., *Identifying Label Errors in Object Detection Datasets by Loss Inspection*, WACV 2024 — injection-benchmark methodology.
- Northcutt et al., *Confident Learning*, JAIR 2021 — label-error estimation.
- Miro et al., WACV 2026 — motion-model 3D box QA (temporal signals).
- Penquitt et al., 2026 — SOTA detectors miss a large fraction of label errors (motivation).
