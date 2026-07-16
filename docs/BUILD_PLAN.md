# LabelOps — Build Plan

**An intrinsic label-QA engine for 3D autonomous-vehicle annotations.**
Point it at a dataset (sensor frames + 3D labels), and it returns a ranked queue of labels
that are *probably wrong* — each backed by hard, physical evidence — plus a re-annotation
export and a measured detection benchmark.

Status: **core engine built + benchmarked** (recall 1.00 on injected errors, 2.9 false
alarms / 1k boxes). This document is the canonical plan; it supersedes the earlier
`labelops_swarm_plan.md` and `AVLabelOps_TECH_DEPTH_PLAN.md` (kept for reference only).

---

## 1. Goal & customer (honest)

The customer is a **hiring manager / senior perception-data engineer** at an AV company
(Waymo, Nuro, Zoox, Aurora, trucking-AV, robotics). The blunt truth we validated with the
market survey: the big AV players *build this in-house* (e.g., Cruise acquired Aquarium), so
this is **not a product we sell to them** — it is the artifact that proves we can build the
thing their data-quality teams build, which is what gets us **hired onto** those teams.
Secondary real audiences: an OSS contribution (FiftyOne/CVAT), or smaller robotics/ADAS/
vendor shops that lack in-house tooling.

Build it to a product-grade bar (a perception engineer nods, doesn't laugh) — that quality
is what converts, whichever door it opens.

---

## 2. What we learned (the de-risk journey — this is the evidence base)

Every design choice below is a *consequence* of a real experiment, not a guess.

1. **2D-detector disagreement does NOT find label errors on real nuScenes.** Ran YOLOv8n +
   YOLO11x vs projected-3D GT; hand-verified 6 rendered overlays → every "finding" was a
   projection artifact, class ambiguity, or a detector miss. **Zero real errors.**
2. **nuScenes is structurally hostile to several signals.** Its data model assigns category
   and size *per instance*, so class-flicker and size-jump are **impossible by construction**
   (measured: 0 and 0). Position teleports: 0. → temporal signals can't be found *naturally*
   here; they can only be *benchmarked* via injection, or found on per-frame-labeled data (KITTI).
3. **Cross-modal "0 LiDAR points = ghost" is confound-heavy.** 23% of nuScenes boxes have 0
   points (lit: 15.6%), mostly legitimate occlusion/range. Rendered the nearest isolated
   candidates → all were **real objects** in the LiDAR near-field blind spot behind ego.
4. **Clean data can't demonstrate "finds real errors."** Professional datasets have almost
   none (lit: ~43 real errors in the *entire* 1000-scene nuScenes). So credibility must come
   from an **injection benchmark** (measured recall on planted errors), not wild discoveries.
5. **Legitimate within-class diversity is not an error.** A statistical size-outlier rule
   raised 232 false alarms; switching to **data-calibrated bounds** (flag > 1.5× class p99)
   dropped geometric false alarms to **0** with no loss of recall.

---

## 3. Core thesis

**The product's moat is evidence, not intelligence.** Every flag rests on something a
perception engineer cannot argue with — *"this box contains 0 of your own LiDAR points across
3 frames, with no occluder in range."* The detectors are therefore **deterministic** (no ML in
the trust path), targeting error types the recent literature validates.

---

## 4. Architecture decisions (and the honest "no"s)

| Question | Decision | Why |
|---|---|---|
| Agentic (LLM) core? | **No.** Deterministic detectors. | Determinism *is* the value; LLMs add nondeterminism + reduce trust. LLM allowed only as an optional plain-English *explanation* veneer over the evidence. Detectors may be *presented* as "agents" in the UI. |
| ML needed? | **Minimal.** | Core signals are physics/logic (zero training). ML appears only in (a) the optional camera cross-check / model-disagreement (off-the-shelf pretrained), and (b) the optional active-learning study (the one place real training happens). |
| Azure Event Hubs / streaming? | **No, for v1.** | This is batch dataset-QA; there is no stream. Adding it is resume-driven architecture. Honest fit only as an optional Phase-6 "QA-in-the-labeling-loop" productionization. |
| Live upload ("try it yourself")? | **Yes, scoped.** | nuScenes-format, a scene / few frames, size-capped. Separate backend from the precomputed demo. |

**Stack:** Python + numpy + nuscenes-devkit + FiftyOne (reuse) + pytest for the engine;
Next.js + shadcn/ui (static) on Vercel + three.js for the frontend; **no Kafka/Event Hubs, no
DB** for the demo (static JSON). Optional FastAPI backend for live upload.

---

## 5. The signals (detectors)

Intrinsic to the customer's own data → survives a real upload (unlike the 2D-detector approach).

- **`cross_modal` → ghost_box** — 0 LiDAR+radar points, in a range where returns are expected,
  empty across the whole instance track. *Confound fix (Phase 1.5): camera cross-check* — only
  a ghost if a 2D model also sees nothing there (kills the blind-spot false alarms).
- **`temporal` → class_flicker / teleport / size_jump** — per-instance inconsistency across
  frames. (Natural on per-frame-labeled data; benchmarked via injection on nuScenes.)
- **`geometric` → size_implausible** — box size beyond data-calibrated per-class bounds
  (> 1.5× class p99), i.e., outside the class's *own* observed distribution.

Future signals kept in back pocket: point-shell density (occlusion vs open space), motion-model
plausibility (Miro WACV26), ground-plane consistency.

---

## 6. What a run produces (the results)

The atomic unit is a **Finding**: `{type, signal, severity, evidence, location (scene/frame/
annotation/3D box + 2D projection), suggested_action}`. A run returns:

1. **Triage queue** — findings ranked by severity ("fix these, in this order").
2. **Per-finding visual evidence** — camera overlay + interactive 3D point-cloud view.
3. **Dataset scorecard** — counts by type/class/severity, flagged rate, health score.
4. **Exports** — `findings.json`, a Label Studio/CVAT re-annotation manifest, CSV.
5. **Benchmark context** — the measured recall/false-alarm rate, so users calibrate trust.

v1 = the "which labels are wrong" queue. The active-learning "label-next" and coverage
"what's missing" queues are Phase 5 expansion.

---

## 7. Frontend & demo

**The frontend never runs the engine live — it reads precomputed results** (JSON findings +
rendered camera overlays + downsampled point clouds for flagged frames), so it loads instantly
and orbits at 60fps. Screens: landing + "Run on sample" → triage queue → **split inspector**
(camera 2D overlay | interactive 3D point cloud with the box wireframe | evidence panel) →
frame **scrubber** for temporal findings → export → benchmark page.

Two entry points: **"Demo"** (precomputed, zero-setup, world-class) and **"Try it yourself"**
(upload → backend runs the engine → results). Honest demo behavior: on clean data the queue is
short (correct); the **benchmark number** carries the "it works" claim; a curated set of the
few genuine findings + injected-benchmark cases populate the inspector. Real found errors and
measured-on-planted-errors are always labelled distinctly.

---

## 8. Data substrate

- **nuScenes-mini** (have) — de-risk + injection benchmark + demo. Sufficient for all signals
  via injection.
- **KITTI** (add later) — per-frame labels → *natural* temporal findings + more real-error yield.
- Not "any proprietary schema" — one format done well (nuScenes), KITTI second.

---

## 9. Phased plan

| Phase | What | Status |
|---|---|---|
| **0. De-risk core** | Prove/measure the signals on real data | ✅ done — verdict recorded in §2 |
| **1. Core engine** (`labelops/`) | Schema + nuScenes adapter + 3 detectors | ✅ built |
| **1.5. Camera cross-check** | Kill the cross-modal blind-spot confound | ⏭ **next** |
| **1.6. Unit tests** | Lock detector behavior (mocked fixtures) | ⏭ |
| **2. Benchmark** | Inject known errors → recall/precision (Schubert method) | ✅ v1 (recall 1.00, 2.9 FP/1k, prec 0.67) |
| **3. Precompute layer** | Engine → JSON findings + camera/BEV renders + point clouds | ⏭ |
| **4. Frontend command center** | Next.js static: queue/inspector/scrubber/export/benchmark → Vercel | ⏭ |
| **4.5. Live upload** | FastAPI backend for "try it yourself" | ⏭ optional |
| **5. Active-learning study** (deep feature #2) | "Label-next" queue + mAP-lift vs baselines (NVIDIA-style) | ⏭ optional |
| **6. Productionization** | QA-in-the-loop streaming (Event Hubs) — only if a target role wants it | ⏭ optional |

**Order:** backend-first. Phases 0–2 are the substance (working engine + real number);
1.5/1.6 harden it; 3–4 make it clickable.

---

## 10. Success metrics

- **Engine:** recall by error type + false-alarm rate on clean data (current: 1.00 / 2.9 per 1k).
  Target: cross-modal precision up materially after the camera cross-check.
- **Artifact:** a skeptical engineer can drill into any finding and the evidence holds; the
  benchmark is reproducible from the repo; the demo loads with zero setup.
- **Real goal:** at least one AV-data/ML hiring person looks at it and wants to interview.

---

## 11. Literature basis (verified)

- **Schubert et al., WACV 2024** (arXiv:2303.06999) — inject-4-errors benchmark = our method.
- **Penquitt et al., 2026** (arXiv:2508.06556) — SOTA misses up to 66% of label errors (honest bar).
- **Northcutt et al., Confident Learning, JAIR 2021** (arXiv:1911.00068) — label-error scoring principle.
- **Haussmann et al., Scalable Active Learning for OD, IV 2020** (arXiv:2004.04699) — AL study north star.
- **Miro et al., WACV 2026** — motion-model 3D box QA (closest prior art to temporal/geometric).
- **nuScenes** (Caesar et al., CVPR 2020) — dataset + `num_lidar_pts` provenance.

---

## 12. Honest limitations & risks

- **Clean-data yield is low by nature** — the tool's value shows on *messy* data we don't have;
  the benchmark, not wild discoveries, is the credibility. Stated plainly in the demo.
- **Cross-modal has an irreducible-without-cameras confound** (blind-spot objects) — addressed
  by the camera cross-check, not perfectly eliminable.
- **Temporal signals need per-frame-labeled data** to be shown naturally (KITTI), else injection-only.
- **Not a business** — it's a hiring artifact / possible OSS contribution, not a sale to AV majors.

---

## 13. Not in scope

Multi-format proprietary ingestion; cloud/K8s infra; auth/multi-tenant; a novel research method
(we productize established methods); a synthetic-data *demo* passed off as real findings.
