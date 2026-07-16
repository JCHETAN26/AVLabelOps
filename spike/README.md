# AVLabelOps — Week-1 Real-Data Spike

Answers the design doc's **Open Question #1**: does running an off-the-shelf 2D
detector + FiftyOne's eval/Brain primitives on a real AV dataset surface *genuine*
label errors, or just detector noise? This is a throwaway spike to make the go/no-go
call on the wedge before building the real harness.

Architecture (locked in /plan-eng-review): reuse FiftyOne
(`evaluate_detections` + Brain `compute_mistakenness`) for the primitives; the
pipeline ranks samples by mistake signals and exports candidates for human
verification. It emits **no precision/recall** — real data has no answer key.

## Status

- [x] Pipeline mechanics **proven** on FiftyOne `quickstart` (real GT + preds).
      → `run_quickstart.py`, output in `out/quickstart/candidates.csv` (25 candidates).
- [x] 3D→2D projection (the confound-prone step) **unit-tested**, 7/7 passing, no download.
      → `nuscenes_projection.py`, `test_projection.py`.
- [x] nuScenes runner written + import/error-path checked.
      → `run_nuscenes.py` (needs data + ultralytics, see below).
- [ ] **YOUR STEP:** download nuScenes-mini, run it, hand-verify the findings.

## Files

| File | Role |
|------|------|
| `label_qa_spike.py` | Dataset-agnostic RealDiscovery pipeline (eval → mistakenness → rank → export) |
| `nuscenes_projection.py` | 3D→2D box projection + class mapping (pure, tested) |
| `test_projection.py` | Projection geometry tests (CI-friendly, no download) |
| `run_quickstart.py` | Mechanics validation on `quickstart` zoo dataset |
| `run_nuscenes.py` | The real run on nuScenes-mini |

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-core.txt
```

## Run the proven parts (no download)

```bash
.venv/bin/python test_projection.py     # 7/7 projection tests
.venv/bin/python run_quickstart.py      # full pipeline on quickstart
```

## Run the real spike (your step)

1. Download **nuScenes-mini** from https://www.nuscenes.org/nuscenes (free account +
   accept terms). Extract so `--dataroot` contains `v1.0-mini/` and `samples/`.
   Heads up: needs ~4GB free — check `df -h ~` first (was tight on this machine).
2. Install the detector:
   ```bash
   uv pip install --python .venv/bin/python ultralytics
   ```
3. Run + inspect:
   ```bash
   .venv/bin/python run_nuscenes.py --dataroot /path/to/nuscenes --version v1.0-mini --app
   ```
   `--app` opens the FiftyOne App on just the flagged samples.

## The judgment (this is the whole point)

For each flagged sample, decide: **real label error, detector noise, or projection
artifact?** Screenshot the genuine ones.

- Find several genuine label errors → **wedge holds.** Industrialize the synthetic
  harness + selector study. The screenshots become your README centerpiece.
- Find nothing but noise/artifacts → **wedge fails.** Stop and pivot (Approach C:
  contribute label-QA to FiftyOne directly) before sinking weeks in.

Note: `run_nuscenes.py` filters predictions to conf ≥ 0.3 and to a shared class set
{car, truck, bus, person, bicycle, motorcycle} so FP counts mean something (quickstart
showed why: unfiltered preds produce 60–80 junk FPs per image).
