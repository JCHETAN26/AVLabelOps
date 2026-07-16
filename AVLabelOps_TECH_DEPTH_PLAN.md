# AVLabelOps — Technical MVP Plan

**Project name:** AVLabelOps  
**Full title:** AVLabelOps — Reproducible Active Learning + Label QA for Autonomous Vehicle Perception Datasets  
**Primary goal:** Build a benchmark-first AV data-quality workbench that detects suspicious annotations, mines long-tail driving scenes, compares model prediction versions, ranks scenes under an annotation budget, and exports/imports Label Studio tasks.

---

## 0. Product thesis

AVLabelOps should not feel like a recruiter-bait dashboard. It should feel like a real AV data-quality system.

The core value is:

> Given autonomous-driving scenes, labels, and model predictions, AVLabelOps finds bad annotations, surfaces rare safety-relevant scenes, and produces a prioritized labeling/QA queue with measurable improvement over random selection.

The project should prove value through reproducible benchmarks, not vague AI explanations.

The final demo should answer five questions clearly:

1. Which labels are suspicious?
2. Which rare AV scenes are underrepresented?
3. Which scenes should be labeled or reviewed first under a fixed budget?
4. Did the selected scenes outperform random selection?
5. Can the result be exported to a real annotation workflow and imported back after correction?

---

## 1. What this MVP is

AVLabelOps is a local-first platform with four serious technical layers:

1. **AV data ingestion and normalization**
   - deterministic fixture dataset for CI and correctness
   - optional `nuScenes-mini` adapter for real AV-style data
   - internal schema for scenes, frames, objects, labels, predictions, QA findings, tasks, and benchmark runs

2. **Label QA and model disagreement engine**
   - IoU-based matching between labels and predictions
   - missing-label detection
   - wrong-class detection
   - duplicate-label detection
   - shifted-box detection
   - temporal inconsistency detection
   - prediction-version comparison

3. **Active learning and cost-aware task selection**
   - random baseline
   - uncertainty-only baseline
   - rarity-only baseline
   - disagreement-only baseline
   - combined AVLabelOps selector
   - annotation cost model for full relabel vs QA review vs single-box fix

4. **Workbench and export workflow**
   - scenario queue
   - clip/frame inspector
   - label vs prediction overlays
   - benchmark report
   - Label Studio export
   - Label Studio import round-trip
   - evidence-grounded review notes

---

## 2. What this MVP is not

Do not build these in the MVP:

- A self-driving model.
- A generic AI dashboard.
- A chatbot that explains AV data vaguely.
- A full 3D lidar annotation tool.
- A full production annotation platform.
- A cloud-heavy architecture added only to look impressive.
- Kafka/Kubernetes/Databricks unless a later phase truly needs them.
- An LLM-first system where the model makes core QA decisions.

The MVP should be credible because the benchmark, data model, evaluation metrics, and annotation workflow are real.

---

## 3. Technical principles

### 3.1 Benchmark-first

Every major feature must be evaluated against a deterministic benchmark.

If the system flags a suspicious annotation, there must be a measurable reason:

- IoU below threshold
- missing prediction/label pair
- class mismatch
- temporal disappearance
- rare class/scenario score
- high model disagreement
- label corruption ground-truth match

### 3.2 Core decisions must be deterministic

LLMs or agents may summarize evidence, but they must not invent evidence or make core label-QA decisions.

Correct:

> The QA engine flags a missing cyclist label because model prediction confidence is 0.87, no matching ground-truth label exists above IoU 0.3, and adjacent frames show a consistent cyclist track.

Incorrect:

> An LLM looks at a scene and says the label seems wrong.

### 3.3 Real AV data support early

Use deterministic fixtures for CI and reproducible tests. Add `nuScenes-mini` support early for credibility and realism.

Fixtures prove correctness.  
nuScenes proves the architecture can handle real AV-style metadata.

### 3.4 Reproducible runs

Every benchmark or QA run must record:

- dataset id
- dataset version
- prediction version
- QA config hash
- ranking config hash
- random seed
- timestamp
- output manifest hash
- metrics

### 3.5 Every phase must teach the builder

After each phase, Claude Code must produce a phase-completion report explaining:

1. What was built.
2. Why it was built.
3. How it works internally.
4. What tests were added.
5. What commands were run.
6. What passed and what failed.
7. What files changed.
8. Whether it is safe to proceed.

---

## 4. Planned tech stack

### Core language

- Python 3.11+
- TypeScript for frontend

### Backend and data

- FastAPI
- Pydantic v2
- SQLAlchemy or SQLModel
- PostgreSQL for app state
- DuckDB for local analytical queries
- Parquet via PyArrow for dataset artifacts
- MinIO or local filesystem for image/artifact storage
- Redis + RQ or Celery for async jobs later

### AV/data processing

- nuScenes devkit, optional local adapter
- OpenCV for image loading/annotation overlays
- NumPy
- pandas or Polars
- scikit-learn for ranking/evaluation baselines
- Shapely optional for geometry utilities

### ML/evaluation

- scikit-learn
- LightGBM or XGBoost later if useful
- pytest benchmark tests
- deterministic synthetic corruption generator
- optional W&B later, only after core benchmark exists

### Frontend

- Next.js
- TypeScript
- Tailwind
- shadcn/ui
- React Query
- Canvas/SVG overlays for bounding boxes
- Recharts only for benchmark summaries, not as the main product

### DevOps

- Docker Compose
- Makefile
- Ruff
- Mypy or Pyright
- Pytest
- GitHub Actions
- pre-commit

---

## 5. Repository structure

Use a monorepo structure.

```text
avlabelops/
  README.md
  PLAN.md
  Makefile
  docker-compose.yml
  pyproject.toml
  .github/workflows/ci.yml

  apps/
    api/
      src/avlabelops_api/
      tests/
    web/
      app/
      components/
      lib/
      tests/

  packages/
    core/
      src/avlabelops_core/
        schemas/
        datasets/
        predictions/
        corruption/
        qa/
        ranking/
        benchmark/
        export/
        evidence/
      tests/

  data/
    fixtures/
      tiny_av_dataset/
      predictions/
      corrupted/
    sample_outputs/

  configs/
    qa/default.yaml
    ranking/default.yaml
    costs/default.yaml

  scripts/
    import_fixture.py
    import_nuscenes.py
    run_qa.py
    run_benchmark.py
    export_label_studio.py

  docs/
    architecture.md
    data_model.md
    benchmark_methodology.md
    demo_script.md
    resume_notes.md
```

---

## 6. Global Claude Code system prompt

Use this prompt at the start of every Claude Code session.

```text
You are building AVLabelOps, a benchmark-first active learning and label-QA platform for autonomous vehicle perception datasets.

Your job is to implement the current phase only. Do not jump ahead. Do not add large unrequested features. Do not add cloud, Kubernetes, LLM agents, or dashboard polish unless the current phase explicitly asks for it.

The project must be technically credible. Core decisions must be deterministic and benchmarked. LLMs may only summarize evidence after deterministic evidence exists.

For every phase:
1. Read PLAN.md and identify the current phase.
2. Create or update only the files needed for that phase.
3. Add tests before or alongside implementation.
4. Run the mandatory commands listed in the phase gate.
5. Fix failures before continuing.
6. Produce a phase-completion report explaining what was built, how it works, tests added, commands run, and whether it is safe to proceed.

Never claim a phase is complete unless all mandatory tests pass.
Never move to the next phase without explicit user approval.
```

---

# Phase 0 — Repo foundation, quality gates, and development contracts

## Goal

Create a clean foundation so every later phase is testable and reproducible.

This phase does not build AV features. It builds the discipline around the project.

## Build

Create:

- monorepo folders
- Python package for core logic
- FastAPI placeholder app
- Next.js placeholder app if desired, but frontend can be minimal
- Makefile commands
- CI workflow
- lint/type/test setup
- pre-commit config
- project README skeleton

## Required Makefile commands

```bash
make install
make lint
make typecheck
make test
make ci
```

`make ci` should run all local CI checks.

## Mandatory tests

- A smoke test for the core Python package.
- A smoke test for the API health endpoint.
- CI must run tests on GitHub Actions.

## Completion gate

Do not proceed until:

- `make lint` passes
- `make typecheck` passes, or typecheck is intentionally scoped with documented exclusions
- `make test` passes
- GitHub Actions passes on the repo
- README includes the project thesis and non-goals

## Phase completion report prompt

```text
Phase 0 is complete only if all foundation checks pass.
Explain:
- What repo structure was created
- What quality gates exist
- How to run the project locally
- What tests exist
- What commands passed
- Any known limitations
Do not proceed to Phase 1 until I approve.
```

---

# Phase 1 — Internal AV schema, deterministic fixture dataset, and run lineage

## Goal

Define the internal data contracts that every later system uses.

This is one of the most important phases. A credible data/ML platform starts with clean schemas.

## Build

Create Pydantic models for:

- `DatasetVersion`
- `Scene`
- `Frame`
- `CameraFrame`
- `ObjectAnnotation`
- `ObjectPrediction`
- `ObjectTrack`
- `ScenarioTag`
- `QAFinding`
- `RankingFeature`
- `AnnotationTask`
- `BenchmarkRun`
- `RunManifest`

Create a tiny deterministic AV fixture dataset:

```text
data/fixtures/tiny_av_dataset/
  dataset.json
  scenes.json
  frames.json
  annotations.json
  images/
```

The tiny fixture should contain:

- 3 scenes
- 5 frames per scene
- at least 4 object classes: car, pedestrian, cyclist, truck
- stable object ids across frames
- simple image placeholders or small generated images
- scenario tags such as intersection, night, occlusion, vru

Create deterministic hashing utilities:

- dataset hash
- config hash
- output manifest hash

## How to build it

1. Define schemas in `packages/core/src/avlabelops_core/schemas/`.
2. Add validators for bounding boxes, timestamps, object ids, and class names.
3. Create fixture loader in `datasets/fixture_loader.py`.
4. Create run manifest utilities in `benchmark/run_manifest.py`.
5. Add docs in `docs/data_model.md`.

## Mandatory tests

### Schema tests

- Invalid bounding box is rejected.
- Invalid object class is rejected.
- Missing required scene id is rejected.
- Frame timestamps must be monotonic inside a scene.

### Fixture tests

- Fixture loads successfully.
- Fixture has exactly expected scene/frame/object counts.
- Fixture dataset hash is deterministic.
- Loading the fixture twice produces identical objects.

### Run manifest tests

- Same config produces same config hash.
- Different config produces different config hash.
- Run manifest includes dataset id, version, seed, config hash, and timestamp.

## Completion gate

Do not proceed until:

```bash
make test
make lint
```

both pass.

Also confirm:

- `docs/data_model.md` explains the schema in plain English.
- The fixture dataset is small enough for CI.
- The loader has no dependency on nuScenes.

## Phase completion report prompt

```text
Phase 1 is complete only if the internal AV schema and deterministic fixture dataset are implemented and tested.
Explain:
- What each core schema represents
- Why deterministic fixtures are needed
- How dataset/run hashing works
- What validation rules protect data quality
- What tests were added
- Commands run and results
Do not proceed to Phase 2 until I approve.
```

---

# Phase 2 — nuScenes-mini adapter and real-data normalization

## Goal

Add credibility by supporting real AV-style data through a `nuScenes-mini` adapter.

This phase should be optional in CI because the dataset may not be present locally or in GitHub Actions.

## Build

Create a dataset adapter that maps nuScenes concepts into the internal schema.

Support at minimum:

- scene id/name
- sample/frame timestamps
- front camera image path
- ego pose metadata if easily available
- object annotations
- category mapping to internal classes
- visibility/attribute metadata if available
- scene description tags

You do not need full 3D lidar support in the MVP.

Start with front-camera frames and projected or simplified boxes if available. If full 2D projection is too much for this phase, store 3D annotation metadata and create a placeholder conversion interface with tests on fixtures.

## How to build it

1. Create `datasets/nuscenes_adapter.py`.
2. Add a CLI command:

```bash
python scripts/import_nuscenes.py --dataroot /path/to/nuscenes --version v1.0-mini --out data/processed/nuscenes_mini
```

3. Add category mapping:

```text
vehicle.car -> car
vehicle.truck -> truck
human.pedestrian.* -> pedestrian
vehicle.bicycle / cycle.with_rider -> cyclist
```

4. Add docs explaining limitations.

## Mandatory tests

### Adapter unit tests using mocks

- Category mapping works.
- Missing dataset path raises a clear error.
- Unsupported classes are mapped to `other` or rejected according to config.
- Adapter output conforms to internal schema.

### Optional integration test

If `NUSCENES_MINI_ROOT` is set:

- Import a small number of scenes.
- Validate frame/object counts are non-zero.
- Validate generated dataset hash is stable for the same input.

## Completion gate

Do not proceed until:

- mock-based adapter tests pass in CI
- optional local import command is documented
- docs clearly say nuScenes is optional and not required for CI

Run:

```bash
make test
python scripts/import_nuscenes.py --help
```

## Phase completion report prompt

```text
Phase 2 is complete only if AVLabelOps can normalize nuScenes-mini-style data into the internal schema, with optional integration support and documented limitations.
Explain:
- What nuScenes fields are imported
- How categories are mapped
- What is intentionally not supported yet
- How to run the importer locally
- What tests were added
- Commands run and results
Do not proceed to Phase 3 until I approve.
```

---

# Phase 3 — Prediction ingestion, model versions, and validation

## Goal

Support model prediction files so AVLabelOps can compare labels against model outputs and compare model versions against each other.

This phase makes the project feel like a real AV ML evaluation tool.

## Build

Create prediction ingestion for JSON and CSV.

Prediction schema should include:

- prediction id
- model version
- scene id
- frame id
- class
- bounding box
- confidence
- optional track id
- optional embedding or uncertainty score

Create sample prediction files:

```text
data/fixtures/predictions/
  baseline_model_predictions.json
  candidate_model_predictions.json
```

Add validation:

- every prediction references known scene/frame ids
- boxes are valid
- confidence is between 0 and 1
- model version is present
- duplicate prediction ids are rejected

## How to build it

1. Add `predictions/loader.py`.
2. Add `predictions/validators.py`.
3. Add CLI:

```bash
python scripts/validate_predictions.py --dataset data/fixtures/tiny_av_dataset --predictions data/fixtures/predictions/baseline_model_predictions.json
```

4. Add prediction version metadata to run manifest.

## Mandatory tests

- Valid prediction file loads.
- Unknown frame id fails validation.
- Invalid confidence fails validation.
- Invalid bounding box fails validation.
- Missing model version fails validation.
- Two model versions can be loaded and distinguished.
- Prediction ingestion is deterministic.

## Completion gate

Do not proceed until:

```bash
make test
python scripts/validate_predictions.py --dataset data/fixtures/tiny_av_dataset --predictions data/fixtures/predictions/baseline_model_predictions.json
```

passes.

## Phase completion report prompt

```text
Phase 3 is complete only if model prediction files can be loaded, validated, versioned, and attached to benchmark runs.
Explain:
- Prediction file format
- Why model versioning matters
- What validation prevents
- How predictions connect to labels
- What tests were added
- Commands run and results
Do not proceed to Phase 4 until I approve.
```

---

# Phase 4 — Synthetic label/prediction corruption simulator with ground truth

## Goal

Create controlled defects so the system can be evaluated honestly.

This is the foundation of proof. Without ground truth, the project becomes subjective.

## Build

Create a corruption simulator that injects known errors into labels and/or predictions.

Supported corruptions:

1. Missing label
2. Wrong class label
3. Shifted bounding box
4. Duplicate label
5. False positive label
6. One-frame object disappearance
7. Low-confidence prediction drop
8. Candidate model regression on rare class

Each injected corruption must produce an answer key:

```json
{
  "corruption_id": "corr_001",
  "scene_id": "scene_001",
  "frame_id": "frame_003",
  "object_id": "obj_cyclist_1",
  "corruption_type": "missing_label",
  "expected_finding_type": "missing_label",
  "severity": "high"
}
```

## How to build it

1. Add `corruption/simulator.py`.
2. Add deterministic seeding.
3. Add corruption config:

```yaml
seed: 42
missing_label_rate: 0.10
wrong_class_rate: 0.05
shifted_box_rate: 0.08
duplicate_rate: 0.03
```

4. Add CLI:

```bash
python scripts/generate_corrupted_dataset.py --dataset data/fixtures/tiny_av_dataset --config configs/corruption/default.yaml --out data/fixtures/corrupted
```

## Mandatory tests

- Same seed produces same corruptions.
- Different seed changes corruptions.
- Every corruption appears in answer key.
- Corrupted labels still conform to schema unless intentionally testing invalid input.
- Missing-label corruption actually removes a label.
- Wrong-class corruption changes class but preserves object identity.
- Shifted-box corruption changes IoU measurably.
- Duplicate-label corruption creates detectable duplicates.

## Completion gate

Do not proceed until:

```bash
make test
python scripts/generate_corrupted_dataset.py --dataset data/fixtures/tiny_av_dataset --config configs/corruption/default.yaml --out data/fixtures/corrupted
```

passes and generates:

```text
data/fixtures/corrupted/
  labels.json
  predictions.json
  answer_key.json
  corruption_manifest.json
```

## Phase completion report prompt

```text
Phase 4 is complete only if corruptions are deterministic, answer-keyed, and testable.
Explain:
- What corruption types exist
- How ground truth is generated
- Why deterministic seeds matter
- How this will be used to evaluate QA
- What tests were added
- Commands run and results
Do not proceed to Phase 5 until I approve.
```

---

# Phase 5 — Label QA engine: matching, defect detection, and severity scoring

## Goal

Build the deterministic engine that detects suspicious annotations.

This is the technical heart of the project.

## Build

Implement label/prediction matching and defect detectors.

### Matching engine

Use IoU-based matching per frame and class.

Support:

- label-to-prediction matching
- unmatched labels
- unmatched predictions
- class mismatch candidates
- confidence thresholding

### Defect detectors

Implement:

1. **Missing label detector**
   - high-confidence prediction has no matching label

2. **Wrong class detector**
   - prediction overlaps label but class differs

3. **Shifted box detector**
   - same object/class but IoU below configured threshold

4. **Duplicate label detector**
   - two labels overlap heavily with same class

5. **Temporal inconsistency detector**
   - object appears in adjacent frames but disappears for one frame

6. **Rare VRU priority flag**
   - pedestrian/cyclist cases get elevated severity when near ego path or tagged as occluded/intersection

Each finding should contain:

- finding id
- type
- scene id
- frame id
- object/prediction ids
- severity
- evidence metrics
- recommended action

Example finding:

```json
{
  "finding_type": "missing_label",
  "severity": "high",
  "evidence": {
    "prediction_confidence": 0.87,
    "best_iou": 0.12,
    "class": "cyclist",
    "scenario_tags": ["intersection", "occlusion", "vru"]
  },
  "recommended_action": "send_to_qa"
}
```

## How to build it

1. Add `qa/iou.py`.
2. Add `qa/matcher.py`.
3. Add `qa/detectors/` modules.
4. Add `qa/engine.py` to orchestrate detectors.
5. Add config file `configs/qa/default.yaml`.
6. Add CLI:

```bash
python scripts/run_qa.py --dataset data/fixtures/corrupted --predictions data/fixtures/corrupted/predictions.json --config configs/qa/default.yaml --out data/sample_outputs/qa_run
```

## Mandatory tests

### IoU tests

- identical boxes produce IoU 1.0
- non-overlapping boxes produce IoU 0.0
- partial overlap produces expected IoU
- invalid boxes are rejected

### Matching tests

- one label matches one prediction
- high-confidence unmatched prediction is returned
- class mismatch is preserved for wrong-class detector
- confidence threshold works

### Detector tests

- missing-label detector catches injected missing labels
- wrong-class detector catches injected class flips
- shifted-box detector catches injected box shifts
- duplicate detector catches injected duplicates
- temporal detector catches one-frame disappearances
- rare VRU severity promotion works

## Completion gate

Do not proceed until:

```bash
make test
python scripts/run_qa.py --dataset data/fixtures/corrupted --predictions data/fixtures/corrupted/predictions.json --config configs/qa/default.yaml --out data/sample_outputs/qa_run
```

passes and produces:

```text
data/sample_outputs/qa_run/
  findings.json
  run_manifest.json
  summary.json
```

## Phase completion report prompt

```text
Phase 5 is complete only if the deterministic Label QA engine detects injected label defects with structured evidence.
Explain:
- How IoU matching works
- What each detector catches
- How severity is assigned
- What evidence each finding includes
- What tests were added
- Commands run and results
Do not proceed to Phase 6 until I approve.
```

---

# Phase 6 — Benchmark suite: precision, recall, top-K, class breakdowns, and CI gates

## Goal

Turn the QA engine into a measurable benchmark.

This phase creates the proof that AVLabelOps works.

## Build

Create benchmark evaluation that compares QA findings against the corruption answer key.

Metrics:

- precision
- recall
- F1
- top-K precision
- critical defect recall
- metrics by defect type
- metrics by class
- metrics by scenario tag
- false positives
- false negatives

Create benchmark report output:

```text
benchmark_runs/run_001/
  metrics.json
  confusion_by_type.json
  false_positives.json
  false_negatives.json
  report.md
  run_manifest.json
```

## How to build it

1. Add `benchmark/evaluator.py`.
2. Add `benchmark/report.py`.
3. Add CLI:

```bash
python scripts/run_benchmark.py --qa data/sample_outputs/qa_run/findings.json --answer-key data/fixtures/corrupted/answer_key.json --out benchmark_runs/local
```

4. Add `make benchmark`.

## Mandatory tests

- Perfect predictions produce precision/recall 1.0.
- Empty findings produce recall 0.0 when answer key has defects.
- Extra false findings reduce precision.
- Metrics by defect type are computed correctly.
- Critical defect recall is computed separately.
- Report contains false positives and false negatives.
- Benchmark is deterministic for the same inputs.

## Minimum local benchmark target

Do not fake numbers. But the fixture benchmark should have a minimum target after tuning:

- Missing label recall >= 0.80
- Wrong class recall >= 0.80
- Duplicate detection recall >= 0.80
- Overall precision >= 0.70

These targets are for the deterministic fixture benchmark only, not claims about real AV datasets.

## Completion gate

Do not proceed until:

```bash
make test
make benchmark
```

passes.

Also ensure `docs/benchmark_methodology.md` explains:

- what is synthetic
- what is real
- what metrics mean
- limitations

## Phase completion report prompt

```text
Phase 6 is complete only if AVLabelOps has a reproducible benchmark that measures label-QA performance against an answer key.
Explain:
- How findings are matched to ground truth
- What metrics are computed
- Current benchmark numbers
- What false positives/negatives remain
- Why the benchmark is honest and limited
- Commands run and results
Do not proceed to Phase 7 until I approve.
```

---

# Phase 7 — Active learning selectors and baseline comparison

## Goal

Build the system that decides which scenes should be labeled or reviewed first under a fixed budget.

This must be an experiment with baselines, not just a pretty ranking score.

## Build

Implement selectors:

1. **Random selector**
2. **Uncertainty selector**
   - high average prediction entropy or low confidence
3. **Disagreement selector**
   - high label/model mismatch count
4. **Rarity selector**
   - rare classes and rare scenario tags
5. **Diversity selector**
   - reduce near-duplicate scenes using simple feature vectors
6. **AVLabelOps combined selector**
   - weighted combination of rarity, disagreement, uncertainty, severity, and diversity

Ranking features per scene:

- rare class count
- VRU count
- occlusion tag
- intersection tag
- night/rain tag
- prediction-label disagreement count
- high-severity QA findings
- model confidence statistics
- duplicate similarity penalty

Budgets:

- by number of scenes
- by annotation cost later

## How to build it

1. Add `ranking/features.py`.
2. Add `ranking/selectors.py`.
3. Add `ranking/evaluate_selection.py`.
4. Add config:

```yaml
budget_fraction: 0.10
weights:
  rarity: 0.30
  disagreement: 0.30
  uncertainty: 0.20
  severity: 0.15
  diversity: 0.05
```

5. Add CLI:

```bash
python scripts/run_selection.py --dataset data/fixtures/corrupted --findings data/sample_outputs/qa_run/findings.json --config configs/ranking/default.yaml --out data/sample_outputs/selection_run
```

## Mandatory tests

- Random selector is deterministic with seed.
- Budget fraction is respected.
- Rarity selector ranks rare VRU scenes above common car-only scenes.
- Disagreement selector ranks scenes with more QA findings higher.
- Combined selector returns no duplicate scene ids.
- Diversity penalty reduces duplicate-like scene selection.
- Baseline comparison computes captured defects and rare-scene coverage.

## Metrics

Compare selectors by:

- rare VRU scene capture
- high-severity finding capture
- injected defect capture
- duplicate reduction
- coverage by class
- coverage by scenario tag

## Completion gate

Do not proceed until:

```bash
make test
python scripts/run_selection.py --dataset data/fixtures/corrupted --findings data/sample_outputs/qa_run/findings.json --config configs/ranking/default.yaml --out data/sample_outputs/selection_run
```

passes and produces:

```text
data/sample_outputs/selection_run/
  selected_scenes.json
  baseline_comparison.json
  ranking_features.parquet
  report.md
```

## Phase completion report prompt

```text
Phase 7 is complete only if AVLabelOps compares active-learning selectors against baselines under a fixed annotation budget.
Explain:
- What ranking features are used
- How each selector works
- How AVLabelOps combined selector differs from baselines
- Current baseline comparison results
- What tests were added
- Commands run and results
Do not proceed to Phase 8 until I approve.
```

---

# Phase 8 — Annotation cost model and task recommendation engine

## Goal

Make business value visible by modeling annotation spend and recommending the cheapest useful action.

The system should not always recommend full relabeling. It should distinguish between:

- full scene labeling
- QA review
- single-box fix
- add to rare-scenario training set
- no action

## Build

Create configurable cost model:

```yaml
full_scene_label_cost: 8.00
qa_review_cost: 1.50
single_box_fix_cost: 0.25
rare_scene_review_cost: 2.00
max_budget: 250.00
```

Create task recommendation rules:

- Missing label with high confidence -> single-box fix or QA review
- Multiple suspicious objects -> QA review
- Rare critical scenario -> add to rare-scenario set + QA review
- Low-confidence disagreement -> defer or sample if budget allows
- Duplicate label -> single-box fix

Output annotation tasks:

```json
{
  "task_id": "task_001",
  "scene_id": "scene_001",
  "frame_ids": ["frame_003"],
  "recommended_action": "qa_review",
  "estimated_cost": 1.50,
  "expected_value_score": 0.87,
  "evidence_finding_ids": ["finding_123"]
}
```

## Mandatory tests

- Cost config loads and validates.
- Task costs are computed correctly.
- Budget is not exceeded.
- Higher severity tasks are selected before lower severity tasks when cost is equal.
- Single-box fix is recommended for isolated missing labels.
- Full-scene review is recommended when many findings occur in the same scene.
- Report includes estimated spend and captured high-value findings.

## Completion gate

Run:

```bash
make test
python scripts/generate_annotation_tasks.py --selection data/sample_outputs/selection_run/selected_scenes.json --findings data/sample_outputs/qa_run/findings.json --cost-config configs/costs/default.yaml --out data/sample_outputs/tasks
```

Must produce:

```text
data/sample_outputs/tasks/
  annotation_tasks.json
  cost_summary.json
  task_report.md
```

## Phase completion report prompt

```text
Phase 8 is complete only if AVLabelOps can convert QA/ranking outputs into cost-aware annotation tasks.
Explain:
- What task types exist
- How costs are calculated
- How budget is enforced
- How this connects to business value
- What tests were added
- Commands run and results
Do not proceed to Phase 9 until I approve.
```

---

# Phase 9 — Label Studio export/import round-trip

## Goal

Make the output usable in a real annotation workflow.

A one-way export is useful. A round-trip is credible.

Workflow:

```text
AVLabelOps detects issue
→ exports Label Studio task
→ reviewer corrects label in Label Studio
→ AVLabelOps imports corrected label export
→ AVLabelOps compares before/after quality
```

## Build

### Export

Export annotation tasks into Label Studio JSON format.

Include:

- image path or URL
- scene id
- frame id
- existing labels
- predicted boxes if useful
- QA finding context
- recommended action

### Import

Parse Label Studio completed task export.

Map corrected labels back to internal schema.

### Before/after comparison

Generate report:

- corrected labels count
- resolved findings count
- unresolved findings count
- benchmark improvement if answer key exists

## Mandatory tests

- Export file conforms to expected Label Studio JSON shape.
- Export includes scene/frame metadata.
- Export includes existing labels.
- Export includes QA finding references.
- Import parses corrected labels.
- Imported corrections map back to internal object schema.
- Before/after comparison detects resolved missing-label issue.

## Completion gate

Run:

```bash
make test
python scripts/export_label_studio.py --tasks data/sample_outputs/tasks/annotation_tasks.json --out data/sample_outputs/label_studio/export.json
python scripts/import_label_studio.py --export data/sample_outputs/label_studio/sample_completed_export.json --out data/sample_outputs/label_studio/imported_corrections.json
```

## Phase completion report prompt

```text
Phase 9 is complete only if AVLabelOps supports Label Studio export/import round-trip.
Explain:
- What the exported task contains
- How corrected labels are imported
- How before/after quality is measured
- What tests were added
- Commands run and results
Do not proceed to Phase 10 until I approve.
```

---

# Phase 10 — Backend API and job orchestration

## Goal

Wrap the proven core in a clean backend API.

The API should expose the system; it should not hide weak core logic behind a UI.

## Build

FastAPI service with endpoints:

```text
GET  /health
GET  /datasets
POST /datasets/import-fixture
POST /predictions/validate
POST /runs/qa
POST /runs/benchmark
POST /runs/selection
POST /tasks/generate
POST /exports/label-studio
GET  /runs/{run_id}
GET  /runs/{run_id}/findings
GET  /runs/{run_id}/metrics
GET  /scenes/{scene_id}
GET  /frames/{frame_id}
```

Use background jobs for long-running tasks if needed.

Use Postgres for run metadata and local files/Parquet for artifacts.

## Data persistence

Store:

- dataset metadata
- prediction metadata
- run manifests
- benchmark metrics
- finding summaries
- task summaries
- export records

Do not store huge images in Postgres.

## Mandatory tests

- Health endpoint works.
- Dataset import endpoint creates dataset record.
- QA run endpoint creates run record and output artifacts.
- Benchmark endpoint returns metrics.
- Selection endpoint returns selected scenes.
- Run manifest is retrievable.
- Invalid dataset id returns clear error.
- API responses match Pydantic schemas.

## Completion gate

Run:

```bash
make test
uvicorn avlabelops_api.main:app --reload
```

Then manually confirm OpenAPI docs load at `/docs`.

## Phase completion report prompt

```text
Phase 10 is complete only if the backend exposes the benchmarked core through stable APIs.
Explain:
- What endpoints exist
- What data is persisted
- How artifacts are stored
- How a QA/benchmark/selection run flows through the API
- What tests were added
- Commands run and results
Do not proceed to Phase 11 until I approve.
```

---

# Phase 11 — Frontend workbench: scenario queue, inspector, benchmark report

## Goal

Build a workbench that makes the core system understandable and demo-ready.

This should not be a generic dashboard. The UI should center around the action queue and evidence.

## Build pages

### 1. Runs page

Shows:

- dataset version
- prediction version
- QA config hash
- ranking config hash
- benchmark metrics
- created time

### 2. Scenario queue

Shows ranked scenes with:

- priority
- scene tags
- object classes
- QA finding count
- rare score
- disagreement score
- recommended action
- estimated cost

### 3. Clip/frame inspector

Shows:

- image frame
- ground-truth boxes
- prediction boxes
- suspicious finding overlays
- frame timeline
- object list
- evidence panel

### 4. Benchmark report

Shows:

- precision/recall/F1
- metrics by defect type
- metrics by class
- false positives
- false negatives
- selector baseline comparison

### 5. Export page

Shows:

- selected annotation tasks
- cost summary
- export to Label Studio
- import corrected labels

## Mandatory frontend tests

- Scenario queue renders with fixture API data.
- Clip inspector renders image and boxes.
- Finding evidence panel displays metric-backed evidence.
- Benchmark report renders metrics.
- Empty/error states exist.
- Export button calls expected API endpoint.

Use Playwright or component tests where reasonable.

## Completion gate

Run:

```bash
make test
make lint
```

If frontend has separate commands:

```bash
cd apps/web && npm run lint && npm run test && npm run build
```

## Phase completion report prompt

```text
Phase 11 is complete only if the frontend workbench visualizes the real QA/ranking/benchmark outputs.
Explain:
- What pages were built
- How the scenario queue is generated
- How label vs prediction overlays work
- How benchmark results are displayed
- What tests were added
- Commands run and results
Do not proceed to Phase 12 until I approve.
```

---

# Phase 12 — Evidence-grounded review notes, not LLM-first agents

## Goal

Add a lightweight explanation layer that makes findings easier to review without weakening credibility.

This phase is optional. If built, it must be evidence-grounded.

## Rule

The explanation layer can only use evidence already produced by deterministic systems.

It may summarize:

- finding type
- frame id
- class
- confidence
- IoU
- scenario tags
- severity
- recommended action
- cost estimate

It may not invent:

- visual claims not present in metadata
- safety claims not supported by metrics
- model behavior not in predictions
- business claims not in benchmark/cost reports

## Build

Create evidence note generator.

Start with deterministic templates.

Example:

```text
This scene is recommended for QA review because frame frame_003 contains a high-confidence cyclist prediction with no matching ground-truth label. The best IoU with any cyclist label is 0.12, below the configured 0.30 threshold. The scene is tagged as intersection + occlusion + VRU, so severity is high.
```

Optional later: use LLM only to rewrite the deterministic note, while preserving citations/evidence fields.

## Mandatory tests

- Every note includes at least one metric-backed evidence item.
- Notes cannot be generated from empty evidence.
- Unsupported fields are rejected.
- Deterministic template output is stable.
- If LLM mode exists, test fallback to deterministic mode.

## Completion gate

Run:

```bash
make test
python scripts/generate_evidence_report.py --findings data/sample_outputs/qa_run/findings.json --tasks data/sample_outputs/tasks/annotation_tasks.json --out data/sample_outputs/evidence_report.md
```

## Phase completion report prompt

```text
Phase 12 is complete only if evidence-grounded review notes are generated from deterministic findings and metrics.
Explain:
- Why this is not an LLM-first system
- What evidence fields are used
- How unsupported claims are prevented
- What tests were added
- Commands run and results
Do not proceed to Phase 13 until I approve.
```

---

# Phase 13 — Final demo, README, benchmark report, and resume positioning

## Goal

Package AVLabelOps as a credible technical project.

The final deliverable must prove real value through benchmark outputs and a clear workflow.

## Build docs

### README.md must include

- one-line project description
- problem statement
- why AV data labeling matters
- what the MVP does
- architecture diagram
- dataset support
- benchmark methodology
- actual benchmark results
- active-learning baseline comparison
- Label Studio workflow
- limitations
- local setup
- demo commands

### docs/architecture.md must include

- system diagram
- data flow
- core modules
- storage layout
- API flow

### docs/benchmark_methodology.md must include

- synthetic corruption generation
- answer key structure
- metrics
- baselines
- limitations

### docs/demo_script.md must include

A 90-second demo flow:

1. Import fixture or nuScenes-mini sample.
2. Load baseline/candidate predictions.
3. Run QA.
4. Show suspicious label finding.
5. Show benchmark precision/recall.
6. Run active-learning selection.
7. Show baseline comparison.
8. Export Label Studio tasks.

### docs/resume_notes.md must include

Role-specific positioning:

- SWE
- MLE
- AI Engineer
- Data Engineer
- AV data/platform/perception roles

## Final proof commands

The project should support:

```bash
make demo
make benchmark
make export-label-studio
```

## Final README metric format

Do not invent metrics.

Use this format after running real benchmarks:

```text
On the deterministic fixture benchmark with N injected defects:
- Overall precision: X
- Overall recall: Y
- Missing-label recall: Z
- Wrong-class recall: A
- Duplicate-label recall: B
- Top-K precision: C

Under a simulated 10% annotation budget:
- Random selector captured X high-severity findings
- AVLabelOps selector captured Y high-severity findings
- Improvement over random: Z%
```

## Completion gate

Do not call the project complete until:

- `make ci` passes
- `make benchmark` passes
- README contains actual benchmark numbers
- demo script works from a fresh clone
- at least one Label Studio export file is generated
- limitations are clearly documented

## Phase completion report prompt

```text
Phase 13 is complete only if AVLabelOps is demo-ready, benchmarked, documented, and honest about limitations.
Explain:
- Final architecture
- Final benchmark numbers
- Final demo workflow
- What makes the project credible
- What limitations remain
- Resume bullets generated from real results only
- Commands run and results
Do not claim production readiness.
```

---

# 7. Mandatory project rules

## Rule 1 — No phase skipping

Claude Code must not implement future-phase features early unless they are tiny scaffolds required by the current phase.

## Rule 2 — No fake metrics

All README/resume metrics must come from actual benchmark output files.

## Rule 3 — No LLM decision-making in core QA

LLMs can summarize evidence only after deterministic evidence exists.

## Rule 4 — Every benchmark is reproducible

Every benchmark run must include run manifest, config hash, dataset hash, prediction version, and seed.

## Rule 5 — Tests are required per phase

No phase is complete without tests.

## Rule 6 — UI is not the product

The product is the benchmarked data-quality and active-learning engine. The UI is the workbench that exposes it.

## Rule 7 — Be honest about data

Clearly separate:

- deterministic fixture data
- synthetic corruptions
- optional nuScenes-mini import
- model predictions generated/imported by the project

---

# 8. Success criteria for the MVP

The MVP is successful when it can do this end-to-end:

1. Load deterministic AV fixture dataset.
2. Load or generate model predictions.
3. Inject known label/prediction defects with answer key.
4. Run label QA and produce structured findings.
5. Evaluate findings against answer key with precision/recall.
6. Rank scenes for annotation under fixed budget.
7. Compare ranking against random/uncertainty/rarity/disagreement baselines.
8. Generate cost-aware annotation tasks.
9. Export tasks to Label Studio JSON.
10. Import corrected labels from Label Studio-style output.
11. Show scenario queue and clip inspector in frontend.
12. Generate benchmark report and README metrics.

---

# 9. Strong final positioning

Use this positioning everywhere:

> AVLabelOps is a reproducible AV perception-data quality system that detects label defects, mines long-tail scenes, compares model prediction versions, selects high-value annotation tasks under budget, and proves value through benchmarked active-learning experiments.

Avoid this positioning:

> AI dashboard for autonomous vehicle labels.

Avoid:

> Multi-agent autonomous vehicle copilot.

Prefer:

> Benchmark-first AV data-quality workbench.

---

# 10. Future extensions after MVP

Only after the MVP is complete:

1. Add real detector inference on camera frames.
2. Add lidar/BEV visualization.
3. Add 3D box support.
4. Add W&B experiment tracking.
5. Add model-regression reports for perception model releases.
6. Add dataset embedding search for near-duplicate detection.
7. Add CARLA/OpenSCENARIO scenario export for risky scenes.
8. Add Kubernetes job orchestration.
9. Add cloud object storage.
10. Add authentication and multi-user review workflow.

These are not MVP requirements.

---

# 11. First prompt to Claude Code

Use this to start the build:

```text
We are building AVLabelOps. Read PLAN.md fully. Implement Phase 0 only.

Important constraints:
- Do not build AV features yet.
- Do not add LLM agents.
- Do not add unnecessary cloud/Kubernetes infrastructure.
- Create the monorepo foundation, quality gates, Makefile, CI, and smoke tests exactly as described.
- Add a short README with thesis, non-goals, and setup commands.
- Run the mandatory checks.
- Stop after Phase 0 and produce a phase-completion report.

Do not proceed to Phase 1 until I approve.
```

---

# 12. Second prompt after Phase 0 approval

```text
Proceed to Phase 1 only.

Implement the internal AV schema, deterministic fixture dataset, fixture loader, validation rules, and run lineage utilities.

Add mandatory tests for schema validation, fixture determinism, dataset hashing, and run manifest hashing.

Do not implement nuScenes support, prediction ingestion, QA detection, active learning, API endpoints, frontend pages, or LLM explanations yet.

After implementation, run the required commands and produce the Phase 1 completion report explaining what we built, how it works, and why it matters.
```

---

This plan intentionally builds technical credibility before UI polish. If executed properly, AVLabelOps will look like a serious AV data-quality platform, not a project assembled to impress recruiters.
