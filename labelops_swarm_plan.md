# AVLabelOps — MVP Build Plan

## Project thesis

**AVLabelOps** is an autonomous-vehicle dataset triage workbench. It helps AV data teams decide which driving scenes are worth labeling next, which existing labels are suspicious, and which rare safety-critical scenarios should be added to a training or QA queue.

The MVP is not a generic dashboard. It is a workflow tool with a clear output:

> **Input:** AV scenes, labels, optional model predictions, and metadata.  
> **Process:** Detect label defects, mine rare scenarios, rank scenes under an annotation budget, explain why each scene matters, and export a relabel/labeling queue.  
> **Output:** A prioritized annotation manifest plus benchmark metrics proving the system works.

The project should be built so it can be showcased to autonomous-vehicle companies such as Tesla, Nuro, Waymo, Zoox, Aurora, and similar AV / robotics / perception teams.

---

## MVP success definition

The MVP is successful when all of the following are true:

1. A user can run the project locally with Docker or documented local setup.
2. The system can load a deterministic fixture AV dataset without downloading a large public dataset.
3. The system can optionally import nuScenes-mini later through a separate adapter, but the MVP must not depend on this download.
4. The UI shows a scenario queue, a frame/clip inspector, object boxes, labels, predictions, QA findings, agent explanations, and export actions.
5. The backend detects injected label defects such as missing labels, wrong classes, shifted boxes, duplicates, and temporal flickers.
6. The active-learning ranker prioritizes scenes using label defect severity, rarity, uncertainty, disagreement, safety relevance, and diversity.
7. The benchmark runner reports precision, recall, F1, top-K precision, rare-scenario coverage, and annotation-budget efficiency.
8. The exporter creates at least CSV and Label Studio-compatible JSON task manifests.
9. Every phase is tested before moving to the next phase.
10. After every phase, Claude Code must explain to Chetan what was built, how it works, how it was tested, and why it matters.

---

## Non-goals for MVP

Do **not** build a full self-driving stack.

Do **not** train a large perception model in the MVP.

Do **not** require full Waymo or full nuScenes download for the first working version.

Do **not** build a generic analytics dashboard.

Do **not** use agents to replace deterministic validation. Agents explain and route findings; deterministic engines compute the main results.

Do **not** make the LLM required for core tests. The project must work offline with deterministic explanation templates. LLM integration can be optional.

---

## Recommended MVP stack

### Backend

- Python 3.11+
- FastAPI
- Pydantic v2
- SQLAlchemy or SQLModel
- PostgreSQL for metadata
- SQLite allowed only for tests
- Redis + RQ or Celery for async jobs
- Pytest
- Ruff
- Mypy or Pyright where practical

### Data / ML / Evaluation

- NumPy
- pandas or Polars
- PyArrow / Parquet
- scikit-learn
- OpenCV optional for image utilities
- Pillow for simple image/fixture generation
- MLflow or Weights & Biases can be added later, but not required for MVP

### Frontend

- Next.js
- TypeScript
- Tailwind CSS
- shadcn/ui or clean component primitives
- React Query / TanStack Query
- Canvas or SVG overlays for bounding boxes
- Playwright for end-to-end tests
- Vitest / React Testing Library for component tests

### Infrastructure

- Docker Compose
- Makefile
- GitHub Actions CI
- Local object storage can be represented by filesystem in MVP; MinIO is optional after core flow works

---

## Target repository structure

```text
labelops-swarm/
  README.md
  PLAN.md
  Makefile
  docker-compose.yml
  .github/workflows/ci.yml

  apps/
    web/
      package.json
      src/
        app/
        components/
        lib/
        tests/

  services/
    api/
      pyproject.toml
      app/
        main.py
        config.py
        db/
        models/
        schemas/
        routers/
        services/
        jobs/
        tests/

  packages/
    labelops-core/
      pyproject.toml
      labelops_core/
        geometry/
        fixtures/
        importers/
        qa/
        ranking/
        agents/
        exports/
        benchmark/
        tests/

  data/
    fixtures/
    generated/
    exports/

  docs/
    architecture.md
    benchmark_report.md
    demo_script.md
```

`labelops-core` should contain the deterministic algorithms and be testable without the API or UI. The API wraps the core logic. The UI calls the API.

---

## Global Claude Code system prompt

Use this as the top-level instruction when building with Claude Code.

```text
You are acting as a senior software engineer, ML infrastructure engineer, and product-minded AV data systems engineer.

We are building AVLabelOps, an autonomous-vehicle dataset triage workbench. The product finds suspicious labels, rare safety scenarios, model/label disagreements, and high-value clips for annotation. It exports annotation manifests and proves value through a benchmark.

Hard rules:
1. Build phase by phase only.
2. Do not move to the next phase until the current phase's mandatory tests pass.
3. Do not invent features beyond the phase scope.
4. Do not make the MVP depend on a large external dataset. Use deterministic fixtures first.
5. Keep algorithms deterministic first; LLM/agent layers may explain results but must not be required for correctness.
6. Every phase must end with a human-readable explanation for Chetan:
   - What we built
   - Why we built it
   - How it works internally
   - What files changed
   - What tests were added
   - What commands were run
   - What passed and what failed
   - Whether we are allowed to move to the next phase
7. If tests fail, stop and fix them before continuing.
8. Avoid direct pushes to main. Work in branches and PR-sized increments.
9. Prefer simple, reliable, well-tested code over clever abstractions.
10. The final product must look like a practical AV data operations tool, not a generic dashboard.

Before implementing any phase, restate the phase goal and implementation checklist. After implementing, produce the required phase summary and wait for approval before continuing.
```

---

## Phase gate format

At the end of every phase, Claude Code must produce this exact format:

```markdown
## Phase <N> Completion Report

### What we built
<plain-English summary>

### Why it matters
<how this contributes to AVLabelOps and AV recruiter value>

### How it works
<technical explanation without unnecessary jargon>

### Files changed
<list important files>

### Tests added
<list tests>

### Commands run
<commands and results>

### Current limitations
<what is intentionally not built yet>

### Gate decision
- [ ] All mandatory tests passed
- [ ] Phase scope completed
- [ ] No unrelated features added
- [ ] Ready for Chetan review

Do not proceed to the next phase until Chetan approves.
```

---

# Phase 0 — Project contract, scaffolding, and developer workflow

## Goal

Create the repository foundation so every later phase can be built safely and tested consistently.

This phase should not build product features. It should build the skeleton and quality gates.

## What to build

1. Create the monorepo layout.
2. Add root `README.md` with the project thesis and local setup placeholders.
3. Add this plan as `PLAN.md`.
4. Add a root `Makefile` with common commands:
   - `make install`
   - `make test`
   - `make lint`
   - `make format`
   - `make api`
   - `make web`
   - `make benchmark`
5. Add backend Python project under `services/api`.
6. Add core Python package under `packages/labelops-core`.
7. Add frontend Next.js app under `apps/web`.
8. Add Docker Compose with services:
   - api
   - web
   - postgres
   - redis
9. Add GitHub Actions CI that runs:
   - backend/core tests
   - backend/core lint
   - frontend typecheck
   - frontend tests
10. Add `.env.example` files.

## Mandatory tests

At this phase, tests are sanity checks only:

1. `packages/labelops-core/tests/test_sanity.py`
   - imports `labelops_core`
   - asserts package version exists
2. `services/api/app/tests/test_health.py`
   - starts FastAPI test client
   - `GET /health` returns 200 and `{ "status": "ok" }`
3. `apps/web` test
   - home page or root component renders project name
4. CI file exists and includes Python + Node checks.

## Acceptance criteria

The following commands must pass locally:

```bash
make test
make lint
```

If Docker Compose is included, this must also work or be clearly documented:

```bash
docker compose up --build
```

## Claude Code phase prompt

```text
Implement Phase 0 only. Create the monorepo scaffold, sanity tests, health endpoint, root Makefile, Docker Compose, and CI. Do not implement AV data logic yet. After implementation, run tests and provide the Phase 0 Completion Report. Stop after the report.
```

---

# Phase 1 — Core AV data model and deterministic fixture dataset

## Goal

Create a small deterministic AV-style dataset that lets the project work without external downloads.

The fixture dataset is the foundation for testing. It should include scenes, frames, objects, labels, predictions, trajectories, metadata, and known injected defects.

## Why this matters

AV datasets are large. Recruiters should be able to run the project quickly. A deterministic fixture dataset allows repeatable tests and metrics. Later, a nuScenes adapter can map real data into the same internal schema.

## What to build

### Internal data model

In `labelops-core`, define Pydantic models or dataclasses for:

1. `DatasetManifest`
   - dataset_id
   - name
   - version
   - scenes
   - created_at

2. `Scene`
   - scene_id
   - split
   - location
   - weather
   - time_of_day
   - tags
   - frame_ids

3. `Frame`
   - frame_id
   - scene_id
   - timestamp_ms
   - image_path
   - ego_speed_mps
   - ego_pose optional

4. `Box2D`
   - x
   - y
   - width
   - height
   - coordinate system documented as pixel coordinates

5. `ObjectLabel`
   - label_id
   - frame_id
   - track_id
   - class_name
   - box_2d
   - visibility
   - occlusion_level
   - source = `human_label`

6. `ModelPrediction`
   - prediction_id
   - frame_id
   - track_id optional
   - class_name
   - box_2d
   - confidence
   - model_version

7. `InjectedDefect`
   - defect_id
   - defect_type
   - frame_id
   - affected_label_id optional
   - expected_finding_type
   - severity
   - description

8. `QAFinding`
   - finding_id
   - scene_id
   - frame_id
   - finding_type
   - severity
   - object_class optional
   - evidence
   - score
   - recommended_action

### Fixture generator

Build a deterministic fixture generator:

```bash
make generate-fixtures
```

It should create a tiny dataset such as:

- 10 scenes
- 5 frames per scene
- simple generated placeholder images
- labels for cars, pedestrians, cyclists, trucks
- predictions with confidence scores
- scenario tags such as:
  - `night`
  - `rain`
  - `intersection`
  - `crosswalk`
  - `occlusion`
  - `vulnerable_road_user`

The fixture generator should also create an answer key for injected defects.

### Defects to include in fixtures

At minimum include:

1. Missing label
   - prediction exists, but human label is missing

2. Wrong class
   - human label says `car`, prediction says `cyclist` with overlapping box

3. Shifted box
   - human label box is noticeably shifted from prediction

4. Duplicate label
   - two human labels overlap heavily for the same object class

5. Temporal flicker
   - object appears in frame t-1 and t+1 but disappears in frame t

6. Low-value duplicate scene
   - near-identical scene metadata and object composition, used later for diversity tests

## Mandatory tests

1. Data model validation tests
   - valid objects pass
   - invalid box dimensions fail
   - invalid class names fail if class enum is used

2. Fixture determinism test
   - run generator twice with the same seed
   - output manifest hash is identical

3. Fixture completeness test
   - expected number of scenes, frames, labels, predictions exists
   - at least one vulnerable road user appears
   - at least one rare scenario tag appears
   - at least five defect types appear

4. Answer key test
   - every injected defect references an existing frame
   - expected finding type is non-empty

## Acceptance criteria

The fixture dataset must be small enough to commit if it is mostly JSON and generated placeholder images. If images are generated, keep them tiny and deterministic.

The following commands must pass:

```bash
make generate-fixtures
make test
```

## Claude Code phase prompt

```text
Implement Phase 1 only. Build the internal AV data model and deterministic fixture dataset generator in labelops-core. Include injected defects and an answer key. Do not build API persistence, UI, QA detection, ranking, or agents yet. Add mandatory tests for model validation, fixture determinism, fixture completeness, and answer-key integrity. Run make generate-fixtures and make test. Then provide the Phase 1 Completion Report and stop.
```

---

# Phase 2 — Backend metadata API and persistence

## Goal

Expose the fixture dataset through a clean backend API. Store dataset metadata, scenes, frames, labels, predictions, and defects in a database.

## Why this matters

The frontend and future analysis jobs need a stable API. This phase turns the core data model into a real platform backend.

## What to build

### Database schema

Create tables for:

- datasets
- scenes
- frames
- object_labels
- model_predictions
- injected_defects
- qa_findings, initially empty
- analysis_runs, initially empty
- export_jobs, initially empty

Use Postgres for the real app and SQLite for tests if easier.

### API endpoints

Add these endpoints:

```http
GET /health
GET /datasets
POST /datasets/import-fixture
GET /datasets/{dataset_id}
GET /datasets/{dataset_id}/scenes
GET /scenes/{scene_id}
GET /scenes/{scene_id}/frames
GET /frames/{frame_id}
GET /frames/{frame_id}/labels
GET /frames/{frame_id}/predictions
GET /datasets/{dataset_id}/defects
```

### Import behavior

`POST /datasets/import-fixture` should:

1. Read the generated fixture manifest.
2. Insert records into the database.
3. Be idempotent for the same dataset id and version.
4. Return counts of imported scenes, frames, labels, predictions, and defects.

### API response rules

Responses must be typed using Pydantic schemas. Do not return raw ORM objects.

## Mandatory tests

1. API import test
   - imports fixture dataset
   - verifies counts

2. Idempotency test
   - import same fixture twice
   - counts do not double

3. Scene listing test
   - `GET /datasets/{dataset_id}/scenes` returns expected scenes

4. Frame details test
   - frame endpoint includes labels and predictions through separate endpoints

5. Not found tests
   - invalid dataset/scene/frame returns 404

6. Contract test
   - endpoint response schemas contain required fields

## Acceptance criteria

These commands must pass:

```bash
make test
make api
```

Manual check:

1. Start API.
2. Import fixture dataset.
3. Open API docs.
4. Verify endpoints work.

## Claude Code phase prompt

```text
Implement Phase 2 only. Add database persistence and FastAPI endpoints for importing and browsing the fixture AV dataset. Keep analysis logic out of this phase. Ensure fixture import is idempotent. Add mandatory API tests for import, idempotency, scene/frame retrieval, 404s, and schema contracts. Run tests. Then explain what was built and stop.
```

---

# Phase 3 — Frontend Scenario Queue and Clip Inspector

## Goal

Build the first useful UI: a scenario queue and a clip/frame inspector that shows labels and predictions over images.

## Why this matters

The project must look like an AV data workbench, not a backend-only tool. Recruiters should be able to click through scenes and understand the product in under 60 seconds.

## What to build

### Frontend pages

1. `/`
   - project landing page
   - CTA: `Import fixture dataset`
   - CTA: `Open scenario queue`

2. `/scenes`
   - scenario queue table/card list
   - columns/cards:
     - scene id
     - tags
     - weather
     - time of day
     - frame count
     - object counts
     - placeholder priority field, initially `Not analyzed`

3. `/scenes/[sceneId]`
   - scene detail page
   - frame strip or frame selector
   - selected frame image
   - label overlay
   - prediction overlay
   - side panel showing:
     - labels
     - predictions
     - metadata

### Overlay requirements

The MVP can use 2D SVG or canvas boxes over placeholder images.

Use distinguishable visual styles for:

- human labels
- model predictions
- selected object

Do not worry about perfect AV visualization yet.

### API client

Create a typed API client in the frontend. Avoid hardcoding mock data once backend endpoints exist.

## Mandatory tests

1. Component test
   - scenario queue renders scene cards/table rows

2. Component test
   - clip inspector renders image and at least one label/prediction overlay

3. API client test
   - validates happy path response parsing

4. E2E test using Playwright
   - user can open home page
   - import fixture or use pre-imported fixture depending on setup
   - navigate to scenario queue
   - open one scene
   - see frame inspector

5. Accessibility sanity
   - buttons have accessible labels
   - core page titles exist

## Acceptance criteria

The following should pass:

```bash
make test
make web
```

Manual demo should show:

1. Fixture dataset imported.
2. Scenario queue visible.
3. Scene detail page visible.
4. Boxes overlay on a frame.

## Claude Code phase prompt

```text
Implement Phase 3 only. Build the frontend scenario queue and clip inspector using the backend APIs from Phase 2. Do not implement label QA, ranking, agents, or exports yet. Add required component and E2E tests. Run all tests and provide the Phase 3 Completion Report. Stop after the report.
```

---

# Phase 4 — Label QA engine

## Goal

Build deterministic algorithms that detect suspicious annotations using labels, predictions, temporal consistency, and injected defect ground truth.

## Why this matters

This is the first real intelligence layer. The platform must prove it can catch bad labels before they pollute training data.

## What to build

### Geometry utilities

Implement in `labelops-core/geometry`:

- `area(box)`
- `intersection(box_a, box_b)`
- `iou(box_a, box_b)`
- `center_distance(box_a, box_b)`
- `normalized_center_distance(box_a, box_b)`
- `box_shift_ratio(box_a, box_b)`

### Matching utilities

Implement label-prediction matching:

- greedy matching by IoU
- class-aware matching
- class-agnostic matching
- confidence threshold support

### QA detectors

Build detectors for:

1. **Missing label detector**
   - high-confidence prediction has no matching human label above IoU threshold

2. **Wrong class detector**
   - prediction and label overlap strongly, but class names differ

3. **Shifted box detector**
   - class matches, but IoU is below acceptable threshold and centers are suspiciously far apart

4. **Duplicate label detector**
   - two human labels of same class overlap heavily in same frame

5. **Temporal flicker detector**
   - same track or spatially similar object exists before and after a frame but is missing in the middle

6. **Low-confidence noisy prediction filter**
   - avoids flagging weak predictions as missing labels

### Finding severity

Assign severity:

- `critical`: vulnerable road user missing or wrong near ego path / crosswalk / occlusion
- `high`: missing/wrong class for pedestrian, cyclist, emergency vehicle, or truck
- `medium`: shifted box or duplicate for important object
- `low`: minor duplicate or low-risk object issue

### Backend integration

Add endpoint:

```http
POST /datasets/{dataset_id}/analysis/label-qa
GET /datasets/{dataset_id}/qa-findings
GET /scenes/{scene_id}/qa-findings
```

For MVP, analysis can run synchronously for the small fixture dataset. It can later become async.

### Frontend integration

Update UI:

- Add `Run Label QA` button.
- Scenario queue shows number of findings and highest severity.
- Scene detail page shows findings attached to frames.
- Inspector highlights suspicious boxes.

## Mandatory tests

### Core algorithm tests

1. IoU tests
   - identical boxes IoU = 1
   - non-overlapping boxes IoU = 0
   - partial overlap has expected value

2. Missing label detector test
   - injected missing label is detected

3. Wrong class detector test
   - injected wrong class is detected

4. Shifted box detector test
   - injected shifted box is detected

5. Duplicate label detector test
   - injected duplicate label is detected

6. Temporal flicker detector test
   - injected flicker is detected

7. Low-confidence filter test
   - low-confidence prediction does not create false missing-label finding

8. Finding schema test
   - every finding has scene_id, frame_id, type, severity, evidence, score, recommended_action

### Backend tests

1. Running label QA creates findings.
2. Running label QA twice does not duplicate findings for same analysis version.
3. Findings can be listed by dataset.
4. Findings can be listed by scene.

### Frontend tests

1. Scenario queue displays finding counts.
2. Scene inspector displays finding panel.
3. Run Label QA button triggers API call and refreshes results.

## Benchmark gate

Create a small benchmark evaluator:

```bash
make benchmark-label-qa
```

It should compare detected findings against injected defect answer key.

Minimum Phase 4 thresholds on fixture dataset:

- recall >= 0.80
- precision >= 0.70
- no critical injected defect missed

These thresholds are intentionally reachable for deterministic fixtures.

## Acceptance criteria

The following must pass:

```bash
make test
make benchmark-label-qa
```

The UI must show actual QA findings, not placeholder data.

## Claude Code phase prompt

```text
Implement Phase 4 only. Build deterministic label QA algorithms for missing labels, wrong classes, shifted boxes, duplicates, temporal flicker, and low-confidence filtering. Integrate QA findings into backend endpoints and frontend display. Add mandatory unit, API, frontend, and benchmark tests. The benchmark must achieve at least 0.80 recall and 0.70 precision on the fixture answer key with no missed critical injected defects. Do not build active learning, agents, or exports yet. Run all tests and benchmarks, then provide the Phase 4 Completion Report and stop.
```

---

# Phase 5 — Rare scenario mining and active-learning ranker

## Goal

Rank scenes and frames by annotation value. The system should decide which clips should be labeled or reviewed first under a fixed annotation budget.

## Why this matters

This is the core business value:

> Stop labeling random miles. Label the miles that move the model.

The output should be a prioritized queue, not charts.

## What to build

### Scenario feature extraction

For each scene, compute features:

- number of frames
- object counts by class
- vulnerable road user count
- pedestrian/cyclist presence
- night/rain/intersection/crosswalk/occlusion tags
- number of QA findings
- maximum QA severity
- average prediction confidence
- model-label disagreement count
- duplicate similarity to other scenes
- rarity score
- safety relevance score

### Rarity scoring

Rarity should be based on underrepresented tags/classes.

Examples:

- cyclist + night + intersection = rare
- pedestrian + occlusion + crosswalk = rare
- truck + rain + low visibility = rare

Compute rarity using inverse frequency over fixture dataset:

```text
rarity_score = sum(inverse_frequency(tag_or_class)) normalized to 0-100
```

### Disagreement scoring

Use QA findings and prediction/label mismatches:

- missing label findings
- wrong class findings
- high-confidence unmatched predictions
- low-confidence predictions on important classes

### Diversity scoring

Avoid selecting near-duplicates. For MVP, represent scenes with simple feature vectors and penalize scenes too similar to already-selected scenes.

### Active-learning ranker

Create a deterministic weighted ranking:

```text
priority_score =
  0.30 * qa_severity_score +
  0.25 * rarity_score +
  0.20 * disagreement_score +
  0.15 * safety_relevance_score +
  0.10 * diversity_score
```

Weights should be configurable.

### Annotation budget selector

Given a budget such as 10%, return selected scenes.

Endpoint:

```http
POST /datasets/{dataset_id}/analysis/rank-scenes
GET /datasets/{dataset_id}/ranking
GET /datasets/{dataset_id}/annotation-queue?budget_percent=10
```

### Frontend updates

Scenario Queue should now show:

- priority score
- recommended action
- reason summary
- tags
- finding count
- selected under budget yes/no

Add filters:

- severity
- class
- scenario tag
- recommended action

## Recommended actions

Possible actions:

- `send_to_relabel`
- `send_to_qa_review`
- `label_next`
- `add_to_rare_scenario_set`
- `ignore_low_value_duplicate`

## Mandatory tests

### Core tests

1. Rarity score test
   - rare tag combination scores higher than common tag combination

2. QA severity influence test
   - scene with critical QA finding ranks higher than otherwise similar clean scene

3. Disagreement score test
   - scene with high model-label disagreement gets higher score

4. Diversity test
   - selector avoids selecting only duplicates when budget is limited

5. Budget selector test
   - 10% budget on 10 scenes returns exactly 1 scene or documented rounding behavior

6. Recommendation test
   - missing vulnerable road user should recommend QA/relabel, not ignore

### Backend tests

1. Ranking endpoint creates ranking results.
2. Ranking endpoint requires label QA to have run, or runs with degraded mode clearly.
3. Annotation queue endpoint returns budgeted list.
4. Re-running ranking is idempotent for same config.

### Frontend tests

1. Scenario queue displays priority scores.
2. Filters work.
3. Annotation budget selector displays selected scenes.

## Benchmark gate

Create:

```bash
make benchmark-ranking
```

Measure:

- top-K precision for injected high-value scenes
- rare scenario coverage in selected budget
- duplicate reduction vs random baseline

Minimum Phase 5 thresholds on fixture dataset:

- top-3 precision >= 0.66
- rare scenario coverage under 30% budget beats random baseline
- duplicate scene selection is lower than random baseline

## Acceptance criteria

The following must pass:

```bash
make test
make benchmark-ranking
```

The UI must show a real prioritized queue.

## Claude Code phase prompt

```text
Implement Phase 5 only. Build rare scenario mining, scene feature extraction, deterministic active-learning ranking, diversity-aware budget selection, backend ranking endpoints, and frontend priority queue updates. Use QA findings from Phase 4. Add all required unit, API, frontend, and ranking benchmark tests. Do not build agents or exports yet. The benchmark must show better rare-scenario coverage than random under a fixed budget. Run all tests and provide the Phase 5 Completion Report. Stop after the report.
```

---

# Phase 6 — Multi-agent explanation layer

## Goal

Add a structured explanation layer that makes the system feel like a multi-agent AV data triage swarm.

The agents should explain and route deterministic findings. They should not be the source of truth for label QA or ranking.

## Why this matters

Recruiters should see that the platform can reason about AV data quality workflows. The agent panel should make it clear why a scene was selected and what action should happen next.

## Agent design

Implement deterministic agents first. Each agent consumes structured scene features, QA findings, and ranking results, then produces structured outputs.

### Agent 1: Label Consistency Agent

Responsibilities:

- explains missing labels, duplicates, temporal flickers, shifted boxes
- cites frame ids, object classes, and evidence
- recommends relabel or QA review

### Agent 2: Model Disagreement Agent

Responsibilities:

- explains model-vs-label disagreements
- highlights high-confidence predictions not matched by labels
- identifies wrong class conflicts

### Agent 3: Rare Scenario Agent

Responsibilities:

- explains why the scenario is rare
- identifies rare tag/class combinations
- notes safety-critical elements such as vulnerable road users, crosswalks, occlusion, night/rain/intersections

### Agent 4: Cost Optimizer Agent

Responsibilities:

- chooses cheapest useful action:
  - QA review
  - full relabel
  - label next
  - add to rare scenario set
  - ignore duplicate
- explains why this action is cost-effective

### Agent 5: Export Agent

Responsibilities:

- prepares a structured task summary for annotation export
- lists task reason, evidence, frame ids, and priority

## Output schema

Create `AgentFinding` schema:

```json
{
  "agent_name": "RareScenarioAgent",
  "scene_id": "scene_001",
  "summary": "Night cyclist near intersection is underrepresented.",
  "evidence": [
    "scene has tags: night, intersection, vulnerable_road_user",
    "cyclist appears in 2 frames",
    "this tag combination appears in 1/10 scenes"
  ],
  "recommended_action": "label_next",
  "confidence": 0.87
}
```

## Optional LLM mode

Add an interface that could call an LLM later, but the MVP must run without one.

Suggested design:

- `ExplanationProvider` protocol/interface
- `DeterministicExplanationProvider` default
- `LLMExplanationProvider` optional, behind env var

Do not require API keys in tests.

## Backend endpoints

```http
POST /datasets/{dataset_id}/analysis/agents
GET /datasets/{dataset_id}/agent-findings
GET /scenes/{scene_id}/agent-findings
```

## Frontend updates

On scene detail page, add `Agent Debate Panel`:

- Label Consistency Agent card
- Model Disagreement Agent card
- Rare Scenario Agent card
- Cost Optimizer Agent card
- Export Agent card

Each card should show:

- summary
- evidence bullets
- recommended action
- confidence

## Mandatory tests

### Core tests

1. Agent output schema validation.
2. Label Consistency Agent explains at least one known QA finding.
3. Rare Scenario Agent assigns higher confidence to rare tagged scene than common scene.
4. Cost Optimizer recommends `send_to_qa_review` for suspicious label defects.
5. Export Agent includes scene id, frame ids, reason, and priority.
6. Agents must not hallucinate evidence:
   - every evidence item must reference existing scene tags, frame ids, QA findings, or ranking features.

### Backend tests

1. Agent analysis creates findings.
2. Agent analysis is idempotent for same dataset and analysis version.
3. Scene-level agent findings endpoint works.

### Frontend tests

1. Agent Debate Panel renders all agent cards for a scene with findings.
2. Evidence bullets are displayed.
3. Recommended action is visible.

## Acceptance criteria

The following must pass:

```bash
make test
```

Manual demo:

1. Run label QA.
2. Run ranking.
3. Run agents.
4. Open high-priority scene.
5. Agent panel explains why the scene is worth review/labeling.

## Claude Code phase prompt

```text
Implement Phase 6 only. Add deterministic multi-agent explanation layer with Label Consistency, Model Disagreement, Rare Scenario, Cost Optimizer, and Export agents. Agents must consume existing QA/ranking data and produce structured evidence-grounded outputs. Do not require an LLM. Add optional interface for future LLM provider but keep tests offline. Add backend endpoints and frontend Agent Debate Panel. Include tests that prevent hallucinated evidence. Run tests and provide the Phase 6 Completion Report. Stop after the report.
```

---

# Phase 7 — Annotation export workflow

## Goal

Turn the prioritized queue into usable output files for annotation or QA workflows.

## Why this matters

The product must produce an artifact, not just display findings. Exported task manifests make it feel like a real AV data operations tool.

## What to build

### Export formats

Implement at least three exports:

1. CSV annotation queue
2. Label Studio-compatible JSON task manifest
3. QA report JSON

Optional if easy:

4. COCO-style 2D detection JSON

### Export inputs

Exports should be generated from:

- selected budget queue
- QA findings
- agent findings
- scene/frame metadata
- recommended action

### Export output fields

CSV should include:

- task_id
- dataset_id
- scene_id
- frame_ids
- priority_score
- recommended_action
- finding_types
- object_classes
- scenario_tags
- reason_summary
- evidence

Label Studio JSON should include task data:

- image path or URL
- scene id
- frame id
- existing labels if available
- predictions if available
- notes explaining why this task was selected

QA report JSON should include:

- run id
- dataset id
- created at
- total tasks
- severity breakdown
- rare scenario breakdown
- expected cost category
- tasks

### Backend endpoints

```http
POST /datasets/{dataset_id}/exports
GET /datasets/{dataset_id}/exports
GET /exports/{export_id}/download
```

### Frontend updates

Add Export page:

- choose budget percent
- choose export type
- preview selected tasks
- click generate export
- download file

## Mandatory tests

### Core tests

1. CSV export contains expected columns.
2. Label Studio export is valid JSON list.
3. Export includes only selected queue items under budget.
4. Export evidence references existing QA/agent findings.
5. Empty queue export fails with clear error.

### Backend tests

1. Export creation endpoint writes file.
2. Export listing endpoint returns export metadata.
3. Download endpoint returns correct content type.
4. Invalid export type returns 400.

### Frontend tests

1. Export page renders.
2. User can select budget/export type.
3. Generate export button triggers API call.
4. Export preview shows task count.

## Acceptance criteria

The following must pass:

```bash
make test
```

Manual demo:

1. Import dataset.
2. Run QA.
3. Run ranking.
4. Run agents.
5. Export top 30% as Label Studio JSON and CSV.
6. Verify files exist in `data/exports` or configured export directory.

## Claude Code phase prompt

```text
Implement Phase 7 only. Add CSV, Label Studio JSON, and QA report JSON export workflows based on the prioritized annotation queue, QA findings, and agent findings. Add backend export endpoints and frontend export page. Do not add new analysis algorithms. Add mandatory export tests. Run tests and provide the Phase 7 Completion Report. Stop after the report.
```

---

# Phase 8 — Benchmark suite and product-grade metrics

## Goal

Create a benchmark suite that proves AVLabelOps works on deterministic data with ground truth.

## Why this matters

This is the difference between a flashy project and a serious AV/MLE platform project. The README and resume need real measured results.

## What to build

### Benchmark commands

Add:

```bash
make benchmark
make benchmark-label-qa
make benchmark-ranking
make benchmark-export
```

`make benchmark` should run all benchmark modules and write a report.

### Benchmark report output

Write reports to:

```text
data/generated/benchmark_report.json
docs/benchmark_report.md
```

### Label QA metrics

Compute:

- true positives
- false positives
- false negatives
- precision
- recall
- F1
- critical defect recall
- metrics by defect type

### Ranking metrics

Compute:

- top-K precision for high-value scenes
- rare-scenario coverage under budget
- duplicate reduction vs random baseline
- average priority score of selected scenes
- safety-critical scene selection rate

### Export metrics

Compute:

- export task count
- percent tasks with evidence
- percent tasks with recommended action
- schema validity

### Baselines

Add random baseline for ranking:

- random selection under same budget
- compare rare-scenario coverage
- compare duplicate rate
- compare high-value scene selection

Use deterministic random seed.

## Minimum metrics for MVP

On the deterministic fixture dataset, the benchmark should meet:

- label QA precision >= 0.70
- label QA recall >= 0.80
- critical defect recall = 1.00
- ranking top-3 precision >= 0.66
- rare-scenario coverage beats random baseline under limited budget
- exported tasks with evidence >= 0.95

## Mandatory tests

1. Benchmark command test
   - benchmark runs end to end
   - report files are created

2. Metric correctness test
   - known confusion matrix produces expected precision/recall/F1

3. Baseline determinism test
   - random baseline with fixed seed is stable

4. Threshold gate test
   - CI fails if benchmark metrics fall below thresholds

5. Markdown report test
   - report includes summary, metrics table, and limitations section

## Acceptance criteria

The following must pass:

```bash
make test
make benchmark
```

`docs/benchmark_report.md` must include a recruiter-readable summary.

## Claude Code phase prompt

```text
Implement Phase 8 only. Build the benchmark suite and report generation for label QA, ranking, exports, and random baselines. Enforce minimum MVP thresholds in tests or CI. Generate docs/benchmark_report.md with metrics and limitations. Do not add new product features. Run make test and make benchmark, then provide the Phase 8 Completion Report. Stop after the report.
```

---

# Phase 9 — nuScenes-mini adapter, optional but high-value

## Goal

Add an optional adapter that maps nuScenes-mini data into AVLabelOps's internal schema.

## Why this matters

The deterministic fixture proves the system. The nuScenes-mini adapter proves the system can touch real AV-style data.

This phase is optional for the first MVP but highly valuable for the final showcase.

## Scope constraints

Do not require nuScenes-mini in CI.

Do not commit the nuScenes dataset.

The adapter should run only if the user provides a local dataset path.

## What to build

### Import command

```bash
make import-nuscenes-mini DATASET_PATH=/path/to/nuscenes
```

or CLI:

```bash
python -m labelops_core.importers.nuscenes_mini --dataset-path /path/to/nuscenes --output data/generated/nuscenes_mini_manifest.json
```

### Mapping behavior

Map nuScenes concepts into internal schema:

- scene → Scene
- sample → Frame
- sample_data camera image → image_path
- sample_annotation → ObjectLabel
- category → normalized class_name
- visibility/token metadata → visibility/occlusion approximation
- scene description → tags when possible

### Prediction handling

For MVP, generated pseudo-predictions can be created from labels by applying controlled noise. This keeps the QA benchmark possible without training a detector.

### Tests

Use tiny mocked nuScenes-like JSON fixtures, not the real dataset.

## Mandatory tests

1. Mock nuScenes scene maps to internal Scene.
2. Mock sample maps to Frame.
3. Mock annotation maps to ObjectLabel.
4. Missing camera image is handled gracefully.
5. Class normalization works.
6. CLI fails clearly when dataset path is missing.

## Acceptance criteria

The following must pass without real nuScenes installed:

```bash
make test
```

If local nuScenes-mini is available, manual import should work.

## Claude Code phase prompt

```text
Implement Phase 9 only if earlier MVP phases are complete. Add an optional nuScenes-mini adapter that maps local nuScenes-mini data into AVLabelOps's internal schema. Do not require real nuScenes data in CI. Use mocked fixtures for tests. Add clear docs for how to run the importer locally. Run tests and provide the Phase 9 Completion Report. Stop after the report.
```

---

# Phase 10 — Demo polish, README, and recruiter-ready story

## Goal

Make the project easy to understand, run, and showcase.

## Why this matters

For recruiters and hiring managers, the project needs a crisp story, visible demo, real metrics, and clean documentation.

## What to build

### README structure

Update `README.md` with:

1. Project title and tagline

```text
AVLabelOps — Active learning + label QA for autonomous vehicle datasets.
Stop labeling random miles. Label the miles that move the model.
```

2. 5-sentence product explanation
3. Screenshots or GIF placeholders
4. Quickstart
5. Demo workflow
6. Architecture diagram
7. Benchmark results
8. Tech stack
9. Limitations
10. Future work

### Demo script

Create `docs/demo_script.md` with a 90-second demo:

1. Import fixture dataset.
2. Show scenario queue.
3. Run label QA.
4. Open suspicious cyclist/VRU case.
5. Show agent explanations.
6. Run active-learning ranking.
7. Export top 30% Label Studio queue.
8. Show benchmark report.

### Architecture doc

Create `docs/architecture.md`:

- data flow diagram in Mermaid
- service boundaries
- core data model
- QA engine
- ranking engine
- agents
- exporter
- benchmark suite

### Resume bullets

Create `docs/resume_bullets.md` with several versions:

#### AI Engineer bullet

```text
Built AVLabelOps, a multi-agent AV dataset triage platform that explains model-label disagreements, rare safety scenarios, and relabel recommendations using evidence-grounded agent outputs over scene metadata, predictions, and QA findings.
```

#### MLE bullet

```text
Built an active-learning and label-QA system for autonomous-driving datasets, detecting injected annotation defects with precision/recall benchmarking and ranking high-value scenes under a simulated annotation budget.
```

#### Data Engineer bullet

```text
Designed a reproducible AV data pipeline for scenes, frames, labels, predictions, QA findings, ranking outputs, and export manifests, with deterministic fixtures, benchmark reports, and schema-validated metadata APIs.
```

#### SWE bullet

```text
Developed a full-stack AV data operations workbench with FastAPI, Next.js, typed APIs, scene inspection, bounding-box overlays, analysis workflows, and Label Studio-compatible export generation.
```

Replace generic metrics with actual benchmark results after Phase 8.

## Mandatory tests

1. README quickstart commands must be correct.
2. Mermaid diagram renders in Markdown-compatible syntax.
3. Demo script references real pages/features.
4. `make test` and `make benchmark` pass from a clean checkout.

## Acceptance criteria

Final demo should support this story:

> “AVLabelOps imports AV scenes, detects suspicious labels, mines rare safety scenarios, ranks what to annotate next under a fixed budget, explains the recommendation with multi-agent evidence, and exports a Label Studio-compatible queue. It proves value through a benchmark against injected ground truth.”

## Claude Code phase prompt

```text
Implement Phase 10 only. Polish the README, architecture docs, demo script, benchmark report links, and resume bullets. Do not add new core product features. Ensure quickstart instructions work from a clean checkout. Run make test and make benchmark. Provide the Phase 10 Completion Report and stop.
```

---

# Testing strategy summary

## Test categories

### Unit tests

Test pure functions:

- box geometry
- matching
- QA detectors
- rarity scoring
- ranking
- diversity selection
- export formatting
- metric calculations

### API tests

Test endpoints:

- import
- browse dataset
- run QA
- run ranking
- run agents
- export
- download

### Frontend tests

Test components:

- scenario queue
- clip inspector
- overlays
- agent panel
- export page
- benchmark page

### E2E tests

Test full workflow:

1. Open app.
2. Import fixture dataset.
3. Open scenario queue.
4. Run QA.
5. Open high-priority scene.
6. Run ranking.
7. Run agents.
8. Export tasks.

### Benchmark tests

Test product value:

- label defect detection precision/recall
- rare scenario coverage
- top-K priority quality
- export evidence completeness

---

# MVP demo data design

The deterministic fixture dataset should include scene archetypes like:

1. Daytime highway car-following scene
2. Night cyclist intersection scene
3. Rainy pedestrian crosswalk scene
4. Urban delivery truck occlusion scene
5. Duplicate low-value straight-road scene
6. Construction-like cone/barrier scene
7. Stopped vehicle lead-braking scene
8. Scooter or cyclist near ego path scene
9. Parking-lot low-speed scene
10. Busy intersection with multiple agents

Each scene should have simple placeholder images and structured labels/predictions. The images do not need to look photorealistic in the MVP. The value is in the metadata, label QA, ranking, and workflow.

---

# Final user experience

The finished MVP should feel like this:

1. User opens AVLabelOps.
2. User imports demo AV dataset.
3. User clicks `Run Label QA`.
4. Queue updates with suspicious scenes.
5. User opens a high-priority cyclist scene.
6. Clip inspector shows labels, predictions, and highlighted mismatch.
7. Agent Debate Panel explains:
   - model predicted cyclist
   - human label is missing
   - cyclist appears near crosswalk
   - this rare combination is underrepresented
   - recommended action is QA/relabel
8. User runs active-learning ranking with 30% budget.
9. System selects highest-value scenes.
10. User exports Label Studio JSON.
11. Benchmark page shows the system caught injected defects and beat random selection.

That is the core product.

---

# Final resume-ready project statement

After the MVP is complete and benchmarked, the project can be described as:

```text
AVLabelOps — Active Learning + Label QA Platform for Autonomous Vehicle Datasets
Built a full-stack AV data triage workbench that imports driving scenes, detects suspicious labels, mines rare safety scenarios, ranks scenes for annotation under a fixed budget, explains recommendations through structured multi-agent outputs, and exports Label Studio-compatible relabel queues. Evaluated on deterministic AV fixtures with injected annotation defects using precision/recall, top-K priority quality, rare-scenario coverage, and export evidence-completeness benchmarks.
```

Replace the final sentence with real metrics once Phase 8 is complete.

---

# Future extensions after MVP

Only consider these after the MVP is complete:

1. Real nuScenes-mini import with actual images and labels.
2. YOLO/RT-DETR model predictions over camera frames.
3. 3D box and lidar BEV visualization.
4. Weights & Biases experiment tracking.
5. BentoML serving for ranker/model scoring.
6. Label Studio import/export round trip.
7. Human reviewer feedback loop.
8. Active-learning experiment that trains a small detector on selected vs random scenes.
9. CARLA/OpenSCENARIO export for rare regression scenarios.
10. Multi-tenant auth and production deployment.

Do not add these until the core MVP is stable, tested, documented, and demo-ready.
