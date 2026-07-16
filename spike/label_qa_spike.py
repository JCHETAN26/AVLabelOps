"""
AVLabelOps — Week-1 Real-Data Spike (dataset-agnostic core)

Purpose (per design doc Open Question #1): does running an off-the-shelf detector
+ FiftyOne's eval/Brain primitives on a real dataset surface GENUINE label errors,
or just detector noise? This module is the RealDiscovery path from the locked
architecture, built dataset-agnostic so we validate mechanics on `quickstart`
first, then point the SAME code at nuScenes-mini.

It does NOT emit precision/recall — real data has no answer key. It emits a ranked
list of candidate findings for a human to verify.

Pipeline:
  dataset (GT + predictions)
    -> evaluate_detections (COCO IoU matching -> TP/FP/FN per sample)
    -> compute_mistakenness (Brain: likely label mistakes, possible missing/spurious)
    -> rank samples by mistakenness signals
    -> export top-N candidates (CSV + annotated images) for hand-verification
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, asdict
from pathlib import Path

import fiftyone as fo
import fiftyone.brain as fob


@dataclass
class Candidate:
    """One thing a human should look at and judge: real label error or detector noise?"""
    sample_id: str
    filepath: str
    rank_reason: str          # which signal flagged it
    mistakenness: float       # max GT-label mistakenness in the sample (0 if none)
    possible_missing: int     # GT the model thinks is missing (false negatives-ish)
    possible_spurious: int    # GT the model thinks shouldn't exist
    n_fp: int                 # eval false positives (high-conf pred, no matching GT)
    n_fn: int                 # eval false negatives (GT with no matching pred)


def run_label_qa(
    dataset: fo.Dataset,
    gt_field: str,
    pred_field: str,
    out_dir: str,
    top_n: int = 25,
    eval_key: str = "spike_eval",
) -> list[Candidate]:
    """Run the RealDiscovery pipeline. Returns ranked candidate findings."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1) COCO-style detection eval: IoU matching -> TP/FP/FN, tagged on each pred/GT.
    #    This is the FiftyOne primitive we deliberately REUSE (see locked architecture).
    print(f"[1/4] evaluate_detections(pred={pred_field}, gt={gt_field}) ...")
    dataset.evaluate_detections(
        pred_field,
        gt_field=gt_field,
        eval_key=eval_key,
        method="coco",
        compute_mAP=False,   # no answer key on real data; mAP here is detector-vs-GT only
    )

    # 2) Brain mistakenness: flags GT labels likely to be WRONG, plus sample-level
    #    possible_missing / possible_spurious. This is the "is this label bad?" signal.
    print(f"[2/4] compute_mistakenness ...")
    fob.compute_mistakenness(dataset, pred_field, label_field=gt_field)

    # 3) Rank. A sample is a candidate if ANY mistake signal fires.
    print(f"[3/4] ranking candidates ...")
    candidates: list[Candidate] = []
    for sample in dataset:
        mist = _max_mistakenness(sample, gt_field)
        pm = int(sample["possible_missing"] or 0) if sample.has_field("possible_missing") else 0
        ps = int(sample["possible_spurious"] or 0) if sample.has_field("possible_spurious") else 0
        n_fp = int(sample[f"{eval_key}_fp"] or 0) if sample.has_field(f"{eval_key}_fp") else 0
        n_fn = int(sample[f"{eval_key}_fn"] or 0) if sample.has_field(f"{eval_key}_fn") else 0

        reasons = []
        if mist >= 0.5:
            reasons.append(f"high_mistakenness={mist:.2f}")
        if pm > 0:
            reasons.append(f"possible_missing={pm}")
        if ps > 0:
            reasons.append(f"possible_spurious={ps}")
        if not reasons:
            continue

        candidates.append(Candidate(
            sample_id=sample.id,
            filepath=sample.filepath,
            rank_reason=",".join(reasons),
            mistakenness=round(mist, 4),
            possible_missing=pm,
            possible_spurious=ps,
            n_fp=n_fp,
            n_fn=n_fn,
        ))

    # Sort: mistakenness first, then missing, then spurious.
    candidates.sort(key=lambda c: (c.mistakenness, c.possible_missing, c.possible_spurious), reverse=True)
    candidates = candidates[:top_n]

    # 4) Export for hand-verification.
    print(f"[4/4] exporting {len(candidates)} candidates to {out} ...")
    _write_csv(candidates, out / "candidates.csv")

    # THE WEDGE GUARD (locked architecture failure-mode): explicitly handle 0 findings.
    if not candidates:
        print("\n*** ZERO candidate findings. ***")
        print("The mistake signals did not fire. Before concluding the wedge fails, check:")
        print("  - Are predictions actually populated and reasonably good? (detector mAP)")
        print("  - Is the GT field the right one?")
        print("  - Try lowering the mistakenness threshold or a stronger detector.")
    else:
        print(f"\n{len(candidates)} candidates to hand-verify. Top 5:")
        for c in candidates[:5]:
            print(f"  - {Path(c.filepath).name}: {c.rank_reason}")
        print("\nNEXT: open these in the FiftyOne App and judge each:")
        print("  REAL label error, or just detector noise? That answer = go/no-go on the wedge.")

    return candidates


def _max_mistakenness(sample: fo.Sample, gt_field: str) -> float:
    """Highest per-label mistakenness among GT detections in a sample (0 if none)."""
    field = sample[gt_field]
    if field is None or not getattr(field, "detections", None):
        return 0.0
    vals = [d.mistakenness for d in field.detections if getattr(d, "mistakenness", None) is not None]
    return max(vals) if vals else 0.0


def _write_csv(candidates: list[Candidate], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(Candidate.__annotations__.keys()))
        writer.writeheader()
        for c in candidates:
            writer.writerow(asdict(c))
