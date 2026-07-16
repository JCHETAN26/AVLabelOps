"""
Cross-dataset generalization benchmark: run the SAME engine + the SAME injection
methodology on KITTI Tracking, an independent dataset (different sensor rig, different
classes: Tram / Cyclist / Van), and show the core-tier results hold.

Three claims, all measured here:
  (A) Ego-motion confound + fix — raw KITTI camera-frame coords make the teleport detector
      false-fire on every object the ego drives past; oxts ego-motion compensation removes it.
  (B) The core tier (temporal + geometric) generalizes — recall on injected errors and the
      clean false-alarm rate match what we measured on nuScenes, on a dataset the engine was
      never tuned against.
  (C) Cross_modal (ghost) also runs on KITTI once we compute LiDAR point counts from the
      velodyne scans (labelops.kitti_lidar). We measure injected-ghost recall AND scan clean
      KITTI for real ghost/empty-box candidates — the one error type per-instance GT can have.
      Only sequences whose velodyne is present on disk are scanned (subset, ~37 GB full).

Run:
  cd AVLabelOps && spike/.venv/bin/python -m labelops.benchmark_kitti --dataroot Dataset_KITTI
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from labelops.benchmark import evaluate, inject
from labelops.core import run_engine
from labelops.kitti import load_kitti
from labelops.kitti_lidar import fill_lidar_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="Dataset_KITTI")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="out/benchmark_kitti")
    args = ap.parse_args()

    # (A) ego-motion confound: clean CORE-tier false alarms with vs without compensation.
    #     (computed before velodyne point counts exist, so cross_modal is inert here.)
    raw = load_kitti(args.dataroot, compensate_ego=False)
    comp = load_kitti(args.dataroot, compensate_ego=True)
    n = len(comp)
    raw_clean = run_engine(raw)
    comp_clean = run_engine(comp)
    ego = {
        "annotations": n,
        "raw_ego_frame": {"clean_false_alarms": len(raw_clean),
                          "by_type": dict(Counter(f.type for f in raw_clean))},
        "ego_compensated": {"clean_false_alarms": len(comp_clean),
                            "by_type": dict(Counter(f.type for f in comp_clean))},
        "false_alarms_removed_by_compensation": len(raw_clean) - len(comp_clean),
    }

    # (C) compute LiDAR point counts from velodyne (subset on disk) -> enable cross_modal.
    fill = fill_lidar_counts(comp, args.dataroot)
    clean_after = run_engine(comp)
    ghost_cand = [f for f in clean_after if f.signal == "cross_modal"]
    cross_modal = {
        "velodyne_sequences_scanned": fill["sequences"],
        "boxes_scanned": fill["filled"],
        "boxes_with_zero_return": fill["zero"],
        "real_ghost_candidates_on_clean_data": len(ghost_cand),
        "candidates": [{"id": f.annotation_id, "frame": f.frame_id, "severity": f.severity,
                        "evidence": f.evidence} for f in ghost_cand[:12]],
    }

    # (B) injection benchmark on ego-compensated coords, NOW WITH ghosts (cross_modal live).
    corrupted, key = inject(comp, args.seed, n_ghost=40)
    findings = run_engine(corrupted)
    metrics = evaluate(findings, key)

    report = {
        "dataset": "KITTI Tracking (training, 21 sequences)",
        "ego_motion_confound": ego,
        "cross_modal_on_kitti": cross_modal,
        "clean_core_false_alarm_rate_per_1k_boxes": round(1000 * len(comp_clean) / n, 3),
        "injection_benchmark": metrics,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print("\n=== LabelOps cross-dataset benchmark (KITTI) ===")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {args.out}/metrics.json")


if __name__ == "__main__":
    main()
