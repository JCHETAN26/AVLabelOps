"""
SyntheticEval for the 3D intrinsic engine (Schubert WACV24 methodology): inject known
errors into clean nuScenes labels, run the engine, measure recall per error type and
the false-alarm rate on the clean (uncorrupted) data.

This is the honest PROOF that the detectors work — a real number — separate from any
claim of finding errors in the wild (which clean data can't support). Not a demo crutch:
injecting-and-measuring is the accepted way to validate a label-error detector.

Run:
  cd AVLabelOps && spike/.venv/bin/python -m labelops.benchmark --dataroot /path/to/nuscenes
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random

import numpy as np

from labelops.core import (Annotation, build_tracks, coarse_class, run_engine)

INJECT_CLASSES = ["car", "truck", "bus", "pedestrian", "bicycle"]


def inject(anns, seed, n_ghost=40, p_flicker=0.03, p_teleport=0.03, p_size=0.03):
    """Corrupt a deep copy; return (corrupted_anns, answer_key: ann_id -> error_type)."""
    rng = random.Random(seed)
    out = [copy.deepcopy(a) for a in anns]
    key: dict[str, str] = {}
    tracks = build_tracks(out)

    for _, track in tracks.items():
        if len(track) < 2:
            continue
        r = rng.random()
        if r < p_flicker:
            t = rng.choice(track)
            t.category = rng.choice([c for c in INJECT_CLASSES if c not in t.category])
            t.corrupt_type = "flicker"
            key[t.id] = "flicker"
        elif r < p_flicker + p_teleport:
            t = rng.choice(track[1:])
            jump = np.array([rng.uniform(30, 50) * rng.choice([-1, 1]),
                             rng.uniform(30, 50) * rng.choice([-1, 1]), 0.0])
            t.center = t.center + jump
            t.corrupt_type = "teleport"
            key[t.id] = "teleport"
        elif r < p_flicker + p_teleport + p_size:
            t = rng.choice(track)
            t.size = tuple(x * rng.uniform(2.5, 4.0) for x in t.size)
            t.corrupt_type = "size"
            key[t.id] = "size"

    # ghost boxes: fake annotations in *empty* open space (0 points), isolated single-frame
    # tracks. Placed >6m from any real box (a realistic spurious annotation error is in empty
    # space, not overlapping a real object).
    from collections import defaultdict
    frames = list({a.frame_id for a in out})
    ego = {a.frame_id: a.ego_center for a in out}
    fts = {a.frame_id: a.timestamp for a in out}
    centers = defaultdict(list)
    for a in anns:
        centers[a.frame_id].append(a.center)
    for i in range(n_ghost):
        fid = rng.choice(frames)
        c = None
        for _ in range(30):
            ang, d = rng.uniform(0, 2 * np.pi), rng.uniform(8, 35)
            cand = ego[fid] + np.array([d * np.cos(ang), d * np.sin(ang), 0.0])
            if all(np.linalg.norm(cand - rc) > 6.0 for rc in centers[fid]):
                c = cand
                break
        if c is None:
            continue
        gid = f"ghost-{i}"
        out.append(Annotation(gid, fid, gid, "vehicle.car", c, (1.9, 4.5, 1.6),
                              0, 0, ego[fid], fts[fid], corrupt_type="ghost"))
        key[gid] = "ghost"
    return out, key


def evaluate(findings, key) -> dict:
    flagged = {f.annotation_id for f in findings}
    types = ["ghost", "flicker", "teleport", "size"]
    inj = {t: [aid for aid, tt in key.items() if tt == t] for t in types}
    recall = {t: (round(sum(a in flagged for a in ids) / len(ids), 3) if ids else None)
              for t, ids in inj.items()}
    tp = sum(1 for f in findings if f.annotation_id in key)
    return {
        "n_findings": len(findings),
        "n_injected": {t: len(ids) for t, ids in inj.items()},
        "recall_by_type": recall,
        "precision_vs_injected": round(tp / len(findings), 3) if findings else None,
    }


def camera_check(findings, corrupted, key, nusc, weights):
    """Apply the camera cross-check to cross_modal findings and measure its effect on
    both specificity (must keep genuine ghosts) and false alarms (should suppress real objects)."""
    from labelops.camera_verify import CameraVerifier
    by_id = {a.id: a for a in corrupted}
    verifier = CameraVerifier(nusc, weights=weights)

    ghost_kept = ghost_suppressed = 0        # injected ghosts (empty space) — want KEPT
    realfa_kept = realfa_suppressed = 0      # cross_modal findings on real anns — want SUPPRESSED
    for f in findings:
        if f.signal != "cross_modal":
            continue
        ann = by_id.get(f.annotation_id)
        if ann is None:
            continue
        confirmed = verifier.confirms(ann)["confirmed"]
        if key.get(f.annotation_id) == "ghost":
            ghost_suppressed += confirmed
            ghost_kept += not confirmed
        else:
            realfa_suppressed += confirmed
            realfa_kept += not confirmed
    n_ghost = ghost_kept + ghost_suppressed
    return {
        "injected_ghosts_flagged": n_ghost,
        "ghost_recall_after_camera_check": round(ghost_kept / n_ghost, 3) if n_ghost else None,
        "ghosts_wrongly_suppressed": ghost_suppressed,
        "real_object_false_alarms_before": realfa_kept + realfa_suppressed,
        "real_object_false_alarms_after": realfa_kept,
        "false_alarms_suppressed": realfa_suppressed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--camera-check", action="store_true", help="run the camera cross-check pass")
    ap.add_argument("--weights", default="yolo11x.pt")
    ap.add_argument("--out", default="out/benchmark")
    args = ap.parse_args()

    from labelops.core import load_nuscenes
    print("Loading nuScenes ...")
    anns, nusc = load_nuscenes(args.dataroot, args.version, return_handle=True)
    print(f"{len(anns)} annotations.")

    # 1) false-alarm rate on CLEAN data (all findings here are false positives).
    clean = run_engine(anns)
    clean_by_signal = {}
    for f in clean:
        clean_by_signal[f.signal] = clean_by_signal.get(f.signal, 0) + 1

    # 2) inject known errors, run, measure recall + precision.
    corrupted, key = inject(anns, args.seed)
    findings = run_engine(corrupted)
    metrics = evaluate(findings, key)

    report = {
        "clean_false_alarms": {"total": len(clean), "by_signal": clean_by_signal,
                               "rate_per_1k_boxes": round(1000 * len(clean) / len(anns), 2)},
        "injection_benchmark": metrics,
    }
    if args.camera_check:
        print("Running camera cross-check (specificity validation) ...")
        report["camera_cross_check"] = camera_check(findings, corrupted, key, nusc, args.weights)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print("\n=== LabelOps engine benchmark ===")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {args.out}/metrics.json")


if __name__ == "__main__":
    main()
