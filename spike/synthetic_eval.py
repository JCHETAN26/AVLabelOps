"""
SyntheticEval — the MEASURABLE path (has an answer key, unlike RealDiscovery).

We take clean nuScenes GT, inject known corruptions (drop / class-swap / shift /
spurious-add), then run the SAME detector+mistakenness QA pipeline and measure how
well its suspicion score (FiftyOne `mistakenness`) recovers the injected errors.

Because the answer key is known, this yields real numbers:
  - ROC-AUC: does the QA score separate corrupted GT boxes from clean ones?
  - recall@K: of the top-K most-suspicious boxes, how many are truly corrupted?
  - per-type recall, and drop-recall via `possible_missing`.

This is the honest counterpart to the negative real-discovery result: real data has
no answer key, so we measure the method on synthetic data where we control the truth.

Run:
  .venv/bin/python synthetic_eval.py --dataroot /path/to/nuscenes --weights yolo11x.pt
"""
from __future__ import annotations

import argparse
import json
import os
import random

import fiftyone as fo
import fiftyone.brain as fob

from run_nuscenes import build_gt_dataset, add_yolo_predictions, KEEP_CLASSES

CLASSES = sorted(KEEP_CLASSES)
BOX_PRESENT = {"swap", "shift", "spurious"}  # corruptions that leave a GT box to score


def _iou(a, b):
    """IoU of two FiftyOne bboxes [x, y, w, h] (normalized)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def corrupt(ds: fo.Dataset, seed: int, p_drop: float, p_swap: float,
            p_shift: float, p_spurious: float) -> dict:
    """Inject corruptions in place; return the answer key."""
    rng = random.Random(seed)
    dropped = []  # (sample_id, bbox) for drop-recall scoring
    counts = {"clean": 0, "drop": 0, "swap": 0, "shift": 0, "spurious": 0}

    for sample in ds:
        new_dets = []
        for d in sample["ground_truth"].detections:
            r = rng.random()
            if r < p_drop:
                dropped.append((sample.id, list(d.bounding_box)))
                counts["drop"] += 1
                continue
            if r < p_drop + p_swap:
                d.label = rng.choice([c for c in CLASSES if c != d.label])
                d["corrupt_type"] = "swap"
                counts["swap"] += 1
            elif r < p_drop + p_swap + p_shift:
                x, y, w, h = d.bounding_box
                dx = rng.uniform(0.5, 1.0) * w * rng.choice([-1, 1])
                dy = rng.uniform(0.3, 0.6) * h * rng.choice([-1, 1])
                d.bounding_box = [min(max(0.0, x + dx), 1 - w),
                                  min(max(0.0, y + dy), 1 - h), w, h]
                d["corrupt_type"] = "shift"
                counts["shift"] += 1
            else:
                d["corrupt_type"] = "clean"
                counts["clean"] += 1
            new_dets.append(d)

        if new_dets and rng.random() < p_spurious:
            w, h = rng.uniform(0.04, 0.12), rng.uniform(0.06, 0.15)
            fake = fo.Detection(
                label=rng.choice(CLASSES),
                bounding_box=[rng.uniform(0, 1 - w), rng.uniform(0.3, 1 - h), w, h],
            )
            fake["corrupt_type"] = "spurious"
            new_dets.append(fake)
            counts["spurious"] += 1

        sample["ground_truth"] = fo.Detections(detections=new_dets)
        sample.save()

    try:
        ds.add_dynamic_sample_fields()
    except Exception:
        pass
    print(f"Injected corruptions: {counts}")
    return {"dropped": dropped, "counts": counts}


def roc_auc(scores, labels) -> float:
    """Rank-based ROC-AUC (Mann-Whitney U), tie-safe. labels in {0,1}."""
    n = len(scores)
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and scores[order[j]] == scores[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    n_pos = sum(labels)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    sum_pos = sum(r for r, l in zip(ranks, labels) if l == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _flag(d, name):
    return bool(d[name]) if d.has_field(name) and d[name] is not None else False


def _detection_precision_recall(pos_flagged, n_pos, n_flagged_total, n_pos_flagged):
    """recall = flagged positives / positives; precision = flagged positives / all flagged."""
    recall = round(pos_flagged / n_pos, 3) if n_pos else float("nan")
    precision = round(n_pos_flagged / n_flagged_total, 3) if n_flagged_total else float("nan")
    return precision, recall


def score(ds: fo.Dataset, answer: dict, out_dir: str, min_area: float) -> dict:
    """Score each corruption with the signal designed to catch it, and report on the
    full population AND on the 'reliable regime' (boxes with area >= min_area, where
    the detector actually has recall) to separate METHOD skill from DETECTOR blind spots.
      - swap  (wrong class, box present)     -> `mistakenness`         (AUC vs clean)
      - spurious / shift (box where nothing is) -> `possible_spurious`  (recall / FPR)
      - drop  (annotation removed, object remains) -> unmatched preds (`seval`=='fp')
    """
    gt = []      # (mistakenness, possible_spurious, corrupt_type, area)
    fp_preds = {}  # sample_id -> [bbox] of unmatched (false-positive) predictions
    for sample in ds:
        for d in sample["ground_truth"].detections:
            ct = d["corrupt_type"] if d.has_field("corrupt_type") else "clean"
            m = d["mistakenness"] if d.has_field("mistakenness") else 0.0
            x, y, w, h = d.bounding_box
            gt.append((0.0 if m is None else float(m), _flag(d, "possible_spurious"), ct, w * h))
        preds = sample["predictions"].detections if sample.has_field("predictions") else []
        fp_preds[sample.id] = [p.bounding_box for p in preds
                               if (p["seval"] if p.has_field("seval") else None) == "fp"]

    def regime(pop, big_only):
        return [g for g in pop if (not big_only or g[3] >= min_area)]

    def swap_block(big_only):
        clean = regime([g for g in gt if g[2] == "clean"], big_only)
        swap = regime([g for g in gt if g[2] == "swap"], big_only)
        pool = clean + swap
        auc = roc_auc([g[0] for g in pool], [1 if g[2] == "swap" else 0 for g in pool])
        # possible_spurious used as a binary GT-error detector; clean = false positives
        clean_fpr = round(sum(1 for g in clean if g[1]) / len(clean), 3) if clean else float("nan")
        return {"n_clean": len(clean), "n_swap": len(swap),
                "swap_roc_auc_via_mistakenness": round(auc, 4),
                "clean_false_positive_rate_possible_spurious": clean_fpr}

    def type_recall(t):
        s = [g for g in gt if g[2] == t]
        return round(sum(1 for g in s if g[1]) / len(s), 3) if s else float("nan"), len(s)

    spur_r, n_spur = type_recall("spurious")
    shift_r, n_shift = type_recall("shift")

    # drop detection: a removed annotation shows up as an unmatched (fp) prediction there
    drop_hit = sum(1 for sid, dbox in answer["dropped"]
                   if any(_iou(dbox, pb) > 0.3 for pb in fp_preds.get(sid, [])))
    n_drop = len(answer["dropped"])
    n_fp_total = sum(len(v) for v in fp_preds.values())

    metrics = {
        "n_gt_boxes": len(gt),
        "min_area_reliable_regime": min_area,
        "swap_and_clean_FPR": {
            "full_population": swap_block(False),
            "reliable_regime": swap_block(True),
            "note": "clean_FPR should fall sharply in the reliable regime if the "
                    "detector (not the method) was the bottleneck.",
        },
        "spurious_detection": {"signal": "possible_spurious", "n": n_spur, "recall": spur_r},
        "shift_detection": {"signal": "possible_spurious", "n": n_shift, "recall": shift_r},
        "drop_detection": {
            "signal": "unmatched_prediction(seval=fp)", "n_dropped": n_drop,
            "recall": round(drop_hit / n_drop, 3) if n_drop else float("nan"),
            "n_unmatched_preds_total": n_fp_total,
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--cam", default="CAM_FRONT")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p-drop", type=float, default=0.08)
    ap.add_argument("--p-swap", type=float, default=0.08)
    ap.add_argument("--p-shift", type=float, default=0.08)
    ap.add_argument("--p-spurious", type=float, default=0.20)
    ap.add_argument("--min-area", type=float, default=0.01,
                    help="reliable-regime box-area floor (frac of image); detector has recall here")
    ap.add_argument("--out", default="out/synthetic")
    args = ap.parse_args()

    ds = build_gt_dataset(args.dataroot, args.version, args.cam)
    answer = corrupt(ds, args.seed, args.p_drop, args.p_swap, args.p_shift, args.p_spurious)
    add_yolo_predictions(ds, args.conf, args.weights)

    print("Evaluating + computing mistakenness on corrupted GT ...")
    ds.evaluate_detections("predictions", gt_field="ground_truth",
                           eval_key="seval", method="coco", compute_mAP=False)
    fob.compute_mistakenness(ds, "predictions", label_field="ground_truth")

    m = score(ds, answer, args.out, args.min_area)
    print("\n=== SyntheticEval metrics ===")
    print(json.dumps(m, indent=2))
    print(f"\nWrote {args.out}/metrics.json")


if __name__ == "__main__":
    main()
