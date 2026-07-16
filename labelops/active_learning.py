"""
Active-learning selection study — the ROI case for the engine.

A label-QA team can only review a fraction of a dataset. The question that decides whether
this engine is worth adopting: *if reviewers work in the order the engine ranks boxes, how
many of the real errors do they catch per unit of review effort — versus reviewing at
random, or by a cheap intrinsic-uncertainty heuristic?*

We measure it honestly with the injection methodology (known answer key): inject errors,
rank ALL boxes by each strategy, and trace the cumulative fraction of injected errors found
vs the fraction of boxes reviewed (a detection-lift / cumulative-gain curve). Averaged over
seeds for robustness.

Strategies:
  ours        : engine severity ranking (core tier before advisory, then by severity);
                unflagged boxes trail in random order.
  random      : shuffle (the diagonal lower bound).
  uncertainty : sort by num_lidar_pts ascending — a classic intrinsic "hard/uncertain box"
                proxy (sparse returns == occluded/distant == error-prone), no model needed.

On the deliberately-omitted baseline: FiftyOne Brain `mistakenness` (and detector
uncertainty) require model predictions, and this project already measured (Phase 1) that a
2D detector's recall is a confounding ceiling on nuScenes — the model path surfaces
confounds, not label errors. So the honest comparison uses an intrinsic uncertainty proxy,
consistent with the engine's model-free trust path.

Run:
  cd AVLabelOps && spike/.venv/bin/python -m labelops.active_learning --dataroot Dataset_AVLabel
"""
from __future__ import annotations

import argparse
import json
import os
import random

from labelops.benchmark import inject
from labelops.core import TIER_RANK, run_engine

BUDGETS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]


def _rank_ours(anns, rng):
    findings = run_engine(anns)
    # best finding (lowest tier rank, highest severity) per annotation
    best: dict[str, tuple] = {}
    for f in findings:
        k = (TIER_RANK.get(f.tier, 1), -f.severity)
        if f.annotation_id not in best or k < best[f.annotation_id]:
            best[f.annotation_id] = k
    flagged = sorted(best, key=lambda a: best[a])
    flagged_set = set(flagged)
    rest = [a.id for a in anns if a.id not in flagged_set]
    rng.shuffle(rest)
    return flagged + rest


def _rank_random(anns, rng):
    ids = [a.id for a in anns]
    rng.shuffle(ids)
    return ids


def _rank_uncertainty(anns, rng):
    # ascending point count; random tiebreak so ties don't bias by input order
    return [a.id for a in sorted(anns, key=lambda a: (a.num_lidar_pts, rng.random()))]


STRATEGIES = {"ours": _rank_ours, "random": _rank_random, "uncertainty": _rank_uncertainty}


def _discovery(order, error_ids, n_total):
    """For a ranked id list, return {budget: fraction_of_errors_found} and the fraction of
    boxes that must be reviewed to reach 100% of errors."""
    err = set(error_ids)
    E = len(err)
    found = 0
    curve = {}
    budget_idx = 0
    reach100 = None
    targets = [int(round(b * n_total)) for b in BUDGETS]
    for i, aid in enumerate(order, start=1):
        if aid in err:
            found += 1
            if found == E and reach100 is None:
                reach100 = i / n_total
        while budget_idx < len(targets) and i >= targets[budget_idx]:
            curve[BUDGETS[budget_idx]] = found / E if E else None
            budget_idx += 1
    while budget_idx < len(targets):     # fill any trailing budgets
        curve[BUDGETS[budget_idx]] = found / E if E else None
        budget_idx += 1
    return curve, reach100


def _auc(curve):
    """Trapezoidal area under the (fraction_reviewed, fraction_found) curve. 0.5≈random."""
    xs = [0.0] + BUDGETS
    ys = [0.0] + [curve[b] for b in BUDGETS]
    return round(sum((xs[i + 1] - xs[i]) * (ys[i + 1] + ys[i]) / 2 for i in range(len(xs) - 1)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="out/active_learning")
    args = ap.parse_args()

    from labelops.core import load_nuscenes
    print("Loading nuScenes ...")
    base = load_nuscenes(args.dataroot, args.version)
    print(f"{len(base)} annotations. Running {args.seeds} seeds x {len(STRATEGIES)} strategies ...")

    agg = {s: {"curve": {b: 0.0 for b in BUDGETS}, "reach100": [], "auc": []} for s in STRATEGIES}
    n_errors = []
    for seed in range(args.seeds):
        corrupted, key = inject(base, seed)
        n_total = len(corrupted)
        error_ids = list(key)
        n_errors.append(len(error_ids))
        for name, fn in STRATEGIES.items():
            rng = random.Random(1000 + seed)   # same tiebreak stream across strategies per seed
            order = fn(corrupted, rng)
            curve, reach100 = _discovery(order, error_ids, n_total)
            for b in BUDGETS:
                agg[name]["curve"][b] += (curve[b] or 0) / args.seeds
            agg[name]["reach100"].append(reach100)
            agg[name]["auc"].append(_auc(curve))

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    report = {
        "dataset": f"nuScenes {args.version}",
        "annotations": len(base),
        "seeds": args.seeds,
        "avg_injected_errors": round(sum(n_errors) / len(n_errors), 1),
        "budgets": BUDGETS,
        "strategies": {
            name: {
                "errors_found_fraction_by_budget": {str(b): round(agg[name]["curve"][b], 4) for b in BUDGETS},
                "mean_review_fraction_to_find_all": mean(agg[name]["reach100"]),
                "mean_auc": mean(agg[name]["auc"]),
            } for name in STRATEGIES
        },
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "study.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    # human-readable lift table
    print("\n=== Active-learning selection study (error-discovery lift) ===")
    print(f"{args.seeds} seeds, ~{report['avg_injected_errors']:.0f} injected errors among "
          f"{len(base)} boxes\n")
    hdr = "review→".ljust(14) + "".join(f"{int(b*100) if b>=0.01 else b*100:>7g}%" for b in BUDGETS)
    print(hdr)
    for name in ("random", "uncertainty", "ours"):
        row = name.ljust(14) + "".join(f"{agg[name]['curve'][b]*100:>7.0f}" for b in BUDGETS)
        print(row)
    print("\n(cells = % of injected errors found after reviewing that % of boxes)")
    for name in ("random", "uncertainty", "ours"):
        s = report["strategies"][name]
        print(f"  {name:12s} AUC={s['mean_auc']}  review {s['mean_review_fraction_to_find_all']*100:.2f}% to catch ALL errors"
              if s["mean_review_fraction_to_find_all"] else f"  {name:12s} AUC={s['mean_auc']}")
    print(f"\nWrote {args.out}/study.json")


if __name__ == "__main__":
    main()
