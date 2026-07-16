"""
Phase 0 — de-risk the core. Diagnostic pass: measure the YIELD of each candidate
label-QA signal on nuScenes-mini BEFORE building detectors, so we don't trust a
signal that's structurally moot or drowned in confounds.

Signals characterized:
  1. Cross-modal (ghost box): annotations with 0 LiDAR points -- but confound-aware,
     because the literature reports ~15.6% of nuScenes boxes legitimately have 0 points
     (occlusion / range). We break the 0-point boxes down by ego-distance and by whether
     the SAME instance has points in adjacent frames (occlusion signature).
  2. Temporal: does category or box-size actually VARY within an instance track? (nuScenes
     assigns these per-instance, so flicker/size-jump may be impossible by construction.)
     Plus inter-frame speed to catch position teleports.
  3. Geometric: box dimensions vs per-class norms (implausible sizes).

Run: .venv/bin/python phase0_explore.py --dataroot /path/to/nuscenes
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np


def ann_category(nusc, ann):
    if ann.get("category_name"):
        return ann["category_name"]
    inst = nusc.get("instance", ann["instance_token"])
    return nusc.get("category", inst["category_token"])["name"]


def ego_distance(nusc, ann):
    sample = nusc.get("sample", ann["sample_token"])
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    ego = nusc.get("ego_pose", sd["ego_pose_token"])
    return float(np.linalg.norm(np.array(ann["translation"]) - np.array(ego["translation"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    args = ap.parse_args()

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)

    anns = nusc.sample_annotation
    print(f"Loaded {len(nusc.sample)} samples, {len(anns)} annotations, "
          f"{len(nusc.instance)} instances.\n")

    # ---- build per-instance tracks (time-ordered) ----
    tracks = defaultdict(list)
    ts = {s["token"]: s["timestamp"] for s in nusc.sample}
    for a in anns:
        tracks[a["instance_token"]].append(a)
    for k in tracks:
        tracks[k].sort(key=lambda a: ts[a["sample_token"]])

    # ---- 1. Cross-modal: 0-point boxes, confound-aware ----
    n_zero = n_zero_both = 0
    zero_dists = []
    zero_isolated = 0  # 0 points AND every frame of the instance has 0 points
    zero_occluded = 0  # 0 points here but the instance has >0 points elsewhere
    for a in anns:
        if a["num_lidar_pts"] == 0:
            n_zero += 1
            if a["num_radar_pts"] == 0:
                n_zero_both += 1
            zero_dists.append(ego_distance(nusc, a))
            track = tracks[a["instance_token"]]
            if all(t["num_lidar_pts"] == 0 for t in track):
                zero_isolated += 1
            else:
                zero_occluded += 1

    print("== [1] CROSS-MODAL (ghost box) ==")
    print(f"  0 LiDAR pts:        {n_zero}/{len(anns)} ({100*n_zero/len(anns):.1f}%)  "
          f"[lit. reports ~15.6%]")
    print(f"  0 lidar AND radar:  {n_zero_both}")
    if zero_dists:
        zd = np.array(zero_dists)
        print(f"  ego-dist of 0-pt boxes: median {np.median(zd):.1f}m  "
              f"p10 {np.percentile(zd,10):.1f}m  p90 {np.percentile(zd,90):.1f}m")
        near = int((zd < 25).sum())
        print(f"  0-pt boxes within 25m (suspicious, not a range excuse): {near}")
    print(f"  0-pt & whole track 0-pt (isolated ghost candidate): {zero_isolated}")
    print(f"  0-pt but instance has pts elsewhere (occlusion, legit): {zero_occluded}")

    # ---- 2. Temporal: is flicker/size-jump even possible? + position speed ----
    cat_varies = size_varies = 0
    speeds = []
    teleports = []
    for inst_tok, track in tracks.items():
        cats = {ann_category(nusc, t) for t in track}
        if len(cats) > 1:
            cat_varies += 1
        sizes = np.array([t["size"] for t in track])
        if sizes.std(axis=0).max() > 0.05:  # >5cm variation within instance
            size_varies += 1
        for p, q in zip(track, track[1:]):
            dt = (ts[q["sample_token"]] - ts[p["sample_token"]]) / 1e6
            if dt <= 0:
                continue
            v = np.linalg.norm(np.array(q["translation"]) - np.array(p["translation"])) / dt
            speeds.append(v)
            if v > 35:  # >126 km/h -> implausible in these urban scenes
                teleports.append((inst_tok, ann_category(nusc, q), v))

    print("\n== [2] TEMPORAL ==")
    print(f"  instances whose CATEGORY varies across track: {cat_varies}  "
          f"(0 => flicker impossible by construction)")
    print(f"  instances whose SIZE varies >5cm across track: {size_varies}  "
          f"(0 => size-jump impossible by construction)")
    if speeds:
        sp = np.array(speeds)
        print(f"  inter-frame speed: median {np.median(sp):.1f} p99 {np.percentile(sp,99):.1f} "
              f"max {sp.max():.1f} m/s")
    print(f"  position teleports (>35 m/s): {len(teleports)}")
    for t in teleports[:8]:
        print(f"     {t[1]:22s} {t[2]:.1f} m/s  inst {t[0][:8]}")

    # ---- 3. Geometric: size vs per-class plausible ranges ----
    # (w, l, h) plausible maxima per coarse class; conservative.
    LIMITS = {  # class-substring: (max_w, max_l, max_h)
        "car": (3.0, 6.5, 2.5), "truck": (3.5, 13.0, 4.5), "bus": (3.5, 15.0, 4.5),
        "pedestrian": (1.3, 1.3, 2.3), "bicycle": (1.0, 2.5, 2.0), "motorcycle": (1.3, 3.0, 2.0),
    }
    geom = []
    for a in anns:
        cat = ann_category(nusc, a)
        w, l, h = a["size"]
        for key, (mw, ml, mh) in LIMITS.items():
            if key in cat:
                if w > mw or l > ml or h > mh or min(w, l, h) < 0.1:
                    geom.append((cat, (round(w,1), round(l,1), round(h,1)), (mw, ml, mh)))
                break

    print("\n== [3] GEOMETRIC (implausible size) ==")
    print(f"  boxes exceeding per-class size limits: {len(geom)}")
    for g in geom[:10]:
        print(f"     {g[0]:22s} size(w,l,h)={g[1]}  limit={g[2]}")

    print("\n== SUMMARY (which signals have teeth on nuScenes) ==")
    print(f"  cross-modal ghost candidates (0-pt, <25m, isolated): see [1]")
    print(f"  temporal flicker/size: {'MOOT (per-instance)' if cat_varies==0 and size_varies==0 else 'possible'}")
    print(f"  temporal teleport: {len(teleports)} candidates")
    print(f"  geometric: {len(geom)} candidates")


if __name__ == "__main__":
    main()
