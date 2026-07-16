"""
Phase 0 visual verification of the cross-modal (ghost-box) signal.
Renders the nearest 'isolated' 0-LiDAR-point annotations (0 points across the WHOLE
instance track) in camera + LiDAR BEV, so we can judge by eye: genuine spurious label,
or a real object that's simply always occluded/distant in this clip?
"""
from __future__ import annotations
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")


def ann_category(nusc, a):
    if a.get("category_name"):
        return a["category_name"]
    inst = nusc.get("instance", a["instance_token"])
    return nusc.get("category", inst["category_token"])["name"]


def ego_distance(nusc, a):
    s = nusc.get("sample", a["sample_token"])
    sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
    ego = nusc.get("ego_pose", sd["ego_pose_token"])
    return float(np.linalg.norm(np.array(a["translation"]) - np.array(ego["translation"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="out/phase0_ghosts")
    args = ap.parse_args()

    from nuscenes.nuscenes import NuScenes
    from collections import defaultdict
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    os.makedirs(args.out, exist_ok=True)

    tracks = defaultdict(list)
    for a in nusc.sample_annotation:
        tracks[a["instance_token"]].append(a)

    # isolated 0-pt candidates: 0 lidar+radar pts across the whole instance track
    cands = []
    for a in nusc.sample_annotation:
        if a["num_lidar_pts"] == 0 and a["num_radar_pts"] == 0:
            track = tracks[a["instance_token"]]
            if all(t["num_lidar_pts"] == 0 for t in track):
                cands.append((ego_distance(nusc, a), a))
    cands.sort(key=lambda x: x[0])
    # dedupe to one (nearest) annotation per instance for diversity
    seen, uniq = set(), []
    for dist, a in cands:
        if a["instance_token"] in seen:
            continue
        seen.add(a["instance_token"])
        uniq.append((dist, a))
    cands = uniq
    print(f"{len(cands)} distinct isolated 0-pt instances; rendering nearest {args.n}.")

    for i, (dist, a) in enumerate(cands[: args.n]):
        cat = ann_category(nusc, a)
        track = tracks[a["instance_token"]]
        outp = os.path.join(args.out, f"ghost{i:02d}_{cat.split('.')[-1]}_{dist:.0f}m.png")
        try:
            nusc.render_annotation(a["token"], margin=15, out_path=outp)
            print(f"[{i}] {cat:24s} dist={dist:5.1f}m  track_len={len(track):2d}  -> {outp}")
        except Exception as e:
            print(f"[{i}] {cat:24s} dist={dist:5.1f}m  RENDER FAILED: {e}")


if __name__ == "__main__":
    main()
