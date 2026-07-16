"""
Phase 3 — precompute the demo bundle the frontend reads (the frontend never runs the engine).

Runs the engine on nuScenes (with injected errors, so there are core findings to show),
then for the top-ranked findings emits:
  data.json                     dataset meta + scorecard + benchmark + ranked findings
  assets/<id>_cam.jpg           camera image with the (our-state) box drawn
  assets/<id>_pc.json           downsampled LiDAR points + boxes for the 3D viewer

Boxes are rendered from OUR annotation state (not nuScenes'), so injected errors — a
teleported box in its moved position, an oversized box — display correctly.

Run: cd AVLabelOps && spike/.venv/bin/python -m labelops.precompute --dataroot .../Dataset_AVLabel
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

from labelops.core import coarse_class, load_nuscenes, run_engine
from labelops.benchmark import inject, evaluate

CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]
EDGES = [(i, (i + 1) % 4) for i in range(4)] + \
        [(i + 4, (i + 1) % 4 + 4) for i in range(4)] + [(i, i + 4) for i in range(4)]


def _box(ann):
    from nuscenes.utils.data_classes import Box
    from pyquaternion import Quaternion
    return Box(list(ann.center), list(ann.size), Quaternion(ann.quat))


def _to_sensor(box, nusc, sd_token):
    from pyquaternion import Quaternion
    sd = nusc.get("sample_data", sd_token)
    ego = nusc.get("ego_pose", sd["ego_pose_token"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    b = box.copy()
    b.translate(-np.array(ego["translation"]))
    b.rotate(Quaternion(ego["rotation"]).inverse)
    b.translate(-np.array(cs["translation"]))
    b.rotate(Quaternion(cs["rotation"]).inverse)
    return b, cs


def _best_camera(nusc, ann, sample):
    """Return (cam, image_path, corners2d 2x8) for the camera that best shows the box."""
    from nuscenes.utils.geometry_utils import view_points
    box = _box(ann)
    for cam in CAMS:
        tok = sample["data"].get(cam)
        if not tok:
            continue
        sd = nusc.get("sample_data", tok)
        b, cs = _to_sensor(box, nusc, tok)
        if b.center[2] < 1.0:
            continue
        pts = view_points(b.corners(), np.array(cs["camera_intrinsic"]), normalize=True)[:2]
        cx, cy = pts[0].mean(), pts[1].mean()
        if 0 <= cx <= sd["width"] and 0 <= cy <= sd["height"]:
            return cam, nusc.get_sample_data_path(tok), pts
    return None


def _draw(image_path, corners2d, label, out_path, color=(255, 60, 60)):
    from PIL import Image, ImageDraw
    im = Image.open(image_path).convert("RGB")
    d = ImageDraw.Draw(im)
    for i, j in EDGES:
        d.line([tuple(corners2d[:, i]), tuple(corners2d[:, j])], fill=color, width=3)
    x, y = corners2d[0].min(), corners2d[1].min()
    d.rectangle([x, y - 16, x + 8 * len(label), y], fill=color)
    d.text((x + 2, y - 15), label, fill=(255, 255, 255))
    im.save(out_path, quality=85)


def _pointcloud(nusc, sample, frame_anns, flagged_id, max_points=6000):
    from nuscenes.utils.data_classes import LidarPointCloud
    tok = sample["data"]["LIDAR_TOP"]
    sd = nusc.get("sample_data", tok)
    pc = LidarPointCloud.from_file(os.path.join(nusc.dataroot, sd["filename"]))
    pts = pc.points[:3].T
    if len(pts) > max_points:
        idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts = pts[idx]
    boxes = []
    for a in frame_anns:
        b, _ = _to_sensor(_box(a), nusc, tok)
        boxes.append({"center": [round(float(x), 2) for x in b.center],
                      "wlh": [round(float(x), 2) for x in b.wlh],
                      "yaw": round(float(b.orientation.yaw_pitch_roll[0]), 3),
                      "label": coarse_class(a.category),
                      "flagged": a.id == flagged_id})
    return {"points": [[round(float(v), 2) for v in p] for p in pts], "boxes": boxes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-n", type=int, default=12)
    ap.add_argument("--out", default="out/precompute")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "assets"), exist_ok=True)
    print("Loading nuScenes ...")
    clean_anns, nusc = load_nuscenes(args.dataroot, args.version, return_handle=True)
    corrupted, key = inject(clean_anns, args.seed)
    findings = run_engine(corrupted)
    by_id = {a.id: a for a in corrupted}
    by_frame = defaultdict(list)
    for a in corrupted:
        by_frame[a.frame_id].append(a)

    # scorecard + benchmark
    clean_fa = run_engine(clean_anns)
    scorecard = {
        "annotations_scanned": len(corrupted),
        "findings_total": len(findings),
        "by_type": dict(Counter(f.type for f in findings)),
        "by_tier": dict(Counter(f.tier for f in findings)),
    }
    benchmark = evaluate(findings, key)
    benchmark["clean_false_alarm_rate_per_1k"] = round(1000 * len(clean_fa) / len(clean_anns), 2)

    # diversify the demo queue: interleave error types, core tier before advisory
    def diversify(fs):
        from collections import OrderedDict, deque
        buckets = OrderedDict()
        for f in fs:
            buckets.setdefault(f.type, deque()).append(f)
        out = []
        while any(buckets.values()):
            for dq in buckets.values():
                if dq:
                    out.append(dq.popleft())
        return out
    core = diversify([f for f in findings if f.tier == "core"])
    adv = diversify([f for f in findings if f.tier == "advisory"])
    selected = (core + adv)[: args.top_n]

    out_findings = []
    n_assets = 0
    for rank, f in enumerate(selected):
        ann = by_id.get(f.annotation_id)
        if ann is None:
            continue
        sample = nusc.get("sample", ann.frame_id)
        rec = {
            "id": f.annotation_id, "rank": rank + 1, "type": f.type, "signal": f.signal,
            "tier": f.tier, "severity": f.severity, "evidence": f.evidence,
            "suggested_action": f.suggested_action,
            "planted": f.annotation_id in key, "category": coarse_class(ann.category),
            "frame_id": ann.frame_id,
        }
        cam = _best_camera(nusc, ann, sample)
        if cam:
            cam_name, img_path, corners = cam
            out_img = os.path.join(args.out, "assets", f"{rank:02d}_cam.jpg")
            _draw(img_path, corners, f"{f.type}", out_img)
            rec["camera"] = {"name": cam_name, "image": f"assets/{rank:02d}_cam.jpg"}
            n_assets += 1
        pc = _pointcloud(nusc, sample, by_frame[ann.frame_id], f.annotation_id)
        pc_path = os.path.join(args.out, "assets", f"{rank:02d}_pc.json")
        with open(pc_path, "w") as fh:
            json.dump(pc, fh)
        rec["pointcloud"] = f"assets/{rank:02d}_pc.json"
        out_findings.append(rec)

    data = {
        "dataset": {"name": f"nuScenes {args.version}", "camera_frames": len(nusc.sample)},
        "scorecard": scorecard, "benchmark": benchmark, "findings": out_findings,
    }
    with open(os.path.join(args.out, "data.json"), "w") as fh:
        json.dump(data, fh, indent=2)
    print(f"Wrote {args.out}/data.json  ({len(out_findings)} findings, {n_assets} camera renders)")
    print(json.dumps({"scorecard": scorecard, "benchmark": benchmark}, indent=2))


if __name__ == "__main__":
    main()
