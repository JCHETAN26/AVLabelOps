"""
KITTI velodyne -> per-box LiDAR point counts, so the cross_modal (ghost) detector can run
on KITTI too.

KITTI labels ship no point counts, which is why the first KITTI pass scoped ghost detection
out. Here we compute them the same way nuScenes stores `num_lidar_pts`: load the velodyne
scan, transform it into the rectified-camera frame, and count returns inside each 3D box.

This unlocks the one signal that public per-instance labeling does NOT structurally preclude
— a box with zero LiDAR returns where the sensor should see something is a candidate *ghost*,
i.e. a genuinely findable natural label error (class-flicker/size-jump can't occur in
per-track-constant GT; an empty box can).

Only sequences whose velodyne scans are present on disk are scanned; the rest keep the
"unknown-but-present" sentinel and are skipped by cross_modal. Velodyne for a subset is
pulled via HTTP range requests (see the download step) — the full archive is ~37 GB.
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

from labelops.kitti import _homog, _parse_calib


def velo_to_cam(calib) -> np.ndarray:
    """4x4: velodyne point -> rectified-camera point (R_rect @ Tr_velo_cam)."""
    return _homog(calib["R_rect"], 3, 3) @ _homog(calib["Tr_velo_cam"], 3, 4)


def load_velo(path: str) -> np.ndarray:
    """Nx3 xyz from a KITTI velodyne .bin (float32 x,y,z,reflectance)."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]


def count_in_boxes(velo_cam: np.ndarray, boxes) -> list[int]:
    """Count points inside each KITTI 3D box.

    velo_cam : Nx3 points in the rectified-camera frame.
    boxes    : list of (loc(x,y,z), (h,w,l), rotation_y).
    KITTI box geometry: `loc` is the bottom-center in cam coords (y points down), the box
    is rotated by rotation_y about the camera Y axis; local extents are x∈[-l/2,l/2],
    y∈[-h,0] (0=bottom), z∈[-w/2,w/2]. We test in the box-local frame (local = R^T·(p-loc)).
    """
    counts = []
    for loc, (h, w, l), ry in boxes:
        d = velo_cam - np.asarray(loc)
        r2 = (l / 2 + 0.3) ** 2 + (w / 2 + 0.3) ** 2 + (h + 0.3) ** 2   # coarse sphere prefilter
        near = (d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2) <= r2
        dd = d[near]
        if dd.shape[0] == 0:
            counts.append(0)
            continue
        c, s = np.cos(ry), np.sin(ry)
        lx = c * dd[:, 0] - s * dd[:, 2]
        lz = s * dd[:, 0] + c * dd[:, 2]
        ly = dd[:, 1]
        inside = (np.abs(lx) <= l / 2) & (np.abs(lz) <= w / 2) & (ly >= -h) & (ly <= 0)
        counts.append(int(inside.sum()))
    return counts


def _parse_boxes(label_path: str):
    """seq label file -> {frame: [(ann_id, loc, (h,w,l), ry)]} (skips DontCare / crowd)."""
    seq = os.path.splitext(os.path.basename(label_path))[0]
    frames = defaultdict(list)
    for ln in open(label_path):
        p = ln.split()
        if not p or p[2] == "DontCare":
            continue
        tid = int(p[1])
        if tid < 0:
            continue
        frame = int(p[0])
        h, w, l = float(p[10]), float(p[11]), float(p[12])
        loc = (float(p[13]), float(p[14]), float(p[15]))
        ry = float(p[16])
        frames[frame].append((f"{seq}:{frame}:{tid}", loc, (h, w, l), ry))
    return seq, frames


def fill_lidar_counts(anns, dataroot: str = "Dataset_KITTI", split: str = "training") -> dict:
    """Set num_lidar_pts on annotations whose sequence has velodyne on disk. Returns a summary
    (sequences scanned, boxes filled, how many landed with 0 returns)."""
    base = os.path.join(dataroot, split)
    velo_root = os.path.join(base, "velodyne")
    if not os.path.isdir(velo_root):
        return {"sequences": [], "filled": 0, "zero": 0}
    by_id = {a.id: a for a in anns}
    seqs = sorted(d for d in os.listdir(velo_root) if os.path.isdir(os.path.join(velo_root, d)))
    filled = zero = 0
    for seq in seqs:
        calib = _parse_calib(os.path.join(base, "calib", f"{seq}.txt"))
        V2C = velo_to_cam(calib)
        _, frames = _parse_boxes(os.path.join(base, "label_02", f"{seq}.txt"))
        for frame, boxes in frames.items():
            vp = os.path.join(velo_root, seq, f"{frame:06d}.bin")
            if not os.path.exists(vp):
                continue
            velo = load_velo(vp)
            hom = np.c_[velo, np.ones(len(velo))]
            velo_cam = (V2C @ hom.T).T[:, :3]
            cnts = count_in_boxes(velo_cam, [(b[1], b[2], b[3]) for b in boxes])
            for (aid, *_), cnt in zip(boxes, cnts):
                a = by_id.get(aid)
                if a is not None:
                    a.num_lidar_pts = cnt
                    filled += 1
                    zero += (cnt == 0)
    return {"sequences": seqs, "filled": filled, "zero": zero}


if __name__ == "__main__":
    from labelops.kitti import load_kitti
    anns = load_kitti("Dataset_KITTI", compensate_ego=True)
    summary = fill_lidar_counts(anns)
    print("fill summary:", summary)
    scanned = [a for a in anns if a.num_lidar_pts != 1]
    if scanned:
        pts = np.array([a.num_lidar_pts for a in scanned])
        print(f"scanned boxes: {len(scanned)}  median pts={int(np.median(pts))}  "
              f"0-pt boxes={int((pts == 0).sum())}")
