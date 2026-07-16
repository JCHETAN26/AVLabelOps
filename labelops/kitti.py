"""
KITTI Tracking adapter — a SECOND, independent substrate for the engine, used to show
the core detectors generalize beyond nuScenes (different sensor rig, different classes:
Tram / Cyclist / Van, different scenes).

Two things this adapter gets right that a naive port would not:

  1) KITTI 3D `location` is in the *moving ego camera frame*, not a global frame. Feeding
     that straight into the teleport detector makes every object the ego drives past look
     like it teleports (measured: 240 false alarms, e.g. 5 static trams all reading ~32 m/s
     at once because the *ego* is moving). We compensate ego motion using the GPS/IMU
     (`oxts`) pose + calibration chain (cam_rect -> velo -> imu -> global) so a static
     object stays put in the global frame. `compensate_ego=False` reproduces the raw
     confound for the before/after story.

  2) KITTI labels ship no LiDAR point counts, so the cross_modal (ghost) signal is out of
     scope here — the cross-dataset claim is deliberately scoped to the CORE tier
     (temporal + geometric), which is the tier we promote as high-precision.

Data layout (Dataset_KITTI/training): label_02/SEQ.txt, calib/SEQ.txt, oxts/SEQ.txt.
"""
from __future__ import annotations

import glob
import math
import os

import numpy as np

from labelops.core import Annotation

# KITTI tracking label columns.
# frame track type truncated occluded alpha  bbox(l t r b)  h w l  x y z  rotation_y
_DIM = slice(10, 13)   # h, w, l
_LOC = slice(13, 16)   # x, y, z (camera-rectified coords, metres)


def _parse_calib(path: str) -> dict[str, np.ndarray]:
    out = {}
    for ln in open(path):
        ln = ln.strip()
        if not ln or ":" not in ln and " " not in ln:
            continue
        key, _, rest = ln.partition(" ") if ":" not in ln else ln.partition(":")
        key = key.strip().rstrip(":")
        try:
            vals = np.array([float(x) for x in rest.split()])
        except ValueError:
            continue
        out[key] = vals
    return out


def _homog(mat_flat: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Turn a flat 3x4 or 3x3 calib row into a 4x4 homogeneous transform."""
    m = np.eye(4)
    M = mat_flat.reshape(rows, cols)
    m[:rows, :cols] = M
    return m


def _cam_to_imu(calib: dict) -> np.ndarray:
    """4x4 transform taking a rectified-camera point to the IMU/GPS frame."""
    Tr_velo_cam = _homog(calib["Tr_velo_cam"], 3, 4)   # velo -> cam
    R_rect = _homog(calib["R_rect"], 3, 3)             # cam -> rect-cam
    Tr_imu_velo = _homog(calib["Tr_imu_velo"], 3, 4)   # imu -> velo
    cam_to_velo = np.linalg.inv(R_rect @ Tr_velo_cam)  # rect-cam -> velo
    velo_to_imu = np.linalg.inv(Tr_imu_velo)           # velo -> imu
    return velo_to_imu @ cam_to_velo


def _oxts_poses(path: str, scale: float | None = None) -> list[np.ndarray]:
    """Global 4x4 poses (IMU-in-world) per frame, first frame as origin.
    Standard KITTI Mercator conversion (raw devkit convertOxtsToPose)."""
    er = 6378137.0  # earth radius (m)
    poses, origin_inv = [], None
    rows = [ln.split() for ln in open(path) if ln.strip()]
    if scale is None and rows:
        scale = math.cos(float(rows[0][0]) * math.pi / 180.0)
    for r in rows:
        lat, lon, alt = float(r[0]), float(r[1]), float(r[2])
        roll, pitch, yaw = float(r[3]), float(r[4]), float(r[5])
        mx = scale * lon * math.pi * er / 180.0
        my = scale * er * math.log(math.tan((90.0 + lat) * math.pi / 360.0))
        t = np.array([mx, my, alt])
        Rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)],
                       [0, math.sin(roll), math.cos(roll)]])
        Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0],
                       [-math.sin(pitch), 0, math.cos(pitch)]])
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                       [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        pose = np.eye(4)
        pose[:3, :3] = Rz @ Ry @ Rx
        pose[:3, 3] = t
        if origin_inv is None:
            origin_inv = np.linalg.inv(pose)
        poses.append(origin_inv @ pose)
    return poses


def load_kitti(dataroot: str, split: str = "training",
               compensate_ego: bool = True, sequences: list[str] | None = None
               ) -> list[Annotation]:
    """Parse KITTI tracking labels into engine Annotations.

    compensate_ego=True  -> object centers in a global frame (ego motion removed); this is
                            what the teleport detector needs.
    compensate_ego=False -> raw camera-frame centers (reproduces the ego-motion confound).
    """
    base = os.path.join(dataroot, split)
    label_dir = os.path.join(base, "label_02")
    anns: list[Annotation] = []
    files = sorted(glob.glob(os.path.join(label_dir, "*.txt")))
    for lf in files:
        seq = os.path.splitext(os.path.basename(lf))[0]
        if sequences and seq not in sequences:
            continue
        calib = _parse_calib(os.path.join(base, "calib", f"{seq}.txt"))
        cam_to_imu = _cam_to_imu(calib) if compensate_ego else None
        poses = _oxts_poses(os.path.join(base, "oxts", f"{seq}.txt")) if compensate_ego else None
        for ln in open(lf):
            p = ln.split()
            if not p or p[2] == "DontCare":
                continue
            tid = int(p[1])
            if tid < 0:                     # unlabeled / crowd region
                continue
            frame = int(p[0])
            typ = p[2].lower()
            h, w, l = (float(x) for x in p[_DIM])
            x, y, z = (float(v) for v in p[_LOC])
            if compensate_ego:
                if frame >= len(poses):     # oxts shorter than labels: skip tail
                    continue
                world = poses[frame] @ cam_to_imu @ np.array([x, y, z, 1.0])
                center = world[:3]
                ego = poses[frame][:3, 3]
            else:
                center = np.array([x, y, z])
                ego = np.array([0.0, 0.0, 0.0])   # ego at camera origin
            anns.append(Annotation(
                id=f"{seq}:{frame}:{tid}", frame_id=f"{seq}:{frame}",
                instance_id=f"{seq}:{tid}", category=typ,
                center=center, size=(w, l, h),   # engine size = (w, l, h); KITTI dims = h,w,l
                num_lidar_pts=1, num_radar_pts=0,  # unknown-but-present sentinel (no ghost claim on KITTI)
                ego_center=ego, timestamp=frame * 0.1))  # KITTI tracking is 10 Hz
    return anns


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="Dataset_KITTI")
    args = ap.parse_args()
    for comp in (False, True):
        a = load_kitti(args.dataroot, compensate_ego=comp)
        cats = {}
        for x in a:
            cats[x.category] = cats.get(x.category, 0) + 1
        print(f"compensate_ego={comp}: {len(a)} anns, classes={cats}")
