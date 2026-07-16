"""
Unit tests for the KITTI adapter's ego-motion compensation — synthetic fixtures written to
a temp dir, NO KITTI download (CI-friendly, matches the locked test strategy).

The core invariant, tested by round-trip: a world-static object must read as STATIONARY
after ego-compensation (so the teleport detector stays quiet) even while its raw
camera-frame coordinates move as the ego drives. We back-compute the camera-frame label
coords from a fixed global point through the same transform chain the adapter inverts, so
the test validates the full cam_rect -> velo -> imu -> global chain end to end.

Run:  cd AVLabelOps && spike/.venv/bin/python tests/test_kitti_adapter.py
"""
from __future__ import annotations
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelops.kitti import _cam_to_imu, _oxts_poses, _parse_calib, load_kitti

# A realistic KITTI-style calib (seq 0000 values), space-separated (no-colon branch).
CALIB = (
    "P2: 721.5377 0 609.5593 44.85728 0 721.5377 172.854 0.2163791 0 0 1 0.002745884\n"
    "R_rect 0.9999239 0.00983776 -0.007445048 -0.009869795 0.9999421 -0.004278459 "
    "0.007402527 0.004351614 0.9999631\n"
    "Tr_velo_cam 0.007533745 -0.9999714 -0.000616602 -0.004069766 0.01480249 0.0007280733 "
    "-0.9998902 -0.07631618 0.9998621 0.00752379 0.01480755 -0.2717806\n"
    "Tr_imu_velo 0.9999976 0.0007553071 -0.002035826 -0.8086759 -0.0007854027 0.9998898 "
    "-0.01482298 0.3195559 0.002024406 0.01482454 0.9998881 -0.7997231\n"
)
# Two oxts frames: ego moves ~forward with a small heading change (nonzero motion + rotation).
OXTS = (
    "49.011212804408 8.4228850417969 112.83492279053 0.02 0.001 -1.2219 "
    + "0 " * 24 + "\n"
    "49.011250 8.4229100 112.840 0.02 0.002 -1.2100 "
    + "0 " * 24 + "\n"
)


def _write_fixture(root):
    base = os.path.join(root, "training")
    for sub in ("label_02", "calib", "oxts"):
        os.makedirs(os.path.join(base, sub), exist_ok=True)
    with open(os.path.join(base, "calib", "0000.txt"), "w") as fh:
        fh.write(CALIB)
    with open(os.path.join(base, "oxts", "0000.txt"), "w") as fh:
        fh.write(OXTS)
    # Back-compute the camera-frame coords of ONE fixed global point at each frame.
    poses = _oxts_poses(os.path.join(base, "oxts", "0000.txt"))
    cam_to_imu = _cam_to_imu(_parse_calib(os.path.join(base, "calib", "0000.txt")))
    inv_chain = np.linalg.inv(cam_to_imu)
    G = np.array([12.0, 1.6, 25.0, 1.0])           # fixed point in the world
    lines = []
    for f, pose in enumerate(poses):
        cam = inv_chain @ np.linalg.inv(pose) @ G  # what the label would record in cam frame
        x, y, z = cam[:3]
        # frame track type trunc occ alpha  b0 b1 b2 b3  h w l  x y z  ry
        lines.append(f"{f} 0 Car 0 0 0 0 0 0 0 1.5 1.6 3.9 {x} {y} {z} 0\n")
    with open(os.path.join(base, "label_02", "0000.txt"), "w") as fh:
        fh.writelines(lines)


def test_first_pose_is_origin():
    with tempfile.TemporaryDirectory() as root:
        _write_fixture(root)
        poses = _oxts_poses(os.path.join(root, "training", "oxts", "0000.txt"))
        assert np.allclose(poses[0], np.eye(4), atol=1e-9)


def test_ego_compensation_makes_static_object_stationary():
    with tempfile.TemporaryDirectory() as root:
        _write_fixture(root)
        comp = load_kitti(root, compensate_ego=True)
        assert len(comp) == 2
        drift = np.linalg.norm(comp[0].center - comp[1].center)
        assert drift < 1e-6, f"compensated static object drifted {drift:.4f}m"


def test_raw_frame_object_appears_to_move():
    with tempfile.TemporaryDirectory() as root:
        _write_fixture(root)
        raw = load_kitti(root, compensate_ego=False)
        moved = np.linalg.norm(raw[0].center - raw[1].center)
        assert moved > 0.1, f"raw ego-frame coords should differ; moved {moved:.4f}m"


def test_size_field_order_is_wlh():
    with tempfile.TemporaryDirectory() as root:
        _write_fixture(root)
        a = load_kitti(root, compensate_ego=True)[0]
        # label dims were h=1.5 w=1.6 l=3.9 -> engine size (w, l, h) = (1.6, 3.9, 1.5)
        assert np.allclose(a.size, (1.6, 3.9, 1.5))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {fn.__name__}: {e or 'assertion failed'}")
        except Exception as e:
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
