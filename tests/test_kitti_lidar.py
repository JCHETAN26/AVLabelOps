"""
Unit tests for KITTI velodyne point-in-box counting — pure geometry, NO download.
Guards the transform-free box test used to compute num_lidar_pts (the risky part; the
velodyne->cam matrix is validated empirically by "near cars have hundreds of points").

Run:  cd AVLabelOps && spike/.venv/bin/python tests/test_kitti_lidar.py
"""
from __future__ import annotations
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelops.kitti_lidar import count_in_boxes

# Box in rect-cam coords: loc = bottom-center (y down), dims (h, w, l), rotation_y.
BOX = ((0.0, 1.6, 10.0), (1.6, 1.6, 4.0), 0.0)   # h=1.6 w=1.6 l=4.0, axis-aligned


def test_axis_aligned_inside_and_outside():
    pts = np.array([
        [0.0, 0.8, 10.0],    # dead center-ish            -> inside
        [1.9, 0.8, 10.0],    # |local_x|=1.9 <= l/2=2      -> inside
        [0.0, 0.8, 10.7],    # |local_z|=0.7 <= w/2=0.8    -> inside
        [0.0, 0.8, 11.0],    # |local_z|=1.0 > 0.8         -> outside (width)
        [2.5, 0.8, 10.0],    # |local_x|=2.5 > 2           -> outside (length)
        [0.0, 2.0, 10.0],    # below the bottom (dy=+0.4)  -> outside
        [0.0, -0.2, 10.0],   # above the top (dy=-1.8<-h)  -> outside
    ])
    assert count_in_boxes(pts, [BOX])[0] == 3


def test_rotation_swaps_length_and_width_axes():
    box = ((0.0, 1.6, 10.0), (1.6, 1.6, 4.0), np.pi / 2)   # length now along cam-Z
    inside = np.array([[0.0, 0.8, 11.9]])   # 1.9 m down-range: within rotated length (<=2)
    outside = np.array([[1.0, 0.8, 10.0]])  # 1.0 m lateral: exceeds rotated width (0.8)
    assert count_in_boxes(inside, [box])[0] == 1
    assert count_in_boxes(outside, [box])[0] == 0


def test_empty_box_reports_zero():
    far = np.array([[100.0, 0.0, 100.0]])
    assert count_in_boxes(far, [BOX])[0] == 0


def test_multiple_boxes_independent_counts():
    b2 = ((10.0, 1.6, 10.0), (1.6, 1.6, 4.0), 0.0)   # shifted +10m in x
    pts = np.array([[0.0, 0.8, 10.0], [10.0, 0.8, 10.0], [10.5, 0.8, 10.0]])
    assert count_in_boxes(pts, [BOX, b2]) == [1, 2]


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
