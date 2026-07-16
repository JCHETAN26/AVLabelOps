"""
Unit tests for the 3D->2D projection (the confound-prone step).

Runs in CI with NO nuScenes download: synthetic camera + known-geometry boxes,
so we can assert the projection math is correct and the conservative rejections
fire. This is the "mocked fixture in CI" half of the locked test strategy.

Run: .venv/bin/python -m pytest test_projection.py -v   (or plain python, see bottom)
"""

import numpy as np

from nuscenes_projection import box_3d_to_2d, project_corners, normalize_class

# Simple pinhole intrinsic: focal 1000px, principal point at image center (800x450).
IMG_W, IMG_H = 800, 450
K = np.array([[1000.0, 0.0, 400.0],
              [0.0, 1000.0, 225.0],
              [0.0, 0.0, 1.0]])


def _axis_aligned_box(cx, cy, cz, half=1.0):
    """8 corners of an axis-aligned cube centered at (cx,cy,cz) in camera frame."""
    offs = np.array([[dx, dy, dz]
                     for dx in (-half, half)
                     for dy in (-half, half)
                     for dz in (-half, half)]).T  # (3,8)
    return np.array([[cx], [cy], [cz]]) + offs


def test_centered_box_projects_to_image_center():
    corners = _axis_aligned_box(0.0, 0.0, 10.0, half=1.0)
    bbox = box_3d_to_2d(corners, K, IMG_W, IMG_H)
    assert bbox is not None
    x, y, w, h = bbox
    # Box centered on optical axis -> centered in image (~0.5, 0.5).
    assert abs((x + w / 2) - 0.5) < 0.02
    assert abs((y + h / 2) - 0.5) < 0.02
    assert 0 < w < 1 and 0 < h < 1


def test_box_behind_camera_is_rejected():
    corners = _axis_aligned_box(0.0, 0.0, -5.0, half=1.0)  # negative depth
    assert box_3d_to_2d(corners, K, IMG_W, IMG_H) is None


def test_box_straddling_image_plane_is_rejected():
    # Center just in front, but half the cube crosses z=0 -> unreliable projection.
    corners = _axis_aligned_box(0.0, 0.0, 0.5, half=1.0)
    assert box_3d_to_2d(corners, K, IMG_W, IMG_H) is None


def test_box_fully_off_frame_is_rejected():
    # Far to the right of the optical axis at modest depth -> projects off-image.
    corners = _axis_aligned_box(50.0, 0.0, 10.0, half=1.0)
    assert box_3d_to_2d(corners, K, IMG_W, IMG_H) is None


def test_farther_box_is_smaller():
    near = box_3d_to_2d(_axis_aligned_box(0, 0, 10, 1.0), K, IMG_W, IMG_H)
    far = box_3d_to_2d(_axis_aligned_box(0, 0, 30, 1.0), K, IMG_W, IMG_H)
    assert near is not None and far is not None
    assert near[2] * near[3] > far[2] * far[3]  # near area > far area


def test_project_corners_shape():
    corners = _axis_aligned_box(0, 0, 10, 1.0)
    pts = project_corners(corners, K)
    assert pts.shape == (2, 8)


def test_class_map():
    assert normalize_class("vehicle.car") == "car"
    assert normalize_class("human.pedestrian.adult") == "person"
    assert normalize_class("static.manmade.building") is None  # dropped


if __name__ == "__main__":
    # Lightweight runner so it works even without pytest installed.
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
