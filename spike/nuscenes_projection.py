"""
3D -> 2D box projection for nuScenes camera QA.

The confound (flagged in review, accepted by builder): nuScenes GT is 3D LiDAR
boxes. To compare against a 2D image detector we project them to the camera plane.
The projection itself can produce loose/wrong 2D boxes that are NOT label errors.
So this module is deliberately CONSERVATIVE about what counts as a valid GT box,
and it is a pure function so the geometry is unit-tested without the 4GB download.

Coordinate convention: corners_3d are in the CAMERA frame (as returned by
nuScenes `get_sample_data`), shape (3, 8). K is the 3x3 camera intrinsic.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def project_corners(corners_3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project (3,8) camera-frame corners to (2,8) pixel coords via intrinsic K."""
    assert corners_3d.shape == (3, 8), f"expected (3,8), got {corners_3d.shape}"
    pts = K @ corners_3d               # (3,8)
    pts = pts[:2] / pts[2:3]           # perspective divide -> pixel coords
    return pts


def box_3d_to_2d(
    corners_3d: np.ndarray,
    K: np.ndarray,
    img_w: int,
    img_h: int,
    min_depth: float = 0.1,
    min_area_frac: float = 1e-4,
) -> Optional[tuple[float, float, float, float]]:
    """
    Convert a 3D camera-frame box to a 2D FiftyOne bbox [x, y, w, h] normalized to
    [0,1], or None if the box should NOT be trusted as GT.

    Conservative rejections (to avoid projection artifacts masquerading as labels):
      - any corner behind the camera (depth <= min_depth)  -> reject
      - projected box falls entirely outside the image      -> reject
      - degenerate/tiny box after clipping                  -> reject
    """
    depths = corners_3d[2]
    if np.any(depths <= min_depth):
        return None  # box straddles/behind the image plane; projection unreliable

    pts = project_corners(corners_3d, K)          # (2,8)
    xmin, ymin = pts[0].min(), pts[1].min()
    xmax, ymax = pts[0].max(), pts[1].max()

    # Fully outside the frame?
    if xmax < 0 or ymax < 0 or xmin > img_w or ymin > img_h:
        return None

    # Clip to image.
    xmin = max(0.0, xmin); ymin = max(0.0, ymin)
    xmax = min(float(img_w), xmax); ymax = min(float(img_h), ymax)

    w = xmax - xmin
    h = ymax - ymin
    if w <= 0 or h <= 0 or (w * h) < (min_area_frac * img_w * img_h):
        return None

    # FiftyOne format: normalized [top-left-x, top-left-y, width, height].
    return (xmin / img_w, ymin / img_h, w / img_w, h / img_h)


# nuScenes category -> normalized class (matches COCO-ish names YOLO predicts).
NUSCENES_CLASS_MAP = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.rigid": "bus",
    "vehicle.bus.bendy": "bus",
    "vehicle.trailer": "truck",
    "vehicle.construction": "truck",
    "vehicle.emergency.police": "car",
    "vehicle.emergency.ambulance": "truck",
    "human.pedestrian.adult": "person",
    "human.pedestrian.child": "person",
    "human.pedestrian.construction_worker": "person",
    "human.pedestrian.police_officer": "person",
    "vehicle.bicycle": "bicycle",
    "vehicle.motorcycle": "motorcycle",
}


def normalize_class(nuscenes_category: str) -> Optional[str]:
    """Map a nuScenes category name to a normalized class, or None to drop it."""
    return NUSCENES_CLASS_MAP.get(nuscenes_category)
