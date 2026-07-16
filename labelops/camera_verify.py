"""
Camera cross-check for the cross-modal (ghost) signal — the confound fix from Phase 0.

A 0-LiDAR-point box is only a ghost if it is *truly* empty. Some real objects (e.g. a
vehicle in the LiDAR near-field blind spot behind ego) legitimately get 0 points. To tell
them apart, we project the 3D box into the cameras and ask an off-the-shelf 2D detector:
"is there actually an object here?" If a camera confirms an object overlapping the box, the
ghost flag is a false alarm and we suppress it.

This is the one place ML enters the pipeline, and it is off-the-shelf (no training) and used
only to *reject* false positives — the trust-critical detection stays deterministic.
"""
from __future__ import annotations

import numpy as np

VEHICLE_PERSON = {"car", "truck", "bus", "motorcycle", "bicycle", "person"}


def _containment(a, b):
    """Intersection over the *smaller* box area — robust when a projected 3D box (often
    small/partial) sits inside a full-object detection, where IoU would be misleadingly low."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return inter / smaller if smaller > 0 else 0.0


CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]


class CameraVerifier:
    def __init__(self, nusc, weights="yolo11x.pt", conf=0.3):
        from ultralytics import YOLO
        self.nusc = nusc
        self.model = YOLO(weights)
        self.conf = conf
        self._cache: dict[str, list] = {}

    def _detect(self, path):
        if path not in self._cache:
            res = self.model(path, verbose=False)[0]
            dets = []
            for b in res.boxes:
                c = float(b.conf[0])
                cls = self.model.names[int(b.cls[0])]
                if c >= self.conf and cls in VEHICLE_PERSON:
                    dets.append((cls, c, b.xyxy[0].tolist()))
            self._cache[path] = dets
        return self._cache[path]

    def confirms_object(self, ann_token, thresh=0.5):
        """Return dict: does a camera confirm a real object overlapping this 3D box?"""
        from nuscenes.utils.geometry_utils import view_points, BoxVisibility
        ann = self.nusc.get("sample_annotation", ann_token)
        sample = self.nusc.get("sample", ann["sample_token"])
        for cam in CAMS:
            cam_tok = sample["data"].get(cam)
            if not cam_tok:
                continue
            path, boxes, K = self.nusc.get_sample_data(
                cam_tok, box_vis_level=BoxVisibility.ANY, selected_anntokens=[ann_token])
            if not boxes:
                continue
            pts = view_points(boxes[0].corners(), np.array(K), normalize=True)[:2]
            proj = [pts[0].min(), pts[1].min(), pts[0].max(), pts[1].max()]
            for cls, c, det in self._detect(path):
                if _containment(proj, det) > thresh:
                    return {"confirmed": True, "camera": cam, "yolo_class": cls,
                            "conf": round(c, 2)}
        return {"confirmed": False}

    def confirms_center(self, frame_id, center, size, yaw=0.0, thresh=0.5):
        """Same check for a *synthetic* box (not in nuScenes) — replicate the
        global->ego->camera transform, project, and test camera confirmation. Used to check
        that the cross-check does NOT suppress genuine (empty-space) injected ghosts."""
        from nuscenes.utils.data_classes import Box
        from nuscenes.utils.geometry_utils import view_points
        from pyquaternion import Quaternion
        sample = self.nusc.get("sample", frame_id)
        for cam in CAMS:
            tok = sample["data"].get(cam)
            if not tok:
                continue
            sd = self.nusc.get("sample_data", tok)
            ego = self.nusc.get("ego_pose", sd["ego_pose_token"])
            cs = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            box = Box(list(center), list(size), Quaternion(axis=[0, 0, 1], angle=yaw))
            box.translate(-np.array(ego["translation"]))
            box.rotate(Quaternion(ego["rotation"]).inverse)
            box.translate(-np.array(cs["translation"]))
            box.rotate(Quaternion(cs["rotation"]).inverse)
            if box.center[2] < 0.1:
                continue  # behind camera
            pts = view_points(box.corners(), np.array(cs["camera_intrinsic"]), normalize=True)[:2]
            proj = [pts[0].min(), pts[1].min(), pts[0].max(), pts[1].max()]
            W, H = sd["width"], sd["height"]
            if proj[2] < 0 or proj[0] > W or proj[3] < 0 or proj[1] > H:
                continue  # off-frame
            path = self.nusc.get_sample_data_path(tok)
            for cls, c, det in self._detect(path):
                if _containment(proj, det) > thresh:
                    return {"confirmed": True, "camera": cam, "yolo_class": cls, "conf": round(c, 2)}
        return {"confirmed": False}

    def confirms(self, ann):
        """Dispatch: real nuScenes annotation vs synthetic injected ghost."""
        if str(ann.id).startswith("ghost-"):
            return self.confirms_center(ann.frame_id, ann.center, ann.size)
        return self.confirms_object(ann.id)
