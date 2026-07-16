"""
RealDiscovery on nuScenes-mini (camera QA via 3D->2D projected GT vs a 2D detector).

Requires (both are your steps — data is auth-gated, model weights are a big download):
  1. nuScenes-mini downloaded + extracted locally (from nuscenes.org, ~4GB).
  2. ultralytics installed:  uv pip install --python .venv/bin/python ultralytics

Run:
  .venv/bin/python run_nuscenes.py --dataroot /path/to/nuscenes --version v1.0-mini

Then open the FiftyOne App on the flagged samples and answer the go/no-go question:
  is each flagged discrepancy a REAL label error, or just detector noise / a
  projection artifact? That judgment is the wedge decision.
"""

from __future__ import annotations

import argparse
import os
import sys

import fiftyone as fo
from PIL import Image

from nuscenes_projection import box_3d_to_2d, normalize_class
from label_qa_spike import run_label_qa

# Normalized classes we compare on (both GT and preds are filtered to these).
KEEP_CLASSES = {"car", "truck", "bus", "person", "bicycle", "motorcycle"}


def build_gt_dataset(dataroot: str, version: str, cam: str) -> fo.Dataset:
    """Load nuScenes samples for one camera; project 3D GT boxes to 2D."""
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import BoxVisibility

    if not os.path.isdir(dataroot):
        raise SystemExit(f"ERROR: dataroot not found: {dataroot}\n"
                         f"Download nuScenes-mini from nuscenes.org and pass its path.")

    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    ds = fo.Dataset(name=f"nuscenes-{version}-{cam}", overwrite=True)
    ds.persistent = False

    samples = []
    kept_boxes = 0
    for sample in nusc.sample:
        cam_token = sample["data"].get(cam)
        if cam_token is None:
            continue
        # get_sample_data returns boxes already in the CAMERA frame + intrinsic K.
        img_path, boxes, K = nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        dets = []
        for box in boxes:
            cls = normalize_class(box.name)
            if cls is None or cls not in KEEP_CLASSES:
                continue
            bbox = box_3d_to_2d(box.corners(), K, img_w, img_h)  # (3,8) camera-frame corners
            if bbox is None:
                continue
            dets.append(fo.Detection(label=cls, bounding_box=list(bbox)))
            kept_boxes += 1

        fs = fo.Sample(filepath=img_path)
        fs["ground_truth"] = fo.Detections(detections=dets)
        samples.append(fs)

    ds.add_samples(samples)
    print(f"Loaded {len(ds)} {cam} frames, {kept_boxes} projected GT boxes "
          f"(classes: {sorted(KEEP_CLASSES)}).")
    if kept_boxes == 0:
        raise SystemExit("ERROR: 0 GT boxes survived projection. Check dataroot/version/camera.")
    return ds


def add_yolo_predictions(ds: fo.Dataset, conf: float, weights: str) -> None:
    """Run a 2D detector on each frame; store conf-filtered predictions."""
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ERROR: ultralytics not installed.\n"
                         "  uv pip install --python .venv/bin/python ultralytics")

    model = YOLO(weights)
    names = model.names  # index -> coco class name
    n_pred = 0
    for sample in ds:
        result = model(sample.filepath, verbose=False)[0]
        dets = []
        for box in result.boxes:
            c = float(box.conf[0])
            if c < conf:
                continue
            cls = names[int(box.cls[0])]
            if cls not in KEEP_CLASSES:
                continue
            # ultralytics xywhn = normalized center-x, center-y, w, h -> convert to top-left.
            cx, cy, w, h = box.xywhn[0].tolist()
            dets.append(fo.Detection(
                label=cls,
                bounding_box=[cx - w / 2, cy - h / 2, w, h],
                confidence=c,
            ))
            n_pred += 1
        sample["predictions"] = fo.Detections(detections=dets)
        sample.save()
    print(f"Added {n_pred} predictions (conf >= {conf}, filtered to KEEP_CLASSES).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True, help="path to nuScenes-mini root")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--cam", default="CAM_FRONT")
    ap.add_argument("--conf", type=float, default=0.3, help="prediction confidence floor")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--top-n", type=int, default=25)
    ap.add_argument("--out", default="out/nuscenes")
    ap.add_argument("--app", action="store_true", help="launch FiftyOne App on candidates")
    args = ap.parse_args()

    ds = build_gt_dataset(args.dataroot, args.version, args.cam)
    add_yolo_predictions(ds, args.conf, args.weights)

    candidates = run_label_qa(ds, "ground_truth", "predictions", args.out, top_n=args.top_n)

    if args.app and candidates:
        ids = [c.sample_id for c in candidates]
        view = ds.select(ids)
        print("\nLaunching FiftyOne App on the candidate view. Ctrl-C to exit.")
        session = fo.launch_app(view=view)
        session.wait()


if __name__ == "__main__":
    main()
