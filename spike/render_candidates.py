"""
Render GT (red, projected 3D) vs detector preds (green) overlays for the top
candidate frames, so a human (or Claude) can eyeball whether flagged
discrepancies are REAL label errors or just detector-miss / projection noise.

Usage:
  .venv/bin/python render_candidates.py --dataroot /path --csv out/nuscenes_x/candidates.csv --n 6
"""
from __future__ import annotations
import argparse, csv, os
import numpy as np
from PIL import Image, ImageDraw

from nuscenes_projection import box_3d_to_2d, normalize_class
from run_nuscenes import KEEP_CLASSES


def build_basename_to_camtoken(nusc, cam):
    m = {}
    for s in nusc.sample:
        tok = s["data"].get(cam)
        if tok is None:
            continue
        sd = nusc.get("sample_data", tok)
        m[os.path.basename(sd["filename"])] = tok
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--cam", default="CAM_FRONT")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--weights", default="yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="out/render")
    args = ap.parse_args()

    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import BoxVisibility
    from ultralytics import YOLO

    os.makedirs(args.out, exist_ok=True)
    rows = list(csv.DictReader(open(args.csv)))[: args.n]
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    b2t = build_basename_to_camtoken(nusc, args.cam)
    model = YOLO(args.weights)
    names = model.names

    for i, r in enumerate(rows):
        fp = r["filepath"]
        base = os.path.basename(fp)
        tok = b2t.get(base)
        if tok is None:
            print(f"skip {base}: no cam token"); continue
        img_path, boxes, K = nusc.get_sample_data(tok, box_vis_level=BoxVisibility.ANY)
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)

        # GT (red)
        n_gt = 0
        for box in boxes:
            cls = normalize_class(box.name)
            if cls is None or cls not in KEEP_CLASSES:
                continue
            bb = box_3d_to_2d(box.corners(), K, W, H)
            if bb is None:
                continue
            x, y, w, h = bb
            d.rectangle([x*W, y*H, (x+w)*W, (y+h)*H], outline=(255, 40, 40), width=3)
            d.text((x*W+2, y*H+2), f"GT:{cls}", fill=(255, 40, 40))
            n_gt += 1

        # preds (green)
        res = model(img_path, verbose=False)[0]
        n_pr = 0
        for b in res.boxes:
            c = float(b.conf[0])
            if c < args.conf:
                continue
            cls = names[int(b.cls[0])]
            if cls not in KEEP_CLASSES:
                continue
            cx, cy, w, h = b.xywhn[0].tolist()
            x, y = cx - w/2, cy - h/2
            d.rectangle([x*W, y*H, (x+w)*W, (y+h)*H], outline=(40, 220, 40), width=2)
            d.text((x*W+2, (y+h)*H-12), f"{cls}:{c:.2f}", fill=(40, 220, 40))
            n_pr += 1

        rr = r.get("rank_reason", "")
        outp = os.path.join(args.out, f"cand{i:02d}_{base}.png")
        im.save(outp)
        print(f"[{i}] {base}  GT(red)={n_gt} pred(green)={n_pr}  {rr}")
        print(f"     -> {outp}")


if __name__ == "__main__":
    main()
