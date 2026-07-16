"""
Demonstrate the camera cross-check on the clean-data cross_modal false alarms.
On clean nuScenes every cross_modal finding is a FALSE alarm (a real object with 0 LiDAR
points). A good cross-check should confirm most of them as real objects and suppress them.

Run: cd AVLabelOps && spike/.venv/bin/python -m labelops.verify_crossmodal \
        --dataroot .../Dataset_AVLabel --weights spike/yolo11x.pt
"""
from __future__ import annotations
import argparse

from labelops.core import load_nuscenes, build_tracks, detect_cross_modal
from labelops.camera_verify import CameraVerifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--weights", default="yolo11x.pt")
    args = ap.parse_args()

    anns, nusc = load_nuscenes(args.dataroot, args.version, return_handle=True)
    findings = detect_cross_modal(anns, build_tracks(anns))
    print(f"cross_modal findings on clean data (all false alarms): {len(findings)}")

    verifier = CameraVerifier(nusc, weights=args.weights)
    suppressed = kept = 0
    examples = []
    for f in findings:
        v = verifier.confirms_object(f.annotation_id)
        if v["confirmed"]:
            suppressed += 1
            if len(examples) < 6:
                examples.append((v["camera"], v["yolo_class"], v["conf"]))
        else:
            kept += 1

    print(f"\ncamera cross-check:")
    print(f"  suppressed (camera confirmed a real object): {suppressed}")
    print(f"  kept (no camera confirmation -> genuine ghost candidate): {kept}")
    print(f"  false-alarm reduction: {len(findings)} -> {kept} "
          f"({100*suppressed/len(findings):.0f}% removed)")
    print("  sample suppressions (real objects a camera saw):")
    for cam, cls, c in examples:
        print(f"     {cam:16s} yolo={cls} @ {c}")


if __name__ == "__main__":
    main()
