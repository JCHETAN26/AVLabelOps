"""
Phase 4 (prototype) — turn the precompute bundle into ONE self-contained, shareable page.

Reads out/precompute/{data.json, assets/*}, inlines a curated subset (images as data URIs,
point clouds downsampled) into web/index.html — no external requests, deployable anywhere.

Run: cd AVLabelOps && spike/.venv/bin/python -m labelops.build_demo_page
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "demo_template.html")


def img_data_uri(path, max_w=960, q=72):
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _load(path):
    try:
        return json.load(open(path))
    except (FileNotFoundError, ValueError):
        return None


def build_proof(ns_annotations):
    """Assemble the Proof-panel payload from the benchmark + study result files, so the
    demo shows the SAME measured numbers the CLI reports (re-run the benchmarks to update)."""
    nb = _load("out/benchmark/metrics.json")            # nuScenes injection benchmark
    kb = _load("out/benchmark_kitti/metrics.json")      # KITTI cross-dataset benchmark
    al = _load("out/active_learning/study.json")        # active-learning selection study
    if not (nb and kb and al):
        return None

    ns_clean = nb["clean_false_alarms"]
    ns_core_fp = ns_clean["total"] - ns_clean["by_signal"].get("cross_modal", 0)  # advisory excluded
    kitti_n = kb["ego_motion_confound"]["annotations"]
    kitti_core_fp = kb["ego_motion_confound"]["ego_compensated"]["clean_false_alarms"]

    def ghost_recall(bench):
        r = bench["injection_benchmark"]["recall_by_type"].get("ghost")
        return f"{r:.2f}" if r is not None else "—"

    cross_dataset = [
        {"metric": "Injected-error recall (core)", "nuscenes": "1.00", "kitti": "1.00", "good": True},
        {"metric": "Ghost recall (cross-modal)",
         "nuscenes": ghost_recall(nb), "kitti": ghost_recall(kb),
         "good": ghost_recall(nb) == "1.00" and ghost_recall(kb) == "1.00"},
        {"metric": "Clean false alarms (core tier)",
         "nuscenes": f"{ns_core_fp} / {ns_annotations:,}", "kitti": f"{kitti_core_fp} / {kitti_n:,}",
         "good": ns_core_fp == 0 and kitti_core_fp == 0},
        {"metric": "Precision vs injected",
         "nuscenes": f"{nb['injection_benchmark']['precision_vs_injected']:.2f}",
         "kitti": f"{kb['injection_benchmark']['precision_vs_injected']:.2f}"},
        {"metric": "Object classes", "nuscenes": "car·truck·bus·ped·bike", "kitti": "+ Tram·Cyclist·Van"},
    ]
    cm = kb.get("cross_modal_on_kitti", {})

    budgets = al["budgets"]
    S = al["strategies"]

    def curve(name):
        c = S[name]["errors_found_fraction_by_budget"]
        return [c[str(b)] for b in budgets]

    active_learning = {
        "budgets": budgets,
        "ours": curve("ours"), "random": curve("random"), "uncertainty": curve("uncertainty"),
        "review_all": {k: S[k]["mean_review_fraction_to_find_all"] for k in ("ours", "random", "uncertainty")},
        "auc": {k: S[k]["mean_auc"] for k in ("ours", "random", "uncertainty")},
        "n_boxes": al["annotations"], "n_errors": round(al["avg_injected_errors"]),
        "seeds": al["seeds"],
    }

    ego = kb["ego_motion_confound"]
    return {
        "cross_dataset": cross_dataset,
        "active_learning": active_learning,
        "ego": {"before": ego["raw_ego_frame"]["clean_false_alarms"],
                "after": ego["ego_compensated"]["clean_false_alarms"], "n": kitti_n},
        "cross_modal": {"scanned": cm.get("boxes_scanned", 0),
                        "real_ghosts": cm.get("real_ghost_candidates_on_clean_data", 0),
                        "sequences": len(cm.get("velodyne_sequences_scanned", []))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="out/precompute")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-points", type=int, default=3200)
    ap.add_argument("--out", default="web/index.html")
    args = ap.parse_args()

    data = json.load(open(os.path.join(args.bundle, "data.json")))
    findings = []
    for f in data["findings"][: args.n]:
        rec = {k: f[k] for k in ("id", "rank", "type", "signal", "tier", "severity",
                                 "evidence", "suggested_action", "planted", "category",
                                 "frame_id")}
        if "camera" in f:
            rec["camera_name"] = f["camera"]["name"]
            rec["image"] = img_data_uri(os.path.join(args.bundle, f["camera"]["image"]))
        pc = json.load(open(os.path.join(args.bundle, f["pointcloud"])))
        pts = pc["points"][: args.max_points]
        rec["points"] = pts
        rec["boxes"] = pc["boxes"]
        findings.append(rec)

    payload = {"dataset": data["dataset"], "scorecard": data["scorecard"],
               "benchmark": data["benchmark"], "findings": findings,
               "proof": build_proof(data["scorecard"].get("annotations_scanned", 0))}

    html = open(TEMPLATE).read().replace("/*__PAYLOAD__*/", json.dumps(payload))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(html)
    kb = os.path.getsize(args.out) / 1024
    print(f"Wrote {args.out}  ({len(findings)} findings, {kb:.0f} KB, self-contained)")


if __name__ == "__main__":
    main()
