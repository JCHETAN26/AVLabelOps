"""
LabelOps core — intrinsic, confound-aware label-QA detectors for 3D AV annotations.

Design principle (from the Phase 0 de-risk): every flag must rest on evidence a
perception engineer cannot argue with. The detectors are deterministic (no ML in the
trust path) and each one targets an error type the recent literature validates
(Schubert WACV24 for the benchmark methodology; Miro WACV26 for 3D/temporal signals).

Signals:
  cross_modal  -> ghost_box       : box with 0 LiDAR+radar points, confound-filtered
  temporal     -> class_flicker / teleport / size_jump (per-instance inconsistency)
  geometric    -> size_implausible : robust per-class size outlier
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Generous per-class speed ceilings (m/s) for the teleport check.
CLASS_MAX_SPEED = {
    "pedestrian": 12, "bicycle": 20, "motorcycle": 40,
    "car": 55, "truck": 45, "bus": 40, "trailer": 45, "default": 55,
}


@dataclass
class Annotation:
    id: str
    frame_id: str
    instance_id: str
    category: str
    center: np.ndarray          # global xyz
    size: tuple                 # (w, l, h)
    num_lidar_pts: int
    num_radar_pts: int
    ego_center: np.ndarray      # global xyz of ego at this frame
    timestamp: float            # seconds
    quat: tuple = (1.0, 0.0, 0.0, 0.0)  # global orientation (w,x,y,z) — for rendering only
    corrupt_type: str = "clean"          # benchmark answer-key field


@dataclass
class Finding:
    annotation_id: str
    frame_id: str
    type: str
    signal: str
    severity: float
    evidence: str
    suggested_action: str
    tier: str = "core"  # "core" (temporal/geometric: recall 1.0, 0 FP) | "advisory" (cross_modal)


# Signal tiers (locked after the Phase-1.5 specificity finding): temporal + geometric are
# high-precision; cross_modal ghost detection is confound-limited on camera+LiDAR fusion
# (blind-spot FPs vs depth-ambiguity false-suppressions) so it is advisory and ranked below.
TIER_RANK = {"core": 0, "advisory": 1}


def coarse_class(cat: str) -> str:
    for k in ("pedestrian", "bicycle", "motorcycle", "car", "truck", "bus",
              "trailer", "construction"):
        if k in cat:
            return k
    return cat.split(".")[-1]


def build_tracks(anns: list[Annotation]) -> dict[str, list[Annotation]]:
    t: dict[str, list[Annotation]] = defaultdict(list)
    for a in anns:
        t[a.instance_id].append(a)
    for k in t:
        t[k].sort(key=lambda a: a.timestamp)
    return t


# ----------------------------- detectors ------------------------------------

def detect_cross_modal(anns, tracks, max_range=40.0, min_range=5.0) -> list[Finding]:
    """Ghost box: 0 LiDAR+radar points, in a range where returns are expected, and
    empty across the whole instance track (a momentarily-occluded real object gets
    points in *some* frame; a spurious box never does)."""
    out = []
    for a in anns:
        if a.num_lidar_pts != 0 or a.num_radar_pts != 0:
            continue
        dist = float(np.linalg.norm(a.center - a.ego_center))
        if not (min_range <= dist <= max_range):
            continue  # too close (blind spot) or too far (no returns) -> range excuse
        track = tracks[a.instance_id]
        if not all(t.num_lidar_pts == 0 for t in track):
            continue  # has points elsewhere -> occlusion, legitimate
        sev = round(min(1.0, 0.6 + (max_range - dist) / max_range * 0.4), 2)
        out.append(Finding(
            a.id, a.frame_id, "ghost_box", "cross_modal", sev,
            f"0 LiDAR+radar points inside box at {dist:.0f}m (returns expected here); "
            f"empty across entire {len(track)}-frame track",
            "remove", tier="advisory"))
    return out


def detect_temporal(anns, tracks) -> list[Finding]:
    out = []
    for _, track in tracks.items():
        cats = [t.category for t in track]
        mode = max(set(cats), key=cats.count)
        for t in track:
            if t.category != mode:
                out.append(Finding(
                    t.id, t.frame_id, "class_flicker", "temporal", 0.9,
                    f"class '{t.category}' differs from this instance's majority "
                    f"class '{mode}' — inconsistent annotation across frames",
                    "relabel"))
        for p, q in zip(track, track[1:]):
            dt = q.timestamp - p.timestamp
            if dt <= 0:
                continue
            v = float(np.linalg.norm(q.center - p.center)) / dt
            vmax = CLASS_MAX_SPEED.get(coarse_class(q.category), CLASS_MAX_SPEED["default"])
            if v > vmax:
                out.append(Finding(
                    q.id, q.frame_id, "teleport", "temporal", round(min(1.0, v / (2 * vmax)), 2),
                    f"implied speed {v:.0f} m/s exceeds {vmax} m/s ceiling for "
                    f"{coarse_class(q.category)} — box jumps position between frames",
                    "verify"))
        sizes = np.array([t.size for t in track])
        med = np.median(sizes, axis=0)
        for t in track:
            if np.any(np.abs(np.array(t.size) - med) > 0.5 * med + 0.3):
                out.append(Finding(
                    t.id, t.frame_id, "size_jump", "temporal", 0.8,
                    f"box size {tuple(round(x,1) for x in t.size)} deviates from this "
                    f"instance's median {tuple(round(x,1) for x in med)}",
                    "verify"))
    return out


GEOM_HI_MULT = 1.5   # flag a dim above 1.5x the class p99 (legitimate diversity passes)
GEOM_LO_MULT = 0.4   # flag a dim below 0.4x the class p1  (degenerate box)


def detect_geometric(anns) -> list[Finding]:
    """Flag physically implausible box sizes using data-calibrated per-class bounds, so
    legitimate within-class size diversity is NOT flagged (the Phase-0 lesson); only
    sizes far outside the class's own observed distribution are."""
    by = defaultdict(list)
    for a in anns:
        by[coarse_class(a.category)].append(a)
    out = []
    for cls, group in by.items():
        if len(group) < 20:
            continue
        S = np.array([g.size for g in group])
        hi = GEOM_HI_MULT * np.percentile(S, 99, axis=0)
        lo = GEOM_LO_MULT * np.percentile(S, 1, axis=0)
        for g in group:
            s = np.array(g.size)
            over, under = s > hi, s < lo
            if not (over.any() or under.any()):
                continue
            i = int(np.argmax(s / np.where(hi > 0, hi, 1e9))) if over.any() \
                else int(np.argmin(s / np.where(lo > 0, lo, 1e9)))
            name = "wlh"[i]
            bound = hi[i] if over.any() else lo[i]
            ratio = s[i] / bound if over.any() else bound / max(s[i], 1e-3)
            out.append(Finding(
                g.id, g.frame_id, "size_implausible", "geometric",
                round(min(1.0, ratio / 2), 2),
                f"dimension {name}={s[i]:.1f}m is {ratio:.1f}x outside the plausible range "
                f"for class '{cls}' (data-calibrated bound {bound:.1f}m) — implausible box",
                "verify"))
    return out


def run_engine(anns, tracks: Optional[dict] = None) -> list[Finding]:
    if tracks is None:
        tracks = build_tracks(anns)
    findings = (detect_cross_modal(anns, tracks)
                + detect_temporal(anns, tracks)
                + detect_geometric(anns))
    # core (high-precision) findings rank above advisory ones, then by severity.
    findings.sort(key=lambda f: (TIER_RANK.get(f.tier, 1), -f.severity))
    return findings


# ----------------------------- nuScenes adapter -----------------------------

def load_nuscenes(dataroot, version="v1.0-mini", verbose=False, return_handle=False):
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=verbose)
    ego, ts = {}, {}
    for s in nusc.sample:
        sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
        ego[s["token"]] = np.array(nusc.get("ego_pose", sd["ego_pose_token"])["translation"])
        ts[s["token"]] = s["timestamp"] / 1e6
    anns = []
    for a in nusc.sample_annotation:
        cat = a.get("category_name")
        if not cat:
            inst = nusc.get("instance", a["instance_token"])
            cat = nusc.get("category", inst["category_token"])["name"]
        anns.append(Annotation(
            id=a["token"], frame_id=a["sample_token"], instance_id=a["instance_token"],
            category=cat, center=np.array(a["translation"]), size=tuple(a["size"]),
            num_lidar_pts=a["num_lidar_pts"], num_radar_pts=a["num_radar_pts"],
            ego_center=ego[a["sample_token"]], timestamp=ts[a["sample_token"]],
            quat=tuple(a["rotation"])))
    return (anns, nusc) if return_handle else anns
