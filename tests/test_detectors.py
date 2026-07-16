"""
Unit tests for the LabelOps detectors — synthetic fixtures, NO nuScenes download (the
CI-friendly half of the locked test strategy). Each detector is tested on a positive case
(the error it should catch) AND negative cases (confounds it must NOT flag), plus the
core-vs-advisory tiering.

Run:  cd AVLabelOps && spike/.venv/bin/python tests/test_detectors.py
  or: cd AVLabelOps && spike/.venv/bin/python -m pytest tests/ -q
"""
from __future__ import annotations
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelops.core import (Annotation, build_tracks, coarse_class, detect_cross_modal,
                           detect_geometric, detect_temporal, run_engine)


def ann(aid, inst, cat, center, size=(1.9, 4.5, 1.6), lidar=10, radar=1,
        ego=(0, 0, 0), t=0.0, frame=None):
    return Annotation(id=aid, frame_id=frame or f"f{t}", instance_id=inst, category=cat,
                      center=np.array(center, float), size=tuple(size), num_lidar_pts=lidar,
                      num_radar_pts=radar, ego_center=np.array(ego, float), timestamp=t)


# ----------------------------- cross_modal ----------------------------------

def test_cross_modal_flags_isolated_empty_in_range_box():
    a = ann("g", "g", "vehicle.car", (20, 0, 0), lidar=0, radar=0)
    f = detect_cross_modal([a], build_tracks([a]))
    assert len(f) == 1 and f[0].type == "ghost_box" and f[0].tier == "advisory"


def test_cross_modal_ignores_box_with_points():
    a = ann("r", "r", "vehicle.car", (20, 0, 0), lidar=7, radar=0)
    assert detect_cross_modal([a], build_tracks([a])) == []


def test_cross_modal_ignores_out_of_range():
    far = ann("far", "far", "vehicle.car", (60, 0, 0), lidar=0, radar=0)
    near = ann("near", "near", "vehicle.car", (2, 0, 0), lidar=0, radar=0)
    assert detect_cross_modal([far], build_tracks([far])) == []
    assert detect_cross_modal([near], build_tracks([near])) == []


def test_cross_modal_ignores_occluded_track():
    # same instance, 0 points in one frame but points in another -> occlusion, legitimate
    a0 = ann("o0", "inst", "vehicle.car", (20, 0, 0), lidar=0, radar=0, t=0.0)
    a1 = ann("o1", "inst", "vehicle.car", (21, 0, 0), lidar=9, radar=0, t=0.5)
    assert detect_cross_modal([a0, a1], build_tracks([a0, a1])) == []


# ----------------------------- temporal -------------------------------------

def test_temporal_flags_class_flicker():
    track = [ann("c0", "i", "vehicle.car", (0, 0, 0), t=0.0),
             ann("c1", "i", "vehicle.truck", (0, 0, 0), t=0.5),
             ann("c2", "i", "vehicle.car", (0, 0, 0), t=1.0)]
    f = [x for x in detect_temporal(track, build_tracks(track)) if x.type == "class_flicker"]
    assert len(f) == 1 and f[0].annotation_id == "c1" and f[0].tier == "core"


def test_temporal_flags_teleport():
    track = [ann("t0", "i", "vehicle.car", (0, 0, 0), t=0.0),
             ann("t1", "i", "vehicle.car", (100, 0, 0), t=0.5)]  # 200 m/s
    f = [x for x in detect_temporal(track, build_tracks(track)) if x.type == "teleport"]
    assert len(f) == 1 and f[0].annotation_id == "t1"


def test_temporal_flags_size_jump():
    track = [ann("s0", "i", "vehicle.car", (0, 0, 0), size=(1.9, 4.5, 1.6), t=0.0),
             ann("s1", "i", "vehicle.car", (0, 0, 0), size=(1.9, 4.5, 1.6), t=0.5),
             ann("s2", "i", "vehicle.car", (0, 0, 0), size=(5.7, 13.5, 4.8), t=1.0)]
    f = [x for x in detect_temporal(track, build_tracks(track)) if x.type == "size_jump"]
    assert any(x.annotation_id == "s2" for x in f)


def test_temporal_clean_track_has_no_findings():
    track = [ann("k0", "i", "vehicle.car", (0, 0, 0), t=0.0),
             ann("k1", "i", "vehicle.car", (5, 0, 0), t=0.5),
             ann("k2", "i", "vehicle.car", (10, 0, 0), t=1.0)]  # 10 m/s, consistent
    assert detect_temporal(track, build_tracks(track)) == []


# ----------------------------- geometric ------------------------------------

def test_geometric_flags_oversized():
    # realistic sample count so p99 is stable (one outlier must not define its own bound)
    rng = np.random.default_rng(0)
    cars = [ann(f"n{i}", f"n{i}", "vehicle.car",
                (0, 0, 0), size=(1.9 + rng.normal(0, 0.05),
                                 4.5 + rng.normal(0, 0.2), 1.6)) for i in range(120)]
    big = ann("big", "big", "vehicle.car", (0, 0, 0), size=(1.9, 15.0, 1.6))
    f = detect_geometric(cars + [big])
    assert any(x.annotation_id == "big" for x in f) and all(x.tier == "core" for x in f)


def test_geometric_ignores_legitimate_diversity():
    rng = np.random.default_rng(1)
    # cars spanning hatchback->SUV lengths; all legitimate, none should flag
    cars = [ann(f"d{i}", f"d{i}", "vehicle.car",
                (0, 0, 0), size=(1.8 + 0.4 * rng.random(),
                                 3.8 + 1.7 * rng.random(), 1.5 + 0.3 * rng.random()))
            for i in range(40)]
    assert detect_geometric(cars) == []


# ----------------------------- engine tiering -------------------------------

def test_engine_ranks_core_above_advisory():
    # advisory ghost with HIGH severity (near range) + a core geometric finding
    ghost = ann("gh", "gh", "vehicle.car", (6, 0, 0), lidar=0, radar=0)  # ~0.95 severity
    rng = np.random.default_rng(2)
    cars = [ann(f"c{i}", f"c{i}", "vehicle.car", (0, 0, 0),
                size=(1.9, 4.5 + rng.normal(0, 0.2), 1.6)) for i in range(120)]
    big = ann("big", "big", "vehicle.car", (0, 0, 0), size=(1.9, 14.0, 1.6))
    findings = run_engine([ghost, big] + cars)
    tiers = [f.tier for f in findings]
    # every core finding precedes every advisory finding
    assert "advisory" in tiers and "core" in tiers
    assert tiers.index("advisory") > max(i for i, t in enumerate(tiers) if t == "core")


def test_coarse_class():
    assert coarse_class("vehicle.car") == "car"
    assert coarse_class("human.pedestrian.adult") == "pedestrian"
    assert coarse_class("vehicle.truck") == "truck"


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
