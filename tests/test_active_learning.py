"""
Unit tests for the active-learning discovery-lift math — pure functions, NO nuScenes
download (CI-friendly). Validates the cumulative-gain / AUC computation on synthetic
rankings with known answers.

Run:  cd AVLabelOps && spike/.venv/bin/python tests/test_active_learning.py
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelops.active_learning import BUDGETS, _auc, _discovery


def test_oracle_ranking_finds_all_errors_immediately():
    # 1000 boxes, 10 errors, all ranked first -> all found by the 1% budget (10 boxes),
    # and the discovery fraction tracks reviewed/10 below that.
    n = 1000
    order = [f"e{i}" for i in range(10)] + [f"c{i}" for i in range(990)]
    curve, reach = _discovery(order, [f"e{i}" for i in range(10)], n)
    assert curve[0.01] == 1.0                   # 10 boxes reviewed == all 10 errors
    assert abs(curve[0.001] - 0.1) < 1e-9       # 1 box reviewed == 1/10 errors
    assert abs(reach - 10 / n) < 1e-9           # all found after reviewing 10/1000
    assert _auc(curve) > 0.9


def test_worst_ranking_finds_errors_last():
    # errors ranked dead last -> 0% until the final budget bin, low AUC.
    n = 1000
    order = [f"c{i}" for i in range(990)] + [f"e{i}" for i in range(10)]
    curve, reach = _discovery(order, [f"e{i}" for i in range(10)], n)
    assert curve[1.0] == 1.0
    assert curve[0.5] == 0.0
    assert abs(reach - 1.0) < 1e-9
    assert _auc(curve) < 0.3                     # coarse final bin floors it ~0.25, still << random


def test_uniform_spread_is_diagonal():
    # errors spread evenly -> discovery curve ~ diagonal -> AUC ~ 0.5.
    n = 1000
    order, errs = [], []
    for i in range(n):
        aid = f"b{i}"
        order.append(aid)
        if i % 100 == 0:                       # every 100th is an error (10 total)
            errs.append(aid)
    curve, _ = _discovery(order, errs, n)
    auc = _auc(curve)
    assert 0.4 < auc < 0.6, f"diagonal AUC should be ~0.5, got {auc}"


def test_empty_errorset_is_safe():
    curve, reach = _discovery(["a", "b", "c"], [], 3)
    assert all(curve[b] is None for b in BUDGETS)
    assert reach is None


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
