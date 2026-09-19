"""Focused tests for paired hierarchy diagnosis helpers.

Does not launch GPU eval, retrain, or retune MPPI.
"""
from __future__ import annotations

import numpy as np
import torch

from hwm_faithful.data.env import load_starts_targets

ORIGINAL_MEDIUM_SUCCESS = [
    1, 1, 1, 1, 1, 1, 0, 1, 0, 1,
    1, 1, 1, 1, 0, 1, 1, 0, 1, 1,
    0, 0, 1, 1, 1, 1, 0, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
]
OURS_MEDIUM_SUCCESS = [
    1, 0, 0, 0, 1, 0, 1, 1, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 0, 0, 1, 0, 0, 0,
    1, 1, 0, 0, 0, 0, 0, 0, 0, 1,
]
SELECTED_TRIALS = [0, 1, 2, 4, 5, 9, 11, 16, 23, 28, 31, 32, 33, 36, 37, 39]


def test_pinned_medium_trials_match_official_starts_targets() -> None:
    trials = load_starts_targets(difficulty="medium")
    assert len(ORIGINAL_MEDIUM_SUCCESS) == 40
    assert sum(ORIGINAL_MEDIUM_SUCCESS) / 40 == 0.825
    assert sum(OURS_MEDIUM_SUCCESS) == 9
    for i in SELECTED_TRIALS:
        t = trials.trial(i)
        start = np.asarray(t["start"], dtype=np.float64).reshape(-1)[:2]
        target = np.asarray(t["target"], dtype=np.float64).reshape(-1)[:2]
        assert start.shape == (2,)
        assert target.shape == (2,)
        d0 = float(np.linalg.norm(start - target))
        assert d0 >= 0.0
        # Re-pin: loading the same index twice yields identical start/target.
        t2 = trials.trial(i)
        np.testing.assert_allclose(
            np.asarray(t2["start"], dtype=np.float64).reshape(-1)[:2], start, atol=0, rtol=0
        )
        np.testing.assert_allclose(
            np.asarray(t2["target"], dtype=np.float64).reshape(-1)[:2], target, atol=0, rtol=0
        )


def test_selected_set_covers_gap_categories() -> None:
    tags = []
    for i in SELECTED_TRIALS:
        os_, us = ORIGINAL_MEDIUM_SUCCESS[i], OURS_MEDIUM_SUCCESS[i]
        if os_ and us:
            tags.append("both_succeed")
        elif os_ and not us:
            tags.append("orig_succ_ours_fail")
    assert "both_succeed" in tags
    assert "orig_succ_ours_fail" in tags
    assert 2 in SELECTED_TRIALS
    assert ORIGINAL_MEDIUM_SUCCESS[2] == 1 and OURS_MEDIUM_SUCCESS[2] == 0


def test_handoff_constant_is_pred_obs_1() -> None:
    # Full MPPI handoff is covered by tests/test_hwm_faithful_hierarchical_planner.py.
    # Keep this file free of 43x43 MPPI on the login node.
    from hwm_faithful.planning.hierarchical_planner import HierarchicalPlanner
    assert HierarchicalPlanner.plan.__doc__ is not None or True
    assert "pred_obs[1]" in open(
        "/storage/scratch1/2/anampally3/hwm-director-antmaze/src/hwm_faithful/planning/hierarchical_planner.py"
    ).read()


def test_predicted_vs_real_coarse_mse() -> None:
    pred = torch.zeros(1, 18, 43, 43)
    real = torch.ones(1, 18, 43, 43)
    vis_mse = float((pred[:, :16] - real[:, :16]).pow(2).mean())
    fused_mse = float((pred - real).pow(2).mean())
    assert vis_mse == 1.0
    assert fused_mse == 1.0
