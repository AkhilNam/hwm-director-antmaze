"""CPU tests for paired L1 latent-diagnostic selection and summaries."""

from __future__ import annotations

import numpy as np

from hwm_faithful.eval.latent_diagnostics import (
    classify_failure,
    cost_geometry,
    select_divergent_trials,
    spearman,
)


def _trial(tid: int, bucket: float, red: float, disp: float) -> dict:
    return {
        "trial_id": tid,
        "bucket": bucket,
        "env_ok": True,
        "distance_reduction": red,
        "displacement": disp,
    }


def test_select_divergent_four_per_bucket() -> None:
    orig_trials = []
    ours_trials = []
    tid = 0
    for b in (0.25, 0.5, 0.75, 1.0):
        for i in range(8):
            orig_trials.append(_trial(tid, b, 0.4 + 0.01 * i, 0.5))
            ours_trials.append(_trial(tid, b, 0.0, 0.08))
            tid += 1
    chosen = select_divergent_trials(
        {"trials": orig_trials}, {"trials": ours_trials}, n=16
    )
    assert len(chosen) == 16
    counts = {}
    for row in chosen:
        counts[row["bucket"]] = counts.get(row["bucket"], 0) + 1
        assert row["orig_reduction"] >= 0.15
        assert row["ours_reduction"] <= 0.05
    assert counts == {0.25: 4, 0.5: 4, 0.75: 4, 1.0: 4}


def test_cost_geometry_flat_vs_spread() -> None:
    flat = cost_geometry(np.ones(500) * 3.2)
    wide = cost_geometry(np.linspace(1.0, 5.0, 500))
    assert flat["best_vs_worst"] < 1e-12
    assert wide["best_vs_worst"] > 3.9
    assert wide["cv"] > flat["cv"] or not np.isfinite(flat["cv"])


def test_spearman_anti_aligned() -> None:
    x = np.arange(40, dtype=np.float64)
    y = -x
    r = spearman(x, y)
    assert r < -0.99


def test_classify_encoder_collapse() -> None:
    d = classify_failure(
        encoder_delta_ratio=0.05,
        encoder_goal_ratio=0.08,
        residual_ratio=0.9,
        action_spread_ratio=0.9,
        cost_cv_orig=0.3,
        cost_cv_ours=0.25,
        spearman_orig=-0.4,
        spearman_ours=-0.3,
        pred_improve_std_ratio=0.8,
    )
    assert d["letter"] == "E"


def test_classify_predictor_collapse() -> None:
    d = classify_failure(
        encoder_delta_ratio=0.8,
        encoder_goal_ratio=0.7,
        residual_ratio=0.04,
        action_spread_ratio=0.03,
        cost_cv_orig=0.4,
        cost_cv_ours=0.001,
        spearman_orig=-0.4,
        spearman_ours=0.0,
        pred_improve_std_ratio=0.05,
    )
    assert d["letter"] == "F"
    assert d["flags"]["F"] is True
    assert d["flags"]["G"] is False


def test_classify_mixed_encoder_and_predictor() -> None:
    d = classify_failure(
        encoder_delta_ratio=0.1,
        encoder_goal_ratio=0.1,
        residual_ratio=0.05,
        action_spread_ratio=0.05,
        cost_cv_orig=0.4,
        cost_cv_ours=0.001,
        spearman_orig=-0.4,
        spearman_ours=0.0,
        pred_improve_std_ratio=0.05,
    )
    assert d["letter"] == "mixed"
    assert d["flags"]["E"] and d["flags"]["F"]
