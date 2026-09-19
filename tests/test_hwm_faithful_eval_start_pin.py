"""Official Diverse Maze eval must keep stored start/target after adapter.reset.

Does not train, retune MPPI, or import the planner.
"""
from __future__ import annotations

import numpy as np

from hwm_faithful.data.env import (
    PIN_XY_ATOL,
    DiverseMazeEnvAdapter,
    load_starts_targets,
)

DIFFICULTIES = ("medium", "hard")


def test_official_trials_stay_pinned_after_reset() -> None:
    mismatches = []
    for difficulty in DIFFICULTIES:
        trials = load_starts_targets(difficulty=difficulty)
        assert len(trials) == 40
        for i in range(len(trials)):
            stored = trials.trial(i)
            stored_start = np.asarray(stored["start"], dtype=np.float64).reshape(-1)[:2]
            stored_target = np.asarray(stored["target"], dtype=np.float64).reshape(-1)[:2]
            adapter = DiverseMazeEnvAdapter.from_stored_trial(
                difficulty=difficulty, trial_index=i
            )
            try:
                obs = adapter.reset()
                start_err, target_err = adapter.pin_errors(obs)
                if start_err > PIN_XY_ATOL or target_err > PIN_XY_ATOL:
                    mismatches.append(
                        {
                            "difficulty": difficulty,
                            "index": i,
                            "start_err": start_err,
                            "target_err": target_err,
                            "runtime_start": obs.xy.tolist(),
                            "stored_start": stored_start.tolist(),
                            "runtime_target": obs.goal_xy.tolist(),
                            "stored_target": stored_target.tolist(),
                        }
                    )
                np.testing.assert_allclose(obs.xy, stored_start, atol=PIN_XY_ATOL, rtol=0)
                np.testing.assert_allclose(
                    obs.goal_xy, stored_target, atol=PIN_XY_ATOL, rtol=0
                )
            finally:
                adapter.close()
    assert mismatches == []


def test_reset_repins_after_gym_reset() -> None:
    """Gym reset alone unpins; adapter.reset must restore the stored start."""
    trials = load_starts_targets(difficulty="medium")
    stored = trials.trial(0)
    stored_start = np.asarray(stored["start"], dtype=np.float64).reshape(-1)[:2]
    stored_target = np.asarray(stored["target"], dtype=np.float64).reshape(-1)[:2]
    adapter = DiverseMazeEnvAdapter.from_stored_trial(difficulty="medium", trial_index=0)
    try:
        adapter.env.reset()
        obs = adapter.reset()
        np.testing.assert_allclose(obs.xy, stored_start, atol=PIN_XY_ATOL, rtol=0)
        np.testing.assert_allclose(obs.goal_xy, stored_target, atol=PIN_XY_ATOL, rtol=0)
    finally:
        adapter.close()
