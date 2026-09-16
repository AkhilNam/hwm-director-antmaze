"""Local-control trial construction: distances, free cells, unique gym names."""

from __future__ import annotations

import numpy as np

from hwm_faithful.eval.local_control import (
    DISTANCES_M,
    construct_local_trials,
    is_open_cell,
    sample_nearby_xy,
    unique_env_name,
)


def test_unique_env_names_do_not_reuse_zero() -> None:
    a = unique_env_name()
    b = unique_env_name()
    assert a != b
    assert a.startswith("maze2d_large_diverse_")
    assert not a.endswith("_0")


def test_sample_nearby_xy_hits_requested_distance() -> None:
    trials = construct_local_trials(n_per_bucket=4, seed=1)
    assert len(trials) == 4 * len(DISTANCES_M)
    for spec in trials:
        start = np.asarray(spec.start_xy)
        tgt = np.asarray(spec.target_xy)
        d = float(np.linalg.norm(tgt - start))
        assert abs(d - spec.bucket) < 1e-6
        assert abs(spec.designed_distance - spec.bucket) < 1e-6
        assert is_open_cell(spec.map_layout, start)
        assert is_open_cell(spec.map_layout, tgt)


def test_sample_rejects_wall_cells() -> None:
    layout = "##########\\####OOOO##\\#OO##O#OO#\\##########"
    rng = np.random.default_rng(0)
    start = np.array([0.0, 0.0])
    assert sample_nearby_xy(start, layout, 0.25, rng, n_tries=20) is None


def test_construct_32_per_bucket_from_medium_starts() -> None:
    specs = construct_local_trials(n_per_bucket=32, seed=0)
    counts: dict[float, int] = {}
    for s in specs:
        counts[s.bucket] = counts.get(s.bucket, 0) + 1
    assert counts == {0.25: 32, 0.5: 32, 0.75: 32, 1.0: 32}
    ids = [s.trial_id for s in specs]
    assert ids == list(range(128))
