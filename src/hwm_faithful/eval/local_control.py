"""Paired local-control trials for hierarchical pi_L (nearby visual targets).

Evaluation only. Pins start/target after env construction so original and
ours share the exact same states. Unique gym IDs avoid the
``maze2d_large_diverse_0`` layout overwrite that made M9 starts diverge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from hwm_faithful.data.env import (
    ACTION_REPEAT,
    ACTION_REPEAT_MODE,
    ENV_NAME,
    DiverseMazeEnvAdapter,
    EvalObservation,
    load_starts_targets,
    make_original_normalizer,
)
from hwm_faithful.data.normalizer import default_normalizer

DISTANCES_M = (0.25, 0.5, 0.75, 1.0)
REACH_SUCCESS_M = 0.25
PIN_XY_TOL = 1e-4
OBS_MIN_TOTAL = -0.636125
OBS_RANGE_TOTAL = 10.068675
MAX_BLOCK_RADIUS = 3

_ENV_UID = 10_000
_ENV_CACHE: dict[str, Any] = {}


def obs_to_ij(xy: np.ndarray, n: int) -> tuple[int, int]:
    grid_size = OBS_RANGE_TOTAL / n
    ij = (np.asarray(xy, dtype=np.float64).reshape(-1)[:2] - OBS_MIN_TOTAL) // grid_size
    return int(ij[0]), int(ij[1])


def cell_char(map_key: str, xy: np.ndarray) -> str | None:
    layout = str(map_key).split("\\")
    n = len(layout)
    i, j = obs_to_ij(xy, n)
    if i < 0 or j < 0 or i >= n or j >= len(layout[i]):
        return None
    return layout[i][j]


def is_open_cell(map_key: str, xy: np.ndarray) -> bool:
    return cell_char(map_key, xy) == "O"


def grid_reachable(map_key: str, start_xy: np.ndarray, target_xy: np.ndarray) -> bool:
    """4-connected BFS on ``O`` cells, matching original nearby-grid search."""
    layout = str(map_key).split("\\")
    n = len(layout)
    s = obs_to_ij(start_xy, n)
    t = obs_to_ij(target_xy, n)
    if not (0 <= s[0] < n and 0 <= s[1] < n and 0 <= t[0] < n and 0 <= t[1] < n):
        return False
    if layout[s[0]][s[1]] != "O" or layout[t[0]][t[1]] != "O":
        return False
    if s == t:
        return True
    seen = {s}
    q = [s]
    while q:
        i, j = q.pop(0)
        di = abs(i - s[0]) + abs(j - s[1])
        if di >= MAX_BLOCK_RADIUS:
            continue
        for di_, dj_ in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            ni, nj = i + di_, j + dj_
            if not (0 <= ni < n and 0 <= nj < n):
                continue
            if layout[ni][nj] != "O" or (ni, nj) in seen:
                continue
            if (ni, nj) == t:
                return True
            seen.add((ni, nj))
            q.append((ni, nj))
    return False


def sample_nearby_xy(
    start_xy: np.ndarray,
    map_key: str,
    distance: float,
    rng: np.random.Generator,
    n_tries: int = 400,
) -> np.ndarray | None:
    start = np.asarray(start_xy, dtype=np.float64).reshape(-1)[:2]
    if not is_open_cell(map_key, start):
        return None
    for _ in range(n_tries):
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        tgt = start + distance * np.array([math.cos(theta), math.sin(theta)])
        if not is_open_cell(map_key, tgt):
            continue
        if not grid_reachable(map_key, start, tgt):
            continue
        if abs(float(np.linalg.norm(tgt - start)) - distance) > 1e-9:
            continue
        return tgt
    return None


@dataclass
class LocalTrialSpec:
    trial_id: int
    bucket: float
    source_index: int
    map_layout: str
    start_xy: list[float]
    target_xy: list[float]
    designed_distance: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "bucket": self.bucket,
            "source_index": self.source_index,
            "map_layout": self.map_layout,
            "start_xy": self.start_xy,
            "target_xy": self.target_xy,
            "designed_distance": self.designed_distance,
        }


def construct_local_trials(
    *,
    n_per_bucket: int = 32,
    distances: tuple[float, ...] = DISTANCES_M,
    seed: int = 0,
    difficulty: str = "medium",
) -> list[LocalTrialSpec]:
    """Nearby visual-target specs from official stored starts + free-space offsets."""
    trials = load_starts_targets(difficulty=difficulty)
    rng = np.random.default_rng(seed)
    out: list[LocalTrialSpec] = []
    tid = 0
    for dist in distances:
        got = 0
        order = rng.permutation(len(trials))
        for src in order:
            if got >= n_per_bucket:
                break
            start = np.asarray(trials.starts[int(src)], dtype=np.float64).reshape(-1)[:2]
            layout = str(trials.map_layouts[int(src)])
            tgt = sample_nearby_xy(start, layout, dist, rng)
            if tgt is None:
                continue
            designed = float(np.linalg.norm(tgt - start))
            out.append(
                LocalTrialSpec(
                    trial_id=tid,
                    bucket=float(dist),
                    source_index=int(src),
                    map_layout=layout,
                    start_xy=start.tolist(),
                    target_xy=tgt.tolist(),
                    designed_distance=designed,
                )
            )
            tid += 1
            got += 1
        if got < n_per_bucket:
            raise RuntimeError(
                f"only sampled {got}/{n_per_bucket} local targets at {dist} m"
            )
    return out


def unique_env_name() -> str:
    global _ENV_UID
    _ENV_UID += 1
    return f"{ENV_NAME}_{_ENV_UID}"


def make_unique_eval_env(map_key: str):
    """One original Diverse Maze eval env. Unique gym id. Layout is pinned."""
    from pldm_envs.diverse_maze import ant_draw
    from pldm_envs.diverse_maze.wrappers import ActionRepeatWrapper, NormEvalWrapper

    name = unique_env_name()
    env = ant_draw.load_environment(name=name, map_key=map_key)
    if ACTION_REPEAT > 1:
        env = ActionRepeatWrapper(
            env,
            action_repeat=ACTION_REPEAT,
            action_repeat_mode=ACTION_REPEAT_MODE,
        )
    env = NormEvalWrapper(env, make_original_normalizer(), stack_states=1)
    return env


def get_cached_env(map_key: str):
    if map_key not in _ENV_CACHE:
        _ENV_CACHE[map_key] = make_unique_eval_env(map_key)
    return _ENV_CACHE[map_key]


def close_cached_envs() -> None:
    for env in list(_ENV_CACHE.values()):
        close = getattr(env, "close", None)
        if close is not None:
            close()
    _ENV_CACHE.clear()


def pin_start_target(env, start_xy: np.ndarray, target_xy: np.ndarray) -> None:
    start = np.asarray(start_xy, dtype=np.float64).reshape(-1)[:2]
    target = np.asarray(target_xy, dtype=np.float64).reshape(-1)[:2]
    env.reset()
    env.set_state(qpos=start, qvel=np.zeros(2, dtype=np.float64))
    env.set_target(target)


def adapter_from_env(env) -> DiverseMazeEnvAdapter:
    return DiverseMazeEnvAdapter(env=env, normalizer=default_normalizer())


def read_pinned(
    adapter: DiverseMazeEnvAdapter,
    start_xy: np.ndarray,
    target_xy: np.ndarray,
) -> EvalObservation:
    pin_start_target(adapter.env, start_xy, target_xy)
    obs = adapter._read(adapter.env.get_obs(), info=adapter.env.get_info())
    err_s = float(np.linalg.norm(obs.xy - np.asarray(start_xy).reshape(-1)[:2]))
    err_t = float(np.linalg.norm(obs.goal_xy - np.asarray(target_xy).reshape(-1)[:2]))
    if err_s > PIN_XY_TOL or err_t > PIN_XY_TOL:
        raise RuntimeError(
            f"pin mismatch start_err={err_s:.6g} target_err={err_t:.6g} "
            f"got start={obs.xy.tolist()} goal={obs.goal_xy.tolist()}"
        )
    return obs


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("env_ok")]
    if not ok:
        return {
            "n": 0,
            "failures": sum(1 for r in rows if not r.get("env_ok")),
            "nan_or_nonfinite": sum(1 for r in rows if not r.get("finite", False)),
        }
    red = np.asarray([r["distance_reduction"] for r in ok], dtype=np.float64)
    disp = []
    for r in ok:
        xy = np.asarray(r["xy_traj"], dtype=np.float64)
        disp.append(float(np.linalg.norm(xy[-1] - xy[0])))
    disp_a = np.asarray(disp, dtype=np.float64)
    return {
        "n": len(ok),
        "mean_initial_distance": float(np.mean([r["initial_distance"] for r in ok])),
        "mean_final_distance": float(np.mean([r["final_distance"] for r in ok])),
        "mean_distance_reduction": float(np.mean(red)),
        "median_distance_reduction": float(np.median(red)),
        "improved_fraction": float(np.mean([r["improved"] for r in ok])),
        "reach_within_0_25_fraction": float(
            np.mean([r.get("success_0_25", False) for r in ok])
        ),
        "mean_displacement": float(np.mean(disp_a)),
        "max_displacement": float(np.max(disp_a)),
        "planner_cost_reduced_fraction": float(
            np.mean([r.get("planner_cost_reduced", False) for r in ok])
        ),
        "failures": sum(1 for r in rows if not r.get("env_ok")),
        "nan_or_nonfinite": sum(1 for r in rows if not r.get("finite", False)),
    }


def by_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        key = f"{float(r['bucket']):.2f}"
        buckets.setdefault(key, []).append(r)
    return {k: summarize_rows(v) for k, v in sorted(buckets.items())}
