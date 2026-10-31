"""Original D4RL AntMaze (antmaze-*-v2, gym + mujoco-py) behind the same interface as the Minari path.

Dataset ids look like 'd4rl:antmaze-medium-diverse-v2'. Observations are qpos (15) + qvel (14) with the ant's
(x, y) first, the same 29D layout used everywhere else. Success is D4RL's sparse reward (within 0.5 m of the goal),
as in the IQL/HIQL papers.
"""
import types

import numpy as np


def _make(name):
    import gym
    import d4rl  # noqa: F401  (registers the antmaze envs)
    return gym.make(name)


def episodes_from_d4rl(name):
    env = _make(name)
    ds = env.get_dataset()
    obs = np.asarray(ds['observations'], np.float32)
    act = np.asarray(ds['actions'], np.float32)
    goal = np.asarray(ds['infos/goal'], np.float32) if 'infos/goal' in ds else None
    ends = np.flatnonzero(np.logical_or(ds['timeouts'], ds['terminals']))
    episodes, start = [], 0
    for e in ends:
        if e - start >= 2:
            ep = {'states': obs[start:e + 1], 'actions': act[start:e]}
            if goal is not None:
                ep['desired_goal'] = goal[start:e + 1]
            episodes.append(ep)
        start = e + 1
    env.close()
    return episodes


class MazeAdapter:
    """D4RL maze geometry with the gymnasium-robotics method names used by our metrics."""

    def __init__(self, maze_env):
        self.maze_map = maze_env._maze_map
        self.maze_size_scaling = maze_env._maze_size_scaling
        self._tx, self._ty = maze_env._init_torso_x, maze_env._init_torso_y

    def cell_rowcol_to_xy(self, rowcol):
        r, c = rowcol
        return np.array([c * self.maze_size_scaling - self._tx, r * self.maze_size_scaling - self._ty])

    def cell_xy_to_rowcol(self, xy):
        s = self.maze_size_scaling
        return np.array([int(np.floor((xy[1] + self._ty) / s + 0.5)), int(np.floor((xy[0] + self._tx) / s + 0.5))])


class D4RLMazeEnv:
    """gymnasium-style reset/step returning the {observation, achieved_goal, desired_goal} dict.

    With topview=True, achieved_goal is the position estimated from a rendered 64x64 top-view image and the
    simulator position is returned separately as true_xy (used only for metrics, never by the agent).
    """

    def __init__(self, name, topview=False):
        self.env = _make(name)
        self.topview = topview
        base = self.env.unwrapped
        self.spec = types.SimpleNamespace(max_episode_steps=self.env._max_episode_steps)
        sim = base.sim
        self.unwrapped = types.SimpleNamespace(
            maze=MazeAdapter(base),
            ant_env=types.SimpleNamespace(init_qpos=base.init_qpos, init_qvel=base.init_qvel,
                                          set_state=base.set_state, data=sim.data))
        if topview:
            from .posnet import load_posnet
            from .topview import TopViewRenderer
            self.renderer = TopViewRenderer(self)
            self.posnet = load_posnet(name)

    def estimate_xy(self):
        """Position the agent sees in top-view mode: CNN estimate from the current render."""
        import torch
        img = self.renderer.render_current()
        with torch.no_grad():
            return self.posnet(torch.as_tensor(img[None]))[0].numpy().astype(np.float32)

    def _obs(self, o):
        o = np.asarray(o, np.float32)
        d = {'observation': o[2:], 'achieved_goal': o[:2].copy(),
             'desired_goal': np.asarray(self.env.target_goal, np.float32)}
        if self.topview:
            d['true_xy'] = d['achieved_goal']
            d['achieved_goal'] = self.estimate_xy()
        return d

    def reset(self, seed=None):
        if seed is not None:
            self.env.seed(seed)
            # env.seed stops at D4RL's NormalizedBoxEnv proxy, so the ant's start noise (reset_model's np_random) was
            # never seeded. Seed the innermost environment too.
            inner = self.env.unwrapped
            while hasattr(inner, '_wrapped_env'):
                inner = inner._wrapped_env
            inner.seed(seed)
            # antmaze-v2 re-samples the target goal at every reset (up to ~0.5 m of jitter) from numpy's *global* RNG
            # (maze_env.goal_sampler(np.random)), which env.seed does not touch. Seeding it makes every method see the
            # same goal in episode i and makes evaluations reproducible, without changing the goal distribution.
            np.random.seed(seed)
        return self._obs(self.env.reset()), {}

    def step(self, action):
        o, r, done, info = self.env.step(np.asarray(action, np.float64))
        info = dict(info)
        info['success'] = bool(r > 0)
        return self._obs(o), r, False, bool(done), info

    def close(self):
        self.env.close()
