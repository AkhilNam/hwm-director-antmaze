"""Top-view images for D4RL AntMaze: a fixed overhead camera over the whole maze, with the ant colored red.

Rendering restores each dataset state (qpos, qvel) in the simulator and renders it. Images are stored per shard,
aligned with the concatenated `states` of `episodes_from_d4rl(name)`:

    python -m hwm_unified.topview render antmaze-medium-diverse-v2 --shard 3 --shards 20
"""
import argparse
import os

import numpy as np

RES = 64
ROOT = '/vol/topview'


class TopViewRenderer:
    """Offscreen overhead renderer for a D4RL AntMaze env (mujoco-py)."""

    def __init__(self, maze_env, res=RES):
        import mujoco_py
        base = maze_env.env.unwrapped
        self.base, self.sim, self.res = base, base.sim, res
        model = self.sim.model
        # Ant geoms belong to bodies other than the world body; walls and floor are world geoms. Color the ant red.
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != 0:
                model.geom_rgba[g] = [0.9, 0.05, 0.05, 1.0]
        maze = maze_env.unwrapped.maze
        grid = np.asarray([[c == 1 for c in row] for row in maze.maze_map])
        centers = np.stack([maze.cell_rowcol_to_xy(np.array([r, c]))
                            for r in range(grid.shape[0]) for c in range(grid.shape[1])])
        mid = (centers.min(0) + centers.max(0)) / 2
        span = (centers.max(0) - centers.min(0)).max() + maze.maze_size_scaling
        self.ctx = mujoco_py.MjRenderContextOffscreen(self.sim, device_id=-1)
        self.ctx.cam.lookat[:] = [mid[0], mid[1], 0.0]
        self.ctx.cam.distance = span * 1.15
        self.ctx.cam.elevation = -90.0
        self.ctx.cam.azimuth = 90.0

    def render_current(self):
        self.ctx.render(self.res, self.res)
        return np.asarray(self.ctx.read_pixels(self.res, self.res, depth=False))[::-1].copy()

    def render_state(self, state):
        """state: 29-D (qpos 15 + qvel 14). Restores it, renders, and does not step physics."""
        self.base.set_state(state[:15], state[15:])
        self.sim.forward()
        return self.render_current()


def shard_bounds(n, shard, shards):
    per = (n + shards - 1) // shards
    return shard * per, min(n, (shard + 1) * per)


def render(name, shard, shards):
    from .d4rl_support import D4RLMazeEnv, episodes_from_d4rl
    eps = episodes_from_d4rl(name)
    states = np.concatenate([ep['states'] for ep in eps])
    lo, hi = shard_bounds(len(states), shard, shards)
    r = TopViewRenderer(D4RLMazeEnv(name))
    imgs = np.empty((hi - lo, RES, RES, 3), np.uint8)
    for k, i in enumerate(range(lo, hi)):
        imgs[k] = r.render_state(states[i])
    out = f'{ROOT}/{name}'
    os.makedirs(out, exist_ok=True)
    np.save(f'{out}/images_{shard:03d}_of_{shards:03d}.npy', imgs)
    print(f'rendered {name} shard {shard}/{shards}: states {lo}..{hi} ({hi - lo})')


def load_images(name, n_states, shards=20):
    parts = [np.load(f'{ROOT}/{name}/images_{s:03d}_of_{shards:03d}.npy', mmap_mode='r') for s in range(shards)]
    imgs = np.concatenate(parts)
    assert len(imgs) == n_states, (len(imgs), n_states)
    return imgs


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['render'])
    p.add_argument('name')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=20)
    a = p.parse_args()
    render(a.name, a.shard, a.shards)
