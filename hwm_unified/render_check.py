"""Feasibility check: top-view renders of D4RL AntMaze states (restored from the dataset) with mujoco-py offscreen.

    python -m hwm_unified.render_check antmaze-medium-diverse-v2 /vol/render_check
"""
import os
import sys
import time

import numpy as np


def main():
    name, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    import mujoco_py
    from .d4rl_support import D4RLMazeEnv, episodes_from_d4rl
    env = D4RLMazeEnv(name)
    base = env.env.unwrapped
    sim = base.sim
    maze = env.unwrapped.maze
    grid = np.asarray([[c == 1 for c in row] for row in maze.maze_map])
    centers = np.stack([maze.cell_rowcol_to_xy(np.array([r, c])) for r in range(grid.shape[0]) for c in range(grid.shape[1])])
    mid = (centers.min(0) + centers.max(0)) / 2
    span = (centers.max(0) - centers.min(0)).max() + maze.maze_size_scaling
    ctx = mujoco_py.MjRenderContextOffscreen(sim, device_id=-1)
    ctx.cam.lookat[:] = [mid[0], mid[1], 0.0]
    ctx.cam.distance = span * 1.15
    ctx.cam.elevation = -90.0
    ctx.cam.azimuth = 90.0
    eps = episodes_from_d4rl(name)
    rng = np.random.default_rng(0)
    frames, t0 = [], time.time()
    for k in range(6):
        ep = eps[rng.integers(len(eps))]
        s = ep['states'][rng.integers(len(ep['states']))]
        base.set_state(np.concatenate([s[:15]]), s[15:])
        sim.forward()
        ctx.render(128, 128)
        img = np.asarray(ctx.read_pixels(128, 128, depth=False))[::-1]
        frames.append(img)
    dt = (time.time() - t0) / 6
    import imageio
    for k, f in enumerate(frames):
        imageio.imwrite(f'{out}/frame_{k}.png', f)
    # Timing at the resolution we'd likely train on.
    t0 = time.time()
    for _ in range(50):
        ctx.render(64, 64)
        ctx.read_pixels(64, 64, depth=False)
    print(f'render ok: 128px {dt*1000:.1f} ms/frame (incl. restore), 64px {(time.time()-t0)/50*1000:.1f} ms/frame; maze span {span:.1f} m')


if __name__ == '__main__':
    main()
