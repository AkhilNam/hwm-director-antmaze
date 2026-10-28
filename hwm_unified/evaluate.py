"""Closed-loop AntMaze evaluation and offline metrics (spec Sections 9 and 13).

Every high level gets identical starts (same seeds), the same worker, the same
subgoal period and policy forward passes only (no MPC).
"""
from collections import deque

import gymnasium as gym
import numpy as np
import torch

from .model import implicit_transition


def make_env(spec):
    if 'd4rl' in spec:
        from .d4rl_support import D4RLMazeEnv
        return D4RLMazeEnv(spec['d4rl'], topview=spec.get('topview', False))
    import gymnasium_robotics
    gym.register_envs(gymnasium_robotics)
    return gym.make(spec['id'], max_episode_steps=spec['max_episode_steps'], **spec['kwargs'])


def env_specs_from_dataset(dataset):
    out = {}
    for name in ('env_spec', 'eval_env_spec'):
        # Minari keeps both specs as JSON strings in the dataset metadata.
        raw = dataset.storage.metadata.get(name)
        if raw is not None:
            spec = gym.envs.registration.EnvSpec.from_json(raw) if isinstance(raw, str) else raw
            key = 'train' if name == 'env_spec' else 'eval'
            out[key] = {'id': spec.id, 'kwargs': dict(spec.kwargs), 'max_episode_steps': spec.max_episode_steps}
    return out


def geodesic_cells(maze, start_xy, goal_xy):
    """Shortest open-cell path length (meters) between two points, by BFS."""
    grid = np.asarray([[c == 1 for c in row] for row in maze.maze_map])
    start = tuple(maze.cell_xy_to_rowcol(np.asarray(start_xy)))
    goal = tuple(maze.cell_xy_to_rowcol(np.asarray(goal_xy)))
    dist, queue = {start: 0}, deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            return dist[cell] * maze.maze_size_scaling
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cell[0] + dr, cell[1] + dc)
            if 0 <= nxt[0] < grid.shape[0] and 0 <= nxt[1] < grid.shape[1] and not grid[nxt] and nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    return float('nan')


def goal_grid(agent, maze, res=0.25):
    """phi(x, y) on a grid over the maze, for the manifold residual (absolute xy goals only)."""
    low = agent.low
    if low.relative or low.goal_in != 2:
        return None
    rows, cols = len(maze.maze_map), len(maze.maze_map[0])
    corners = np.stack([maze.cell_rowcol_to_xy(np.array([r, c])) for r in (0, rows - 1) for c in (0, cols - 1)])
    half = maze.maze_size_scaling / 2
    lo, hi = corners.min(0) - half, corners.max(0) + half
    xs, ys = np.arange(lo[0], hi[0], res), np.arange(lo[1], hi[1], res)
    xy = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2).astype(np.float32)
    with torch.no_grad():
        return low.phi(torch.as_tensor(xy, device=low.mean.device))


@torch.no_grad()
def run_episode(agent, method, env, seed, cfg, device, start_xy=None, grid=None):
    low = agent.low
    period = cfg.replan_every or cfg.K
    obs, _ = env.reset(seed=seed)
    ant = env.unwrapped.ant_env
    if start_xy is not None:
        # Place the ant (default standing pose, at rest) at a chosen start position.
        qpos = ant.init_qpos.copy()
        qpos[:2] = start_xy
        ant.set_state(qpos, np.zeros_like(ant.init_qvel))
        obs = {'observation': np.concatenate([ant.data.qpos[2:], ant.data.qvel]),
               'achieved_goal': ant.data.qpos[:2].copy(), 'desired_goal': obs['desired_goal']}
        if hasattr(env, 'estimate_xy') and getattr(env, 'topview', False):
            obs['true_xy'], obs['achieved_goal'] = obs['achieved_goal'], env.estimate_xy()
    import time as _time
    t_decide = t_step = 0.0
    to_t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)[None]
    state = lambda o: np.concatenate([o['achieved_goal'], o['observation']])
    # Metrics use the true position; in top-view mode the agent only sees achieved_goal (an image estimate).
    true_pos = lambda o: o.get('true_xy', o['achieved_goal'])
    goal_xy = obs['desired_goal'].copy()
    goal_in = low.task_goal_input(to_t(goal_xy), standing_qpos=np.asarray(ant.init_qpos))
    xy0 = true_pos(obs).copy()
    path, success_t, reach, stride, min_dist = 0.0, None, [], [], np.inf
    trace = []  # (x, y, subgoal x, subgoal y, V(s, g*)) at every high-level decision
    own_err, residual, exact_xy = [], [], None
    g = target_xy = pred_xy = None
    # V(s, g*) above this means the goal is within K steps (reward -1 per step, discounted).
    v_near = -(1 - cfg.discount ** cfg.K) / (1 - cfg.discount)
    handoff_steps = 0
    for t in range(env.spec.max_episode_steps):
        s = low.encode(to_t(state(obs)))
        z_star = low.goal(s, goal_in)
        if t % period == 0:
            if target_xy is not None:
                reach.append(float(np.linalg.norm(obs['achieved_goal'] - target_xy)))
            if pred_xy is not None:
                # The high level's own prediction of where it would be K steps after its last decision.
                own_err.append(float(np.linalg.norm(true_pos(obs) - pred_xy)))
            _t = _time.perf_counter()
            u = method.command(s, method.actor_goal(s, goal_in))
            g = method.subgoal(s, u)
            t_decide += _time.perf_counter() - _t
            sg_xy = method.subgoal_xy(s, u)
            exact_xy = sg_xy is not None
            target_xy = (sg_xy if exact_xy else low.probe_xy(s, g))[0].cpu().numpy()
            pred_xy = low.decode(method.predicted_state(s, u))[0, :2].cpu().numpy() if period == cfg.K else None
            if grid is not None:
                residual.append(float(torch.cdist(g, grid).min()))
            stride.append(float(np.linalg.norm(target_xy - obs['achieved_goal'])))
            trace.append([round(float(v), 3) for v in (*obs['achieved_goal'], *target_xy, float(low.v(s, z_star)))])
        g_t = g
        # handoff 2 is the flat control: the worker always gets the final goal.
        near = getattr(cfg, 'handoff_radius', 0.0) > 0 and np.linalg.norm(obs['achieved_goal'] - goal_xy) < cfg.handoff_radius
        if getattr(cfg, 'handoff', 0) == 2 or (getattr(cfg, 'handoff', 0) and (near or float(low.v(s, z_star)) > v_near)):
            g_t = z_star
            handoff_steps += success_t is None
        prev = true_pos(obs).copy()
        _t = _time.perf_counter()
        a_t = low.act(s, g_t)[0].cpu().numpy()
        t_step += _time.perf_counter() - _t
        obs, _, terminated, truncated, info = env.step(a_t)
        path += float(np.linalg.norm(true_pos(obs) - prev))
        min_dist = min(min_dist, float(np.linalg.norm(true_pos(obs) - goal_xy)))
        if info.get('success') and success_t is None:
            success_t, success_path = t + 1, path
        if terminated or truncated:
            break
    shortest = geodesic_cells(env.unwrapped.maze, xy0, goal_xy)
    return {
        'success': success_t is not None,
        'steps_to_success': success_t,
        'path_efficiency': success_path / max(shortest, 1e-6) if success_t is not None else None,
        'min_goal_distance': min_dist,
        'final_goal_distance': float(np.linalg.norm(true_pos(obs) - goal_xy)),
        'subgoal_miss_m': float(np.mean(reach)) if reach else None,
        'subgoal_reached': float(np.mean(np.asarray(reach) < 0.5)) if reach else None,
        'subgoal_stride_m': float(np.mean(stride)),
        # Subgoal positions are exact for state/command outputs and decoded by the xy probe for latent outputs.
        'subgoal_xy_exact': exact_xy,
        # Own-prediction error (hold-K only): the high level's predicted s_{t+K} for its chosen command vs. reality.
        'own_pred_err_m': float(np.mean(own_err)) if own_err else None,
        # Distance of the latent subgoal to the goal manifold {phi(x, y)} (absolute xy goals only).
        'manifold_residual': float(np.mean(residual)) if residual else None,
        # Fraction of steps before success (or of the whole episode) under handoff.
        'handoff_frac': handoff_steps / (success_t or (t + 1)),
        'goal_xy': [round(float(v), 3) for v in goal_xy],
        'start_xy': [round(float(v), 3) for v in xy0],
        'success_path_m': success_path if success_t is not None else None,
        'ms_per_decision': 1000 * t_decide / max(len(stride), 1),
        'ms_per_step_low': 1000 * t_step / (t + 1),
        'trace': trace,
    }


def evaluate_policy(agent, method_name, spec, cfg, device, episodes=None, seed_offset=10_000):
    env = make_env(spec)
    method = agent.method(method_name)
    grid = goal_grid(agent, env.unwrapped.maze)
    rows = [run_episode(agent, method, env, seed_offset + i, cfg, device, grid=grid)
            for i in range(episodes or cfg.eval_episodes)]
    env.close()
    mean = lambda k: float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None
    return {
        'episodes': len(rows),
        'success_rate': float(np.mean([r['success'] for r in rows])),
        **{k: mean(k) for k in ('path_efficiency', 'min_goal_distance', 'final_goal_distance', 'subgoal_miss_m',
                                'subgoal_reached', 'subgoal_stride_m', 'own_pred_err_m', 'manifold_residual',
                                'handoff_frac')},
        'rows': rows,
    }


@torch.no_grad()
def prediction_stats(agent, data, cfg, horizon=8, n=512, seed=0):
    """Mean and median error (m) of predicting h_{tau+m}, m = 1..horizon, on held-out episodes.

    'implicit': the (f_L, pi_L)^K rollout with hindsight subgoals phi(G(s_{t+mK})). It depends only on the shared low
        level, so it is the same for every high level; each high level without an explicit f_H reports it.
    explicit f_H: chained with posterior commands u = q(.) of the recorded data (the command sees the true future).
    'f_L_open_loop': f_L alone, replaying the recorded actions for mK steps (pure one-step-model error).
    """
    K, low = cfg.K, agent.low
    starts = data.high_idx[data.high_idx + horizon * K <= data.end[data.high_idx]]
    if len(starts) == 0:
        return {}
    gen = torch.Generator(device=data.device).manual_seed(seed)
    starts = starts[torch.randint(len(starts), (min(n, len(starts)),), device=data.device, generator=gen)]
    s0 = data.norm(data.raw[starts])

    def stats(step):
        s, mean, med = s0, [], []
        for m in range(1, horizon + 1):
            nxt = starts + m * K
            s = step(s, m, nxt)
            err = (low.decode(s)[:, :2] - data.raw[nxt, :2]).norm(dim=-1)
            err = torch.nan_to_num(err, nan=1e6, posinf=1e6)
            mean.append(float(err.mean())); med.append(float(err.median()))
        return {'mean_m': mean, 'median_m': med}

    def implicit(s, m, nxt):
        g = low.goal(s, data.goal_input(data.raw[nxt]))
        return implicit_transition(low, s, g, K)

    def open_loop(s, m, nxt):
        for k in range((m - 1) * K, m * K):
            s = low.low_dynamics(s, data.action[starts + k])
        return s

    out = {'implicit': stats(implicit), 'f_L_open_loop': stats(open_loop)}
    for name, hl in agent.highs():
        if not hl.explicit_f_H:
            out[name] = out['implicit']
            continue

        def explicit(s, m, nxt, hl=hl):
            window = (starts + (m - 1) * K)[:, None] + torch.arange(K, device=data.device)
            u, _ = hl.encode_command(data.action[window].reshape(len(starts), -1), s, data.norm(data.raw[nxt]))
            return hl.high_transition(s, u)
        out[name] = stats(explicit)
    return out


def prediction_error(agent, data, cfg, horizon=8, n=512, seed=0):
    """Mean error (m) per high level and diagnostic, m = 1..horizon (see prediction_stats)."""
    return {k: v['mean_m'] for k, v in prediction_stats(agent, data, cfg, horizon, n, seed).items()}


def wall_fraction(spec, xy):
    """Fraction of (x, y) points that fall inside wall cells of a maze spec."""
    env = make_env(spec)
    maze = env.unwrapped.maze
    grid = np.asarray([[c == 1 for c in row] for row in maze.maze_map])
    cells = np.stack([maze.cell_xy_to_rowcol(p) for p in xy])
    inside = (cells >= 0).all(1) & (cells[:, 0] < grid.shape[0]) & (cells[:, 1] < grid.shape[1])
    walls = np.zeros(len(xy), bool)
    walls[inside] = grid[cells[inside, 0], cells[inside, 1]]
    env.close()
    return float(walls.mean())


@torch.no_grad()
def worker_reach(agent, data, spec, cfg, device, n=100, seed=0, radius=0.5):
    """Subgoal reachability of the shared worker from exact held-out dataset states.

    Only cases where s_{t+K} is more than `radius` from s_t are used.
    The simulator is set to a recorded state s_t (qpos = xy + obs[:13], qvel =
    obs[13:]). The worker gets phi(xy of s_{t+K}) as its goal for K steps; it
    succeeds if it ends within `radius` m. Controls: zero actions, and replaying
    the recorded actions, which checks that the state restore is faithful.
    """
    low = agent.low
    # Only non-trivial cases: the target must be more than `radius` away to begin with.
    moved = (data.raw[data.high_idx + cfg.K, :2] - data.raw[data.high_idx, :2]).norm(dim=-1) > radius
    starts = data.high_idx[moved]
    if len(starts) == 0:
        return {'cases': 0}
    gen = torch.Generator(device=data.device).manual_seed(seed)
    starts = starts[torch.randint(len(starts), (min(n, len(starts)),), device=data.device, generator=gen)]
    env = make_env(spec)
    ant = env.unwrapped.ant_env
    out = {'worker': [], 'zero': [], 'replay': []}
    # Lenient worker criteria: closest approach within K steps, and within 2K steps
    # (the goal held fixed), to separate overshoot and slowness from wrong direction.
    closest_k, closest_2k = [], []
    for i in starts.tolist():
        raw, target = data.raw[i].cpu().numpy(), data.raw[i + cfg.K, :2].cpu().numpy()
        goal_in = data.goal_input(data.raw[i + cfg.K])[None].to(device)
        for mode in out:
            env.reset(seed=seed)
            ant.set_state(np.concatenate([raw[:2], raw[2:15]]), raw[15:])
            best_k = best_2k = np.inf
            for k in range(2 * cfg.K if mode == 'worker' else cfg.K):
                xy = env.estimate_xy() if getattr(env, 'topview', False) else ant.data.qpos[:2].copy()
                s = low.encode(torch.as_tensor(np.concatenate([xy, ant.data.qpos[2:], ant.data.qvel]),
                                               dtype=torch.float32, device=device)[None])
                if mode == 'worker':
                    a = low.act(s, low.goal(s, goal_in))[0].cpu().numpy()
                elif mode == 'replay':
                    a = data.action[i + k].cpu().numpy()
                else:
                    a = np.zeros(8, np.float32)
                env.step(a)
                d = float(np.linalg.norm(ant.data.qpos[:2] - target))
                best_2k = min(best_2k, d)
                if k < cfg.K:
                    best_k = min(best_k, d)
                if k == cfg.K - 1:
                    out[mode].append(d)
            if mode == 'worker':
                closest_k.append(best_k)
                closest_2k.append(best_2k)
    env.close()
    w, z, r = (np.asarray(out[m]) for m in ('worker', 'zero', 'replay'))
    return {'cases': len(w), 'reached': float((w < radius).mean()), 'zero_reached': float((z < radius).mean()),
            'replay_reached': float((r < radius).mean()),
            'reached_anytime_K': float((np.asarray(closest_k) < radius).mean()),
            'reached_within_2K': float((np.asarray(closest_2k) < radius).mean()),
            'closest_m': float(np.mean(closest_k)),
            'final_dist_m': float(w.mean()), 'zero_final_dist_m': float(z.mean()), 'replay_final_dist_m': float(r.mean())}
