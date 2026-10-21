"""All Section 9.5 metrics for one checkpoint, for Director and HWM.

    python -m hwm_unified.full_eval runs/x/step_0300000.pt --episodes 100 --replan-every 1 --out runs/x/full_eval_r1.json

1. success rate                (fixed D4RL start -> goal, same seeds for both methods)
2. path efficiency             path length to success / geodesic shortest reachable path
3. subgoal validity            subgoal within 0.5 m of a K-step future in the data from within 1 m (G_D(h))
4. subgoal reachability        worker within 0.5 m of the subgoal after K steps (in episodes), plus the
                               restored-state worker test
5. long-horizon prediction     error of h_{tau+m}, m = 1..8, on held-out episodes (mean and median)
6. OOD sensitivity             success from starts in every open cell, split by dataset coverage
7. compute cost                parameters per component, ms per high-level decision and per low-level step
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import OfflineData, load_episodes, split_episodes, trim_after_goal
from .evaluate import make_env, prediction_error, run_episode, worker_reach
from .metrics import Geodesic, SubgoalSupport, cell_coverage, parameter_counts
from .train import load_agent, pick_device


@torch.no_grad()
def prediction_stats(agent, data, cfg, horizon=8, n=512):
    """Mean and median error (m) of h_{tau+m}; the median is robust to a few runaway rollouts."""
    K, low = cfg.K, agent.low
    starts = data.high_idx[data.high_idx + horizon * K <= data.end[data.high_idx]]
    g = torch.Generator(device=data.device).manual_seed(0)
    starts = starts[torch.randint(len(starts), (min(n, len(starts)),), device=data.device, generator=g)]
    out = {}
    for name in ('director', 'hwm'):
        method, s, mean, med = agent.method(name), data.norm(data.raw[starts]), [], []
        for m in range(1, horizon + 1):
            nxt = starts + m * K
            if name == 'director':
                s = method.high_transition(s, low.phi(data.goal_input(data.raw[nxt])))
            else:
                window = (starts + (m - 1) * K)[:, None] + torch.arange(K, device=data.device)
                u, _ = method.encode_command(data.action[window].reshape(len(starts), -1),
                                             s, data.norm(data.raw[nxt]))
                s = method.high_transition(s, u)
            err = (low.decode(s)[:, :2] - data.raw[nxt, :2]).norm(dim=-1)
            err = torch.nan_to_num(err, nan=1e6, posinf=1e6)
            mean.append(float(err.mean())); med.append(float(err.median()))
        out[name] = {'mean_m': mean, 'median_m': med}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--replan-every', type=int, default=None)
    p.add_argument('--ood-per-cell', type=int, default=3)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    device = pick_device('auto')
    agent, cfg, ckpt = load_agent(a.checkpoint, device)
    agent.eval()
    if a.replan_every is not None:
        cfg.replan_every = a.replan_every
    run = Path(a.checkpoint).parent
    specs = json.loads((run / 'env_specs.json').read_text())
    layout = json.loads((run / 'maze_check.json').read_text()).get('evaluated', 'train')
    spec = specs[layout]

    episodes, _ = load_episodes(cfg.dataset_id, getattr(cfg, 'obs', 'state'))
    episodes, _ = trim_after_goal(episodes, getattr(cfg, 'trim_after_goal', -1))
    train_eps, val_eps = split_episodes(episodes, cfg.val_fraction, getattr(cfg, 'split_seed', cfg.seed))
    norm = (agent.low.mean.cpu().numpy(), agent.low.std.cpu().numpy())
    train = OfflineData(train_eps, cfg, device, normalizer=norm)
    val = OfflineData(val_eps, cfg, device, normalizer=norm)

    env = make_env(spec)
    maze = env.unwrapped.maze
    geo = Geodesic(maze)
    support = SubgoalSupport(train, cfg.K)
    coverage = cell_coverage(train, maze)
    grid = np.asarray([[c == 1 for c in row] for row in maze.maze_map])
    open_cells = [(r, c) for r in range(grid.shape[0]) for c in range(grid.shape[1]) if not grid[r, c]]
    cov_vals = np.array([coverage.get(rc, 0) for rc in open_cells])
    lo_cut, hi_cut = np.percentile(cov_vals, [33, 67])

    result = {'checkpoint': a.checkpoint, 'step': ckpt['step'], 'layout': layout, 'K': cfg.K,
              'replan_every': cfg.replan_every or cfg.K, 'handoff': getattr(cfg, 'handoff', 0),
              'parameters': parameter_counts(agent),
              'prediction_error': prediction_stats(agent, val, cfg),
              'worker_reach_heldout': worker_reach(agent, val, spec, cfg, device, n=300)}
    for name in ('director', 'hwm'):
        method = agent.method(name)
        rows = [run_episode(agent, method, env, 10_000 + i, cfg, device) for i in range(a.episodes)]
        eff, valid_frac, valid_d = [], [], []
        for r in rows:
            if r['success']:
                shortest = geo.distance(r['start_xy'], r['goal_xy'])
                if np.isfinite(shortest) and shortest > 0:
                    eff.append(r['success_path_m'] / shortest)
            tr = np.asarray(r['trace'])
            ok, d = support.check(tr[:, :2], tr[:, 2:4])
            valid_frac.append(ok.mean()); valid_d.append(np.median(d[np.isfinite(d)]) if np.isfinite(d).any() else np.inf)
        # OOD sensitivity: starts in every open cell (except the goal's), grouped by data coverage.
        goal_cell = tuple(maze.cell_xy_to_rowcol(np.asarray(rows[0]['goal_xy'])))
        ood = {'low': [], 'mid': [], 'high': []}
        rng = np.random.default_rng(0)
        for (r_, c_), cv in zip(open_cells, cov_vals):
            if (r_, c_) == goal_cell:
                continue
            center = maze.cell_rowcol_to_xy(np.array([r_, c_]))
            band = 'low' if cv <= lo_cut else ('high' if cv >= hi_cut else 'mid')
            for k in range(a.ood_per_cell):
                start = center + rng.uniform(-1, 1, 2)
                ood[band].append(run_episode(agent, method, env, 20_000 + 97 * r_ + 7 * c_ + k, cfg, device, start_xy=start)['success'])
        result[name] = {
            'success_rate': float(np.mean([r['success'] for r in rows])),
            'path_efficiency_mean': float(np.mean(eff)) if eff else None,
            'path_efficiency_median': float(np.median(eff)) if eff else None,
            'subgoal_validity': float(np.mean(valid_frac)),
            'subgoal_support_dist_median_m': float(np.median(valid_d)),
            'subgoal_reached_in_episode': float(np.mean([r['subgoal_reached'] for r in rows if r['subgoal_reached'] is not None])),
            'subgoal_stride_m': float(np.mean([r['subgoal_stride_m'] for r in rows])),
            'handoff_frac': float(np.mean([r['handoff_frac'] for r in rows])),
            'ood_success_by_coverage': {k: (float(np.mean(v)) if v else None) for k, v in ood.items()},
            'ood_episodes': {k: len(v) for k, v in ood.items()},
            'ms_per_decision': float(np.mean([r['ms_per_decision'] for r in rows])),
            'ms_per_step_low': float(np.mean([r['ms_per_step_low'] for r in rows])),
        }
        print(name, json.dumps(result[name]), flush=True)
    env.close()
    Path(a.out).write_text(json.dumps(result, indent=2))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
