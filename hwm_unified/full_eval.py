"""All Section 9.5 metrics (spec Section 13) for one checkpoint, for every high level in it.

    python -m hwm_unified.full_eval runs/x/step_0300000.pt --episodes 100 --replan-every 1 --out runs/x/full_eval_r1.json

1. success rate                (fixed D4RL start -> goal, same seeds for both methods)
2. path efficiency             path length to success / geodesic shortest reachable path
3. subgoal validity            subgoal within 0.5 m of a K-step future in the data from within 1 m (G_D(h))
4. subgoal reachability        worker within 0.5 m of the subgoal after K steps (in episodes), plus the
                               restored-state worker test
5. long-horizon prediction     error of h_{tau+m}, m = 1..8, on held-out episodes (mean and median), plus each high
                               level's own-prediction error for the commands it chooses (hold-K runs)
6. OOD sensitivity             success from starts in every open cell, split by dataset coverage
7. compute cost                parameters per component, ms per high-level decision and per low-level step
8. manifold residual           distance of latent subgoals to {phi(x, y)} (absolute xy goals only)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import OfflineData, load_episodes, split_episodes, trim_after_goal
from .evaluate import goal_grid, make_env, prediction_stats, run_episode, worker_reach
from .metrics import Geodesic, SubgoalSupport, cell_coverage, parameter_counts
from .train import load_agent, pick_device


def mean_of(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(vals)) if vals else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--replan-every', type=int, default=None)
    p.add_argument('--handoff', type=int, default=None, help='override the near-goal handoff (0 off, 1 on, 2 flat)')
    p.add_argument('--handoff-radius', type=float, default=None)
    p.add_argument('--ood-per-cell', type=int, default=3)
    p.add_argument('--methods', default=None, help='comma-separated high levels (default: all in the checkpoint)')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    device = pick_device('auto')
    agent, cfg, ckpt = load_agent(a.checkpoint, device)
    agent.eval()
    if a.replan_every is not None:
        cfg.replan_every = a.replan_every
    if a.handoff is not None:
        cfg.handoff = a.handoff
    if a.handoff_radius is not None:
        cfg.handoff_radius = a.handoff_radius
    run = Path(a.checkpoint).parent
    specs = json.loads((run / 'env_specs.json').read_text())
    layout = json.loads((run / 'maze_check.json').read_text()).get('evaluated', 'train')
    spec = specs[layout]

    episodes, _ = load_episodes(cfg.dataset_id, getattr(cfg, 'obs', 'state'))
    episodes, _ = trim_after_goal(episodes, getattr(cfg, 'trim_after_goal', -1))
    train_eps, val_eps = split_episodes(episodes, cfg.val_fraction, getattr(cfg, 'split_seed', cfg.seed))
    norm = (agent.low.mean.cpu().numpy(), agent.low.std.cpu().numpy())
    train = OfflineData(train_eps, cfg, device, normalizer=norm)
    val = OfflineData(val_eps, cfg, device, normalizer=norm) if val_eps else train

    env = make_env(spec)
    maze = env.unwrapped.maze
    geo = Geodesic(maze)
    support = SubgoalSupport(train, cfg.K)
    coverage = cell_coverage(train, maze)
    grid = np.asarray([[c == 1 for c in row] for row in maze.maze_map])
    open_cells = [(r, c) for r in range(grid.shape[0]) for c in range(grid.shape[1]) if not grid[r, c]]
    cov_vals = np.array([coverage.get(rc, 0) for rc in open_cells])
    lo_cut, hi_cut = np.percentile(cov_vals, [33, 67])

    grid = goal_grid(agent, maze)
    # The effective config, including defaults filled in at load time (e.g. handoff_radius for old checkpoints).
    result = {'checkpoint': a.checkpoint, 'step': ckpt['step'], 'layout': layout, 'K': cfg.K, 'config': cfg.to_dict(),
              'replan_every': cfg.replan_every or cfg.K, 'handoff': getattr(cfg, 'handoff', 0),
              'parameters': parameter_counts(agent),
              'prediction_error': prediction_stats(agent, val, cfg),
              'worker_reach_heldout': worker_reach(agent, val, spec, cfg, device, n=300)}
    for name in (a.methods.split(',') if a.methods else cfg.high_names):
        method = agent.method(name)
        rows = [run_episode(agent, method, env, 10_000 + i, cfg, device, grid=grid) for i in range(a.episodes)]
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
            'subgoal_xy_exact': bool(rows[0]['subgoal_xy_exact']),
            'own_pred_err_m': mean_of(rows, 'own_pred_err_m'),
            'manifold_residual': mean_of(rows, 'manifold_residual'),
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
