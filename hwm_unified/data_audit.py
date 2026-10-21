"""How much of each episode is the expert hovering at its own goal?

    python -m hwm_unified.data_audit [--keep 25]
"""
import argparse
import json

import numpy as np

from .data import load_episodes, trim_after_goal


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-id', default='D4RL/antmaze/umaze-v1')
    p.add_argument('--keep', type=int, default=25)
    args = p.parse_args(argv)
    eps, _ = load_episodes(args.dataset_id)
    first, lengths = [], []
    for ep in eps:
        hit = np.flatnonzero(np.linalg.norm(ep['states'][:, :2] - ep['desired_goal'], axis=-1) < 0.45)
        first.append(int(hit[0]) if len(hit) else -1)
        lengths.append(len(ep['actions']))
    first, lengths = np.asarray(first), np.asarray(lengths)
    reached = first >= 0
    _, info = trim_after_goal(eps, args.keep)
    goals = np.stack([ep['desired_goal'][0] for ep in eps if 'desired_goal' in ep])
    print(json.dumps({
        'episodes': len(eps), 'reached_own_goal': float(reached.mean()),
        'first_reach_step_median': float(np.median(first[reached])),
        'episode_length_median': float(np.median(lengths)),
        'goal_xy_spread_std': goals.std(0).round(3).tolist(),
        'trim': info,
    }, indent=2))


if __name__ == '__main__':
    main()
