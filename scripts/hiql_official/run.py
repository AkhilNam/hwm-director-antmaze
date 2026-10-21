"""Validation: the official HIQL implementation (OGBench, impls/agents/hiql.py) on our Minari data.

The agent, its default config and its HGCDataset sampler are used unmodified. This driver only
(1) converts Minari episodes into OGBench's flat dataset format, and (2) evaluates in the same
gymnasium-robotics maze layout as hwm_unified, with HIQL's usual per-step policy queries.
Goals must be full states for this agent, so the eval goal is the ant's standing reset pose
placed at the target (x, y) with zero velocity, as OGBench does for AntMaze goal observations.

    python run.py --dataset-id D4RL/antmaze/medium-diverse-v1 --steps 1000000 --out /vol/runs/hiql_medium
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OGBENCH = os.environ.get('OGBENCH_DIR', '/ogbench')
sys.path.insert(0, f'{OGBENCH}/impls')
sys.path.insert(0, os.environ.get('HWM_SRC', '/root'))


def to_ogbench(episodes):
    obs, nxt, act, term = [], [], [], []
    for ep in episodes:
        s, a = ep['states'], ep['actions']
        obs.append(s[:-1]); nxt.append(s[1:]); act.append(a)
        t = np.zeros(len(a), np.float32); t[-1] = 1.0; term.append(t)
    return {'observations': np.concatenate(obs), 'next_observations': np.concatenate(nxt),
            'actions': np.concatenate(act), 'terminals': np.concatenate(term)}


def evaluate(agent, spec, episodes, seed_offset=10_000):
    import jax
    from hwm_unified.evaluate import make_env
    env = make_env(spec)
    ant = env.unwrapped.ant_env
    rows, key = [], jax.random.PRNGKey(0)
    for i in range(episodes):
        o, _ = env.reset(seed=seed_offset + i)
        init_qpos = np.asarray(ant.init_qpos).copy()
        goal = np.concatenate([o['desired_goal'], init_qpos[2:15], np.zeros(14)]).astype(np.float32)
        success, min_dist = False, np.inf
        for t in range(env.spec.max_episode_steps):
            s = np.concatenate([o['achieved_goal'], o['observation']]).astype(np.float32)
            key, sub = jax.random.split(key)
            a = np.asarray(agent.sample_actions(observations=s, goals=goal, seed=sub, temperature=0.0))
            o, _, term, trunc, info = env.step(np.clip(a, -1, 1))
            min_dist = min(min_dist, float(np.linalg.norm(o['achieved_goal'] - o['desired_goal'])))
            success = success or bool(info.get('success'))
            if term or trunc:
                break
        rows.append({'success': success, 'min_goal_distance': min_dist})
    env.close()
    return {'episodes': len(rows), 'success_rate': float(np.mean([r['success'] for r in rows])),
            'min_goal_distance': float(np.mean([r['min_goal_distance'] for r in rows]))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-id', required=True)
    p.add_argument('--steps', type=int, default=1_000_000)
    p.add_argument('--eval-every', type=int, default=250_000)
    p.add_argument('--eval-episodes', type=int, default=50)
    p.add_argument('--trim-after-goal', type=int, default=-1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    from agents import agents
    from agents.hiql import get_config
    from utils.datasets import Dataset, HGCDataset
    from hwm_unified.data import load_episodes, trim_after_goal
    from hwm_unified.evaluate import wall_fraction

    commit = subprocess.run(['git', '-C', OGBENCH, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    episodes, specs = load_episodes(a.dataset_id)
    episodes, trim = trim_after_goal(episodes, a.trim_after_goal)
    xy = np.concatenate([ep['states'][::50, :2] for ep in episodes])
    maps = {k: (0.0 if 'd4rl' in v else wall_fraction(v, xy)) for k, v in specs.items()}
    layout = min(maps, key=lambda k: (round(maps[k], 3), k != 'eval'))

    config = get_config()
    data = to_ogbench(episodes)
    train = HGCDataset(Dataset.create(**data), config)
    ex = train.sample(1)
    agent = agents['hiql'].create(a.seed, ex['observations'], ex['actions'], config)
    meta = {'ogbench_commit': commit, 'dataset_id': a.dataset_id, 'trim': trim, 'maze_check': maps,
            'evaluated_layout': layout, 'hiql_config': config.to_dict(), 'transitions': int(len(data['actions']))}
    (out / 'meta.json').write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != 'hiql_config'}), flush=True)

    tic = time.time()
    for step in range(1, a.steps + 1):
        agent, info = agent.update(train.sample(config['batch_size']))
        if step % 10_000 == 0:
            print(json.dumps({'step': step, 'sps': 10_000 / (time.time() - tic),
                              **{k: float(v) for k, v in info.items() if np.ndim(v) == 0}}), flush=True)
            tic = time.time()
        if step % a.eval_every == 0 or step == a.steps:
            res = {'step': step, **evaluate(agent, specs[layout], a.eval_episodes)}
            print('EVAL', json.dumps(res), flush=True)
            with open(out / 'eval.jsonl', 'a') as f:
                f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
