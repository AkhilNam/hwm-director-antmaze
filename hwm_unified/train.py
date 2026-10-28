"""Train the shared low level and any set of high levels together on one offline dataset.

All high levels (--high-levels, names in model.HIGH_PRESETS) consume identical batches and identical advantage
weights; stop-gradients keep each high level from touching shared weights.

    python -m hwm_unified.train --run-dir runs/umaze_s0 --steps 300000
    python -m hwm_unified.train --run-dir runs/x --stage high --low-checkpoint ... --high-levels director,m1,m2,m2w,m3,hwm
    python -m hwm_unified.train --run-dir runs/hiql --preset hiql --dataset-id d4rl:antmaze-medium-diverse-v2
"""
import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import PRESETS, Config
from .data import OfflineData, load_episodes, split_episodes, synthetic_episodes, trim_after_goal
from .evaluate import env_specs_from_dataset, evaluate_policy, prediction_error, wall_fraction, worker_reach
from .losses import total_loss
from .model import Agent, upgrade_state_dict


def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def soft_update(target, source, tau):
    with torch.no_grad():
        for t, s in zip(target.parameters(), source.parameters()):
            t.lerp_(s, tau)


def trainable(agent, cfg):
    """Parameters optimized in this stage."""
    if cfg.stage == 'low':
        return list(agent.low.parameters())
    if cfg.stage == 'high':
        return [p for _, hl in agent.highs() for p in hl.parameters()]
    return list(agent.parameters())


def save(path, agent, opt, step, cfg):
    torch.save({'agent': agent.state_dict(), 'opt': opt.state_dict(), 'step': step, 'config': cfg.to_dict()}, path)


def load_agent(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**ckpt['config'])
    agent = Agent(cfg, torch.zeros(29), torch.ones(29)).to(device)
    agent.load_state_dict(upgrade_state_dict(ckpt['agent']))
    return agent, cfg, ckpt


def log_line(path, row):
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--synthetic', action='store_true', help='tiny random-walk data, for smoke tests')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--preset', choices=sorted(PRESETS), default=None,
                        help='whole-algorithm settings applied before explicit flags')
    to_bool = lambda x: {'1': True, 'true': True, '0': False, 'false': False}[x.lower()]
    for f in dataclasses.fields(Config):
        kind = {'int': int, 'float': float, 'str': str, 'bool': to_bool}.get(getattr(f.type, '__name__', f.type))
        if kind is not None:
            parser.add_argument('--' + f.name.replace('_', '-'), type=kind, default=None)
    args = parser.parse_args(argv)
    values = dict(PRESETS[args.preset]) if args.preset else {}
    values.update({f.name: getattr(args, f.name) for f in dataclasses.fields(Config)
                   if getattr(args, f.name, None) is not None})
    cfg = Config(**values)

    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = pick_device(cfg.device)

    if args.synthetic:
        episodes, specs = synthetic_episodes(), None
    else:
        episodes, specs = load_episodes(cfg.dataset_id, cfg.obs)
        (run / 'env_specs.json').write_text(json.dumps(specs, indent=2))
    episodes, trim = trim_after_goal(episodes, cfg.trim_after_goal)
    print('trim:', trim)
    (run / 'trim.json').write_text(json.dumps(trim))
    train_eps, val_eps = split_episodes(episodes, cfg.val_fraction, cfg.split_seed)
    low_ckpt = None
    if cfg.stage == 'high':
        assert cfg.low_checkpoint, '--stage high needs --low-checkpoint'
        low_ckpt = torch.load(cfg.low_checkpoint, map_location=device, weights_only=False)
        low_cfg = low_ckpt['config']
        for key in ('dataset_id', 'obs', 'val_fraction', 'split_seed', 'trim_after_goal', 'discount', 'K', 'goal_input', 'goal_dim',
                    'hidden', 'layers', 'goal_rep', 'normalize_obs', 'target_phi', 'policy_std', 'low_goal_offset'):
            assert low_cfg.get(key, getattr(Config, key, None)) == getattr(cfg, key), f'{key} differs from the low-level checkpoint'
    normalizer = None
    if low_ckpt is not None:
        normalizer = (low_ckpt['agent']['low.mean'].cpu().numpy(), low_ckpt['agent']['low.std'].cpu().numpy())
    train = OfflineData(train_eps, cfg, device, normalizer=normalizer)
    # val_fraction=0 (HIQL trains on every episode): diagnostics then run on training episodes.
    val = OfflineData(val_eps, cfg, device, normalizer=train.normalizer) if val_eps else train
    print(f'train {len(train_eps)} episodes / {train.n} states, val {len(val_eps)} episodes, device {device}')

    if specs:
        # Which maze layout does the data actually live in? The correct map has
        # (almost) no dataset positions inside its walls.
        xy = train.raw[::50, :2].cpu().numpy()
        maps = {name: (0.0 if 'd4rl' in spec else wall_fraction(spec, xy)) for name, spec in specs.items()}
        print('dataset xy inside walls:', maps)
        if cfg.eval_env == 'auto':
            # Fewest dataset positions inside walls; on a tie (same walls, e.g. Medium/Large,
            # where only the start/goal cells differ) prefer the dataset's standard eval layout.
            cfg.eval_env = min(maps, key=lambda k: (round(maps[k], 3), k != 'eval'))
        print('evaluating in maze layout:', cfg.eval_env)
        (run / 'maze_check.json').write_text(json.dumps({**maps, 'evaluated': cfg.eval_env}, indent=2))

    agent = Agent(cfg, *train.normalizer).to(device)
    if low_ckpt is not None:
        low_state = {k[len('low.'):]: v for k, v in low_ckpt['agent'].items() if k.startswith('low.')}
        agent.low.load_state_dict(low_state)
        print(f"loaded frozen low level from {cfg.low_checkpoint} (step {low_ckpt['step']})")
    start = 0
    last = run / 'last.pt'
    if args.resume and last.exists():
        ckpt = torch.load(last, map_location=device, weights_only=False)
        agent.load_state_dict(upgrade_state_dict(ckpt['agent']))
        start = ckpt['step']
    if cfg.stage == 'high':
        agent.low.requires_grad_(False)
    opt = torch.optim.Adam([p for p in trainable(agent, cfg) if p.requires_grad], lr=cfg.lr)
    if start:
        opt.load_state_dict(ckpt['opt'])
        print(f'resumed at step {start}')
    (run / 'config.json').write_text(json.dumps(cfg.to_dict(), indent=2))

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    tic = time.time()
    for step in range(start + 1, cfg.steps + 1):
        loss, metrics = total_loss(agent, train.sample(gen), cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if cfg.stage != 'high':
            soft_update(agent.low.target_value, agent.low.value, cfg.tau)
            if agent.low.target_phi is not None:
                soft_update(agent.low.target_phi, agent.low.phi, cfg.tau)

        if step % cfg.log_every == 0 or step == cfg.steps:
            row = {'step': step, 'sps': cfg.log_every / (time.time() - tic),
                   **{k: float(v.detach()) for k, v in metrics.items()}}
            tic = time.time()
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))
            log_line(run / 'train.jsonl', row)
        if step % cfg.save_every == 0 or step == cfg.steps:
            save(last, agent, opt, step, cfg)
            save(run / f'step_{step:07d}.pt', agent, opt, step, cfg)
        if step % cfg.eval_every == 0 or step == cfg.steps:
            evaluate(agent, cfg, specs, val, device, step, run)


def evaluate(agent, cfg, specs, val, device, step, run):
    agent.eval()
    row = {'step': step}
    if cfg.stage == 'low':
        # The high levels are untrained in Step 1; check the shared pieces only.
        pe = prediction_error(agent, val, cfg)
        row['prediction_error_m'] = {k: pe[k] for k in ('implicit', 'f_L_open_loop') if k in pe}
        if specs:
            row['worker'] = worker_reach(agent, val, specs[cfg.eval_env], cfg, device)
        agent.train()
        print('EVAL', json.dumps(row))
        log_line(run / 'eval.jsonl', row)
        return
    row['prediction_error_m'] = prediction_error(agent, val, cfg)
    if specs:
        spec = specs[cfg.eval_env]
        row['worker'] = worker_reach(agent, val, spec, cfg, device)
        for name in cfg.high_names:
            res = evaluate_policy(agent, name, spec, cfg, device)
            row[name] = {k: v for k, v in res.items() if k != 'rows'}
            log_line(run / f'episodes_{name}.jsonl', {'step': step, 'rows': res['rows']})
    agent.train()
    print('EVAL', json.dumps(row))
    log_line(run / 'eval.jsonl', row)


if __name__ == '__main__':
    main()
