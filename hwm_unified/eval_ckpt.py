"""Evaluate a saved checkpoint without training.

    python -m hwm_unified.eval_ckpt runs/umaze_s0/last.pt --episodes 50 [--replan-every 1]
"""
import argparse
import json
from pathlib import Path

from .evaluate import evaluate_policy
from .train import load_agent, pick_device


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--replan-every', type=int, default=None)
    parser.add_argument('--methods', default=None, help='comma-separated high levels (default: all in the checkpoint)')
    parser.add_argument('--handoff', type=int, default=None)
    parser.add_argument('--handoff-radius', type=float, default=None)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--out', default=None, help='JSON file for the summary (default: next to the checkpoint)')
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    agent, cfg, ckpt = load_agent(args.checkpoint, device)
    agent.eval()
    if args.replan_every is not None:
        cfg.replan_every = args.replan_every
    if args.handoff is not None:
        cfg.handoff = args.handoff
    if args.handoff_radius is not None:
        cfg.handoff_radius = args.handoff_radius
    run = Path(args.checkpoint).parent
    specs = json.loads((run / 'env_specs.json').read_text())
    layout = json.loads((run / 'maze_check.json').read_text()).get('evaluated', 'train')

    summary = {'checkpoint': args.checkpoint, 'step': ckpt['step'], 'layout': layout,
               'replan_every': cfg.replan_every or cfg.K}
    for name in (args.methods.split(',') if args.methods else cfg.high_names):
        res = evaluate_policy(agent, name, specs[layout], cfg, device, episodes=args.episodes)
        summary[name] = {k: v for k, v in res.items() if k != 'rows'}
        summary[name + '_rows'] = res['rows']
        print(name, json.dumps(summary[name]))
    summary['handoff'] = getattr(cfg, 'handoff', 0)
    out = Path(args.out) if args.out else run / f"eval_step{ckpt['step']}_replan{summary['replan_every']}_handoff{summary['handoff']}.json"
    out.write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
