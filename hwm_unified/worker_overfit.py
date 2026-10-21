"""Worker reachability on training-episode vs held-out states, across checkpoints.

If train-state reach holds while held-out reach falls as training goes on, the
worker is overfitting.

    python -m hwm_unified.worker_overfit runs/x/step_0100000.pt runs/x/step_0500000.pt --out runs/x/overfit.json
"""
import argparse
import json
from pathlib import Path

from .data import OfflineData, load_episodes, split_episodes
from .evaluate import worker_reach
from .train import load_agent, pick_device


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('checkpoints', nargs='+')
    p.add_argument('--n', type=int, default=300)
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    device = pick_device('auto')
    results, episodes = {}, None
    for path in args.checkpoints:
        agent, cfg, ckpt = load_agent(path, device)
        agent.eval()
        if episodes is None:
            episodes, _ = load_episodes(cfg.dataset_id, getattr(cfg, 'obs', 'state'))
            train_eps, val_eps = split_episodes(episodes, cfg.val_fraction, getattr(cfg, 'split_seed', cfg.seed))
        norm = (agent.low.mean.cpu().numpy(), agent.low.std.cpu().numpy())
        run = Path(path).parent
        layout = json.loads((run / 'maze_check.json').read_text()).get('evaluated', 'train')
        spec = json.loads((run / 'env_specs.json').read_text())[layout]
        row = {}
        for name, eps in (('train_states', train_eps), ('heldout_states', val_eps)):
            data = OfflineData(eps, cfg, device, normalizer=norm)
            row[name] = worker_reach(agent, data, spec, cfg, device, n=args.n)
        results[f"step_{ckpt['step']}"] = row
        print(ckpt['step'], json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
