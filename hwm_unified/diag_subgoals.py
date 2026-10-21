"""Where do each method's subgoals point, compared with where the data went?

On held-out states, compares the (x, y) displacement of
    director          manager subgoal                     phi^-1(pi_H(h, g*))
    hwm_actor         HWM subgoal                         G(f_H(h, pi_H(h, g*)))
    hwm_oracle_cmd    HWM with the true command           G(f_H(h, q(a_{t:t+K})))
against the recorded displacement s_{t+K} - s_t. The final goal g* is the
episode's own final position, so the data really was heading there.

    python -m hwm_unified.diag_subgoals runs/x/last.pt
"""
import argparse
import json

import numpy as np
import torch

from .data import OfflineData, load_episodes, split_episodes
from .train import load_agent, pick_device


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('--n', type=int, default=2000)
    args = p.parse_args(argv)
    device = pick_device('auto')
    agent, cfg, _ = load_agent(args.checkpoint, device)
    agent.eval()
    episodes, _ = load_episodes(cfg.dataset_id, getattr(cfg, 'obs', 'state'))
    _, val_eps = split_episodes(episodes, cfg.val_fraction, getattr(cfg, 'split_seed', cfg.seed))
    low = agent.low
    data = OfflineData(val_eps, cfg, device, normalizer=(low.mean.cpu().numpy(), low.std.cpu().numpy()))

    gen = torch.Generator(device=device).manual_seed(0)
    i = data.high_idx[torch.randint(len(data.high_idx), (args.n,), device=device, generator=gen)]
    h = data.norm(data.raw[i])
    xy0, true_dxy = data.raw[i, :2], data.raw[i + cfg.K, :2] - data.raw[i, :2]
    z_star = low.task_goal(data.raw[data.end[i], :2])
    to_xy = lambda z: low.xy_probe(z) * low.std[:2] + low.mean[:2]

    window = i[:, None] + torch.arange(cfg.K, device=device)
    u_true, _ = agent.hwm.encode_command(data.action[window].reshape(len(i), -1), h, data.norm(data.raw[i + cfg.K]))
    u_actor = agent.hwm.command(h, z_star)
    preds = {
        'director': to_xy(agent.director.command(h, z_star)) - xy0,
        'hwm_actor': low.decode(agent.hwm.high_transition(h, u_actor))[:, :2] - xy0,
        'hwm_oracle_cmd': low.decode(agent.hwm.high_transition(h, u_true))[:, :2] - xy0,
    }
    moving = true_dxy.norm(dim=-1) > 0.3
    out = {'cases': int(moving.sum()), 'true_stride_m': float(true_dxy[moving].norm(dim=-1).mean())}
    for name, d in preds.items():
        d, t = d[moving], true_dxy[moving]
        cos = torch.nn.functional.cosine_similarity(d, t, dim=-1)
        out[name] = {'stride_m': float(d.norm(dim=-1).mean()), 'cos_to_data': float(cos.mean()),
                     'frac_cos_gt_0.7': float((cos > 0.7).float().mean()),
                     'endpoint_err_m': float((d - t).norm(dim=-1).mean())}
    spread = (u_true - u_true.mean(0)).norm(dim=-1).mean()
    out['hwm_command'] = {'actor_to_true_dist': float((u_actor - u_true).norm(dim=-1).mean()),
                          'true_command_spread': float(spread),
                          'actor_command_norm': float(u_actor.norm(dim=-1).mean()),
                          'true_command_norm': float(u_true.norm(dim=-1).mean())}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
