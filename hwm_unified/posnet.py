"""Position estimator for the top-view setting (ρ = state estimator, Eq. 26): 64×64 image → ant (x, y).

Trained on training-split renders with the simulator positions as labels, scored on held-out episodes. Writes
the estimator and its predictions for every dataset state (aligned with episodes_from_d4rl order):

    python -m hwm_unified.posnet antmaze-medium-diverse-v2 --steps 20000
"""
import argparse
import json
import os

import numpy as np
import torch
from torch import nn

ROOT = '/vol/topview'


class PosNet(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer('center', torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32))
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GELU())
        self.conv = nn.Sequential(c(3, 32), c(32, 64), c(64, 64), c(64, 128))     # 64 -> 4
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 16, 256), nn.GELU(), nn.Linear(256, 2))

    def forward(self, img_uint8):
        x = img_uint8.float().permute(0, 3, 1, 2) / 255.0
        return self.head(self.conv(x)) * self.scale + self.center

    @torch.no_grad()
    def predict(self, imgs, device, batch=4096):
        out = []
        for i in range(0, len(imgs), batch):
            out.append(self(torch.as_tensor(np.asarray(imgs[i:i + batch]), device=device)).cpu().numpy())
        return np.concatenate(out)


def load_posnet(name, device='cpu'):
    ck = torch.load(f'{ROOT}/{name}/posnet.pt', map_location=device, weights_only=False)
    net = PosNet(ck['center'], ck['scale']).to(device)
    net.load_state_dict(ck['state_dict'])
    return net.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=256)
    a = p.parse_args()
    from .d4rl_support import episodes_from_d4rl
    from .data import split_episodes
    from .topview import load_images
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    eps = episodes_from_d4rl(a.name)
    lens = [len(e['states']) for e in eps]
    xy = np.concatenate([e['states'][:, :2] for e in eps]).astype(np.float32)
    imgs = load_images(a.name, len(xy))
    # Same episode split as training (split_seed 0, 5% validation).
    starts = np.cumsum([0] + lens[:-1])
    order = {id(e): k for k, e in enumerate(eps)}
    train_eps, val_eps = split_episodes(eps, 0.05, 0)
    idx = lambda es: np.concatenate([np.arange(starts[order[id(e)]], starts[order[id(e)]] + lens[order[id(e)]]) for e in es])
    tr, va = idx(train_eps), idx(val_eps)
    net = PosNet(xy[tr].mean(0), xy[tr].std(0)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    imgs_t = torch.as_tensor(np.asarray(imgs), device=dev)       # uint8 on GPU (~12 GB for 1M frames)
    xy_t = torch.as_tensor(xy, device=dev)
    tr_t = torch.as_tensor(tr, device=dev)
    g = torch.Generator(device=dev).manual_seed(0)
    for step in range(1, a.steps + 1):
        b = tr_t[torch.randint(len(tr_t), (a.batch,), device=dev, generator=g)]
        loss = ((net(imgs_t[b]) - xy_t[b]) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 2000 == 0:
            print(json.dumps({'step': step, 'train_mse_m2': float(loss)}), flush=True)
    net.eval()
    pred = net.predict(imgs, dev)
    err = np.linalg.norm(pred - xy, axis=-1)
    report = {'val_rmse_m': float(np.sqrt((err[va] ** 2).mean())), 'val_median_m': float(np.median(err[va])),
              'val_p95_m': float(np.percentile(err[va], 95)), 'train_rmse_m': float(np.sqrt((err[tr] ** 2).mean())),
              'n_train': int(len(tr)), 'n_val': int(len(va))}
    os.makedirs(f'{ROOT}/{a.name}', exist_ok=True)
    torch.save({'state_dict': net.state_dict(), 'center': net.center.cpu().numpy(), 'scale': net.scale.cpu().numpy(),
                'report': report}, f'{ROOT}/{a.name}/posnet.pt')
    np.save(f'{ROOT}/{a.name}/est_xy.npy', pred.astype(np.float32))
    json.dump(report, open(f'{ROOT}/{a.name}/posnet_report.json', 'w'), indent=2)
    print('POSNET', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
