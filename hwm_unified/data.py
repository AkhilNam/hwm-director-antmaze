"""Offline AntMaze data and goal-relabeled batch sampling.

States are s = [x, y, observation27] = qpos (15) + qvel (14). All episodes are
flattened into one array. Each state stores the index of the final state of
its episode so relabeled goals never cross an episode boundary.
"""
import numpy as np
import torch


def episodes_from_minari(dataset_id):
    import minari
    dataset = minari.load_dataset(dataset_id, download=True)
    episodes = []
    for ep in dataset.iterate_episodes():
        obs = ep.observations
        states = np.concatenate([obs['achieved_goal'], obs['observation']], -1).astype(np.float32)
        actions = np.asarray(ep.actions, np.float32)
        assert states.shape == (len(actions) + 1, 29), states.shape
        episodes.append({'states': states, 'actions': actions,
                         'desired_goal': np.asarray(obs['desired_goal'], np.float32)})
    return dataset, episodes


def trim_after_goal(episodes, keep, radius=0.45):
    """Cut each episode `keep` steps after it first reaches its own desired goal.

    The D4RL UMaze expert hovers at its goal until the episode ends. With
    hindsight relabeling those hovering states are dead ends: no data leaves
    them, so the value of any other goal from there is -1/(1-gamma). That makes
    states next to the goal look unreachable from every other goal. keep < 0
    disables trimming.
    """
    if keep < 0:
        return episodes, {'trimmed': False}
    out, removed, total = [], 0, 0
    for ep in episodes:
        s, a = ep['states'], ep['actions']
        total += len(a)
        if 'desired_goal' not in ep:
            out.append(ep)
            continue
        hit = np.flatnonzero(np.linalg.norm(s[:, :2] - ep['desired_goal'], axis=-1) < radius)
        end = len(a) if len(hit) == 0 else min(len(a), int(hit[0]) + keep)
        removed += len(a) - end
        out.append({**ep, 'states': s[:end + 1], 'actions': a[:end]})
    return out, {'trimmed': True, 'keep': keep, 'removed_frac': removed / max(total, 1)}


def load_episodes(dataset_id, obs='state'):
    """(episodes, env specs) for 'D4RL/antmaze/...' (Minari) or 'd4rl:antmaze-...' (original D4RL).

    obs='topview' replaces each state's (x, y) with the top-view position estimate (D4RL only).
    """
    if dataset_id.startswith('d4rl:'):
        from .d4rl_support import episodes_from_d4rl
        name = dataset_id.split(':', 1)[1]
        episodes = episodes_from_d4rl(name)
        if obs == 'topview':
            est = np.load(f'/vol/topview/{name}/est_xy.npy')
            i = 0
            for ep in episodes:
                n = len(ep['states'])
                ep['states'] = ep['states'].copy()
                ep['states'][:, :2] = est[i:i + n]
                i += n
            assert i == len(est), (i, len(est))
            return episodes, {'eval': {'d4rl': name, 'topview': True}}
        return episodes, {'eval': {'d4rl': name}}
    assert obs == 'state', 'top-view images are only rendered for original D4RL'
    from .evaluate import env_specs_from_dataset
    dataset, episodes = episodes_from_minari(dataset_id)
    return episodes, env_specs_from_dataset(dataset)


def split_episodes(episodes, val_fraction, seed):
    if val_fraction <= 0:
        return list(episodes), []
    order = np.random.default_rng(seed).permutation(len(episodes))
    n_val = max(1, int(round(val_fraction * len(episodes))))
    val = [episodes[i] for i in sorted(order[:n_val])]
    train = [episodes[i] for i in sorted(order[n_val:])]
    return train, val


class OfflineData:
    """Flattened episodes on a device, with HIQL-style goal relabeling."""

    def __init__(self, episodes, cfg, device, normalizer=None):
        states, actions, ends, starts = [], [], [], []
        n = 0
        for ep in episodes:
            s, a = ep['states'], ep['actions']
            if len(a) < cfg.K:
                continue
            states.append(s)
            actions.append(np.concatenate([a, np.zeros((1, a.shape[1]), np.float32)]))
            ends.append(np.full(len(s), n + len(s) - 1, np.int64))
            starts.append(np.full(len(s), n, np.int64))
            n += len(s)
        assert states, 'no episode is at least K steps long'
        raw = np.concatenate(states)
        self.cfg, self.device = cfg, device
        if normalizer is None:
            if getattr(cfg, 'normalize_obs', True):
                normalizer = (raw.mean(0), raw.std(0).clip(min=1e-2))
            else:
                normalizer = (np.zeros(raw.shape[1], np.float32), np.ones(raw.shape[1], np.float32))
        self.mean, self.std = (torch.as_tensor(x, device=device) for x in normalizer)
        self.raw = torch.as_tensor(raw, device=device)
        self.action = torch.as_tensor(np.concatenate(actions), device=device)
        self.end = torch.as_tensor(np.concatenate(ends), device=device)
        self.start = torch.as_tensor(np.concatenate(starts), device=device)
        idx = torch.arange(n, device=device)
        # Value and low level: any state with a successor.
        self.trans_idx = idx[idx < self.end]
        # High level: states with a full K-step action window, so every high level sees exactly the same samples.
        # high_samples='clip' (HIQL) also keeps states closer than K to the episode end; their target is the end.
        self.clip_high = getattr(cfg, 'high_samples', 'full') == 'clip'
        # States with a full K-step future. Diagnostics that look K steps ahead always use these.
        self.full_idx = idx[idx + cfg.K <= self.end]
        self.high_idx = self.trans_idx if self.clip_high else self.full_idx
        self.n = n

    @property
    def normalizer(self):
        return self.mean.cpu().numpy(), self.std.cpu().numpy()

    def norm(self, raw):
        return (raw - self.mean) / self.std

    def goal_input(self, raw):
        return raw[..., :2] if self.cfg.goal_input == 'xy' else raw

    def _randint(self, high, size, gen):
        return torch.randint(high, size, device=self.device, generator=gen)

    def _value_goals(self, i, gen):
        cfg, b = self.cfg, len(i)
        # Future state in the same episode with geometric offset (discounted occupancy).
        u = torch.rand(b, device=self.device, generator=gen).clamp_min(1e-12)
        offset = torch.ceil(torch.log(u) / np.log(cfg.discount)).long().clamp_min(1)
        traj = torch.minimum(i + offset, self.end[i])
        rand = self._randint(self.n, (b,), gen)
        r = torch.rand(b, device=self.device, generator=gen)
        goal = torch.where(r < cfg.p_cur_goal, i, torch.where(r < cfg.p_cur_goal + cfg.p_traj_goal, traj, rand))
        return goal

    def sample(self, gen=None):
        cfg = self.cfg
        b = cfg.batch_size
        i = self.trans_idx[self._randint(len(self.trans_idx), (b,), gen)]
        g = self._value_goals(i, gen)
        success = (i == g).float()
        # Low-level subgoal: uniform offset 1..K so the worker is trained for
        # every distance it sees while a subgoal is held fixed for K steps.
        # low_goal_offset='fixed' (HIQL) always uses offset K.
        if getattr(cfg, 'low_goal_offset', 'uniform') == 'fixed':
            j = torch.full((b,), cfg.K, device=self.device)
        else:
            j = self._randint(cfg.K, (b,), gen) + 1
        low_goal = torch.minimum(i + j, self.end[i])

        h = self.high_idx[self._randint(len(self.high_idx), (b,), gen)]
        if cfg.high_goal_sampling == 'traj_uniform':
            # Uniform over the rest of the trajectory, from h + 1 to its final state.
            u = torch.rand(b, device=self.device, generator=gen)
            hg = torch.round((h + 1) * (1 - u) + self.end[h] * u).long()
        else:
            hg = self._value_goals(h, gen)
        h_next = torch.minimum(h + cfg.K, self.end[h])
        if getattr(cfg, 'high_target', 'fixed') == 'goal_clip':
            h_next = torch.minimum(h_next, hg)
        window = torch.minimum(h[:, None] + torch.arange(cfg.K, device=self.device), self.end[h][:, None])
        return {
            's': self.norm(self.raw[i]), 'a': self.action[i], 's_next': self.norm(self.raw[i + 1]),
            'goal': self.goal_input(self.raw[g]), 'reward': success - 1.0, 'mask': 1.0 - success,
            'low_goal': self.goal_input(self.raw[low_goal]),
            'h': self.norm(self.raw[h]), 'h_next': self.norm(self.raw[h_next]),
            'h_goal': self.goal_input(self.raw[hg]),
            'h_subgoal': self.goal_input(self.raw[h_next]),
            'h_actions': self.action[window].reshape(b, -1),
        }


def synthetic_episodes(n_episodes=20, length=120, seed=0):
    """Smooth random walks with the AntMaze shapes, for tests only."""
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(n_episodes):
        a = np.tanh(np.cumsum(rng.normal(0, .3, (length, 8)), 0) * .3).astype(np.float32)
        s = np.zeros((length + 1, 29), np.float32)
        s[0, :2] = rng.uniform(-4, 4, 2)
        s[0, 2:] = rng.normal(0, .1, 27)
        for t in range(length):
            s[t + 1] = s[t]
            s[t + 1, :2] += .05 * a[t, :2]
            s[t + 1, 2:] = .9 * s[t, 2:] + .1 * np.resize(a[t], 27)
        episodes.append({'states': s, 'actions': a})
    return episodes
