"""M_hier = (pi_H, f_H, pi_L, f_L) with Director and HWM as two instantiations.

Section numbers and equations refer to hierarchical_world_model_unified.pdf.

Shared (Step 1, written once):
    E      fixed normalization of the 29D state            s_t = E(o_t)
    phi    learned goal encoder, the latent subgoal space   z = phi(G(s))
    V      goal-conditioned value V(s, z), trained on relabeled goals
    pi_L   goal-conditioned worker                          a_t ~ pi_L(a | s_t, g_tau)   Eq. (10)
    f_L    one-step latent dynamics                         s_{t+1} = f_L(s_t, a_t)      Eq. (11)

Director (Step 2): pi_H is a manager that outputs the latent goal directly,
Gamma is the identity (Eq. 28), and f_H is induced by rolling out
(f_L, pi_L) for K steps (Eq. 30). There is no separate coarse model.

HWM (Step 3): pi_H is a learned high-level actor that outputs a macro-action
u, an explicit f_H,phi(h, u) predicts s_{t+K} (Eq. 36), and the subgoal is
g = phi(G(f_H(h, u))) (Eq. 37). The policy (not MPC) form of Eq. (43)/(54)
keeps test-time compute matched (Section 9.3).
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


STATE_DIM, ACTION_DIM = 29, 8


def mlp(inputs, outputs, hidden, layers, layer_norm=False):
    mods, width = [], inputs
    for _ in range(layers):
        mods.append(nn.Linear(width, hidden))
        if layer_norm:
            mods.append(nn.LayerNorm(hidden))
        mods.append(nn.GELU())
        width = hidden
    mods.append(nn.Linear(width, outputs))
    return nn.Sequential(*mods)


class GaussianPolicy(nn.Module):
    """Diagonal Gaussian with a state-independent log-std, as in HIQL."""

    def __init__(self, inputs, outputs, hidden, layers):
        super().__init__()
        self.mean = mlp(inputs, outputs, hidden, layers)
        self.log_std = nn.Parameter(torch.zeros(outputs))

    def forward(self, *inputs):
        return self.mean(torch.cat(inputs, -1))

    def log_prob(self, target, *inputs):
        mean = self(*inputs)
        log_std = self.log_std.clamp(-5, 2)
        return (-0.5 * ((target - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


class MixturePolicy(nn.Module):
    """Mixture of `n` diagonal Gaussians. Weighted regression onto multi-modal targets keeps the modes apart
    instead of averaging them; forward() returns the mean of the most probable component."""

    def __init__(self, inputs, outputs, hidden, layers, n=5, max_log_std=0.0):
        super().__init__()
        self.n, self.out, self.max_log_std = n, outputs, max_log_std
        self.net = mlp(inputs, n * (2 * outputs + 1), hidden, layers)
        # Spread the components' initial means so they specialize instead of moving together.
        with torch.no_grad():
            self.net[-1].bias[n:n + n * outputs].normal_(0.0, 1.0)

    def _params(self, *inputs):
        h = self.net(torch.cat(inputs, -1))
        logits, mean, log_std = torch.split(h, [self.n, self.n * self.out, self.n * self.out], -1)
        shape = (*h.shape[:-1], self.n, self.out)
        # Capping each component's spread stops one broad component from covering several modes.
        return logits, mean.reshape(shape), log_std.reshape(shape).clamp(-5, self.max_log_std)

    def forward(self, *inputs):
        logits, mean, _ = self._params(*inputs)
        idx = logits.argmax(-1)
        return torch.gather(mean, -2, idx[..., None, None].expand(*idx.shape, 1, self.out)).squeeze(-2)

    def log_prob(self, target, *inputs):
        logits, mean, log_std = self._params(*inputs)
        t = target.unsqueeze(-2)
        comp = (-0.5 * ((t - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        return torch.logsumexp(torch.log_softmax(logits, -1) + comp, -1)


def high_policy(cfg, inputs, outputs):
    """The high-level actor class, identical for Director's manager and HWM's actor."""
    if getattr(cfg, 'high_actor', 'gaussian') == 'mixture':
        return MixturePolicy(inputs, outputs, cfg.hidden, cfg.layers, n=getattr(cfg, 'mixture_components', 5))
    return GaussianPolicy(inputs, outputs, cfg.hidden, cfg.layers)


class GoalEncoder(nn.Module):
    """phi: goal input -> latent goal on a sphere of radius sqrt(goal_dim)."""

    def __init__(self, inputs, goal_dim, hidden, layers):
        super().__init__()
        self.net = mlp(inputs, goal_dim, hidden, layers, layer_norm=True)
        self.scale = math.sqrt(goal_dim)

    def forward(self, goal):
        return F.normalize(self.net(goal), dim=-1) * self.scale


class Value(nn.Module):
    """Two-head ensemble V(s, z)."""

    def __init__(self, goal_dim, hidden, layers):
        super().__init__()
        self.heads = nn.ModuleList(mlp(STATE_DIM + goal_dim, 1, hidden, layers, layer_norm=True) for _ in range(2))

    def forward(self, s, z):
        x = torch.cat([s, z], -1)
        return tuple(h(x).squeeze(-1) for h in self.heads)


class Residual(nn.Module):
    """s_next = s + MLP(s, x); used for both f_L and the explicit f_H."""

    def __init__(self, inputs, hidden, layers):
        super().__init__()
        self.net = mlp(STATE_DIM + inputs, STATE_DIM, hidden, layers)

    def forward(self, s, x):
        return s + self.net(torch.cat([s, x], -1))


class SharedLowLevel(nn.Module):
    """E, phi, V, pi_L, f_L: one set of weights used by both hierarchies."""

    def __init__(self, cfg, mean, std):
        super().__init__()
        h, l = cfg.hidden, cfg.layers
        self.cfg = cfg
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32))
        goal_inputs = 2 if cfg.goal_input == 'xy' else STATE_DIM
        self.phi = GoalEncoder(goal_inputs, cfg.goal_dim, h, l)
        self.value = Value(cfg.goal_dim, h, l)
        self.target_value = Value(cfg.goal_dim, h, l)
        self.target_value.load_state_dict(self.value.state_dict())
        self.target_value.requires_grad_(False)
        self.worker = GaussianPolicy(STATE_DIM + cfg.goal_dim, ACTION_DIM, h, l)
        self.low_dynamics = Residual(ACTION_DIM, h, l)
        # Diagnostic only: decodes a latent goal to (x, y) for reporting meters.
        self.xy_probe = mlp(cfg.goal_dim, 2, h, 2)

    # E and its inverse.
    def encode(self, raw):
        return (raw - self.mean) / self.std

    def decode(self, s):
        return s * self.std + self.mean

    def goal_input(self, raw):
        return raw[..., :2] if self.cfg.goal_input == 'xy' else raw

    def latent_goal_of_state(self, s):
        """phi(G(s)) for a normalized state s."""
        return self.phi(self.goal_input(self.decode(s)))

    def task_goal(self, goal_xy):
        """Latent final goal g* from the environment's target (x, y)."""
        if self.cfg.goal_input == 'xy':
            return self.phi(goal_xy)
        # A full-state goal needs non-position dims; use the dataset mean pose.
        full = self.mean.expand(*goal_xy.shape[:-1], STATE_DIM).clone()
        full[..., :2] = goal_xy
        return self.phi(full)

    def act(self, s, g):
        return self.worker(s, g).clamp(-1, 1)

    def v(self, s, z):
        v1, v2 = self.value(s, z)
        return (v1 + v2) / 2


class Director(nn.Module):
    """pi_H = manager, Gamma = identity, f_H = (f_L, pi_L)^(K)."""

    name = 'director'

    def __init__(self, shared, cfg):
        super().__init__()
        self.shared = [shared]  # Not a submodule: shared weights are owned once.
        self.K = cfg.K
        self.manager = high_policy(cfg, STATE_DIM + cfg.goal_dim, cfg.goal_dim)

    @property
    def low(self):
        return self.shared[0]

    def command(self, h, z_star):
        """Eq. (27): u_tau = g_tau ~ pi_manager(. | h_tau, g*)."""
        u = self.manager(h, z_star)
        return F.normalize(u, dim=-1) * self.low.phi.scale

    def subgoal(self, h, u):
        """Eq. (28): Gamma(h, u; f_H) = u."""
        return u

    def high_transition(self, h, g):
        """Eq. (30)-(31): closed-loop rollout of the worker in f_L for K steps."""
        s = h
        for _ in range(self.K):
            s = self.low.low_dynamics(s, self.low.act(s, g))
        return s


class HWM(nn.Module):
    """pi_H = high actor, f_H = explicit f_H,phi, Gamma = phi(G(f_H(h, u)))."""

    name = 'hwm'

    def __init__(self, shared, cfg):
        super().__init__()
        self.shared = [shared]
        self.K = cfg.K
        h, l = cfg.hidden, cfg.layers
        self.actor = high_policy(cfg, STATE_DIM + cfg.goal_dim, cfg.command_dim)
        # Macro-action encoder: a compressed action sequence q(a_{t:t+K}), or a latent
        # displacement q(s_t, s_{t+K}).
        self.command_type = getattr(cfg, 'command_type', 'actions')
        enc_in = cfg.K * ACTION_DIM if self.command_type == 'actions' else 2 * STATE_DIM
        self.command_encoder = mlp(enc_in, 2 * cfg.command_dim, h, l)
        self.high_dynamics = Residual(cfg.command_dim, h, l)

    @property
    def low(self):
        return self.shared[0]

    def encode_command(self, actions=None, h=None, h_next=None):
        x = actions if self.command_type == 'actions' else torch.cat([h, h_next], -1)
        mean, log_std = self.command_encoder(x).chunk(2, -1)
        return mean, log_std.clamp(-5, 2)

    def command(self, h, z_star):
        """Eq. (54): u_tau ~ pi_high-actor(. | h_tau, g*)."""
        return self.actor(h, z_star)

    def high_transition(self, h, u):
        """Eq. (36): h_{tau+1} = f_H,phi(h_tau, u_tau)."""
        return self.high_dynamics(h, u)

    def subgoal(self, h, u):
        """Eq. (37): g_tau = phi(G(f_H,phi(h_tau, u_tau)))."""
        return self.low.latent_goal_of_state(self.high_transition(h, u))


class Agent(nn.Module):
    def __init__(self, cfg, mean, std):
        super().__init__()
        self.low = SharedLowLevel(cfg, mean, std)
        self.director = Director(self.low, cfg)
        self.hwm = HWM(self.low, cfg)

    def method(self, name):
        return {'director': self.director, 'hwm': self.hwm}[name]
