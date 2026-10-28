"""A = (E, rho, phi, V, pi_H, pi_L, f_H, f_L, Gamma, L, D, X) with interchangeable components.

Equations and audit axes refer to docs/manuscript/unified_spec.tex (and Anqi's
hierarchical_world_model_unified.pdf for the original equation numbers).

Shared low level (Section 4), one set of weights for every high level:
    E      state standardization (or the identity)           s_t = E(o_t)
    phi    learned goal encoder                              z = phi(G(g))  or  z = phi([s; E(g)])
    V      goal-conditioned value V(s, z), relabeled goals
    pi_L   goal-conditioned worker                           a_t ~ pi_L(a | s_t, g_tau)
    f_L    one-step dynamics                                 s_{t+1} = f_L(s_t, a_t)

High level (Sections 6-7, 12): one HighLevel class assembled from three axes:
    output  'latent'   pi_H emits the latent subgoal directly, Gamma = identity (Director, HIQL);
                       its high-level model is the implicit (f_L, pi_L)^K rollout, used only for measurement.
            'state'    pi_H emits a predicted state s_hat = h + MLP(h, g*), Gamma = phi(G(E^-1(s_hat)))
                       (subgoal on the goal manifold, no separately trained model).
            'command'  pi_H emits a command u, an explicit f_H(h, u) predicts s_{t+K} and
                       Gamma = phi(G(E^-1(f_H(h, u)))) (HWM). f_H is trained by its own loss on u ~ q(.).
    loss    'nll'      advantage-weighted Gaussian log-likelihood of the target latent goal
            'se'       advantage-weighted squared error between Gamma(h, pi_H) and the target latent goal
            'command_nll'  imitate the posterior command of q (the original HWM actor)
    command_type  'actions' u = q(a_{t:t+K}),  'displacement' u = q(s_t, s_{t+K})
Named presets (HIGH_PRESETS) give the Director -> HWM spectrum M0..M4 and HIQL.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call


STATE_DIM, ACTION_DIM = 29, 8


def mlp(inputs, outputs, hidden, layers, layer_norm=False, style='torch', final_scale=1.0):
    """MLP with GELU. style='torch': Linear -> LayerNorm -> GELU, PyTorch default init (the original runs).
    style='ogbench': Linear -> GELU -> LayerNorm, Xavier-uniform weights, zero biases, and the output layer scaled by
    `final_scale`, matching OGBench's MLP/GCActor (impls/utils/networks.py at a977253)."""
    mods, width = [], inputs
    for _ in range(layers):
        mods.append(nn.Linear(width, hidden))
        act = [nn.GELU()] + ([nn.LayerNorm(hidden)] if layer_norm else [])
        mods += act if style == 'ogbench' else act[::-1]
        width = hidden
    mods.append(nn.Linear(width, outputs))
    if style == 'ogbench':
        linears = [m for m in mods if isinstance(m, nn.Linear)]
        for m in linears:
            # variance_scaling(scale, 'fan_avg', 'uniform') is Xavier-uniform with gain sqrt(scale).
            nn.init.xavier_uniform_(m.weight, gain=math.sqrt(final_scale) if m is linears[-1] else 1.0)
            nn.init.zeros_(m.bias)
    return nn.Sequential(*mods)


def style(cfg):
    return getattr(cfg, 'mlp_style', 'torch')


def frozen(module, *args):
    """Call a module with detached weights: gradients reach the inputs, not the module."""
    params = {k: v.detach() for k, v in module.named_parameters()}
    params.update(dict(module.named_buffers()))
    return functional_call(module, params, args)


def call(module, freeze, *args):
    return frozen(module, *args) if freeze else module(*args)


def n_params(module):
    return sum(p.numel() for p in module.parameters())


class GaussianPolicy(nn.Module):
    """Diagonal Gaussian with a state-independent log-std: learned, or fixed at 0 (std 1) as in HIQL."""

    def __init__(self, inputs, outputs, hidden, layers, const_std=False, style='torch'):
        super().__init__()
        # OGBench's GCActor initializes the mean head with scale 1e-2.
        self.mean = mlp(inputs, outputs, hidden, layers, style=style, final_scale=1e-2)
        if const_std:
            self.register_buffer('log_std', torch.zeros(outputs))
        else:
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

    def __init__(self, inputs, outputs, hidden, layers, n=5, max_log_std=0.0, style='torch'):
        super().__init__()
        self.n, self.out, self.max_log_std = n, outputs, max_log_std
        self.net = mlp(inputs, n * (2 * outputs + 1), hidden, layers, style=style)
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


def high_policy(cfg, inputs, outputs, hidden=None):
    """High-level actor class, identical across high levels for a given config."""
    hidden = hidden or cfg.hidden
    if getattr(cfg, 'high_actor', 'gaussian') == 'mixture':
        return MixturePolicy(inputs, outputs, hidden, cfg.layers, n=getattr(cfg, 'mixture_components', 5), style=style(cfg))
    return GaussianPolicy(inputs, outputs, hidden, cfg.layers, const_std=getattr(cfg, 'policy_std', 'learned') == 'const',
                          style=style(cfg))


class GoalEncoder(nn.Module):
    """phi: goal input -> latent goal on a sphere of radius sqrt(goal_dim)."""

    def __init__(self, inputs, goal_dim, hidden, layers, style='torch'):
        super().__init__()
        self.net = mlp(inputs, goal_dim, hidden, layers, layer_norm=True, style=style)
        self.scale = math.sqrt(goal_dim)

    def forward(self, goal):
        return F.normalize(self.net(goal), dim=-1) * self.scale


class Value(nn.Module):
    """Two-head ensemble V(s, z)."""

    def __init__(self, goal_dim, hidden, layers, style='torch'):
        super().__init__()
        self.heads = nn.ModuleList(mlp(STATE_DIM + goal_dim, 1, hidden, layers, layer_norm=True, style=style)
                                   for _ in range(2))

    def forward(self, s, z):
        x = torch.cat([s, z], -1)
        return tuple(h(x).squeeze(-1) for h in self.heads)


class Residual(nn.Module):
    """s_next = s + MLP(s, x); used for both f_L and the explicit f_H."""

    def __init__(self, inputs, hidden, layers, style='torch'):
        super().__init__()
        self.net = mlp(STATE_DIM + inputs, STATE_DIM, hidden, layers, style=style)

    def forward(self, s, x):
        return s + self.net(torch.cat([s, x], -1))


class SharedLowLevel(nn.Module):
    """E, phi, V, pi_L, f_L: one set of weights used by every high level."""

    def __init__(self, cfg, mean, std):
        super().__init__()
        h, l, st = cfg.hidden, cfg.layers, style(cfg)
        self.cfg = cfg
        self.relative = getattr(cfg, 'goal_rep', 'absolute') == 'relative'
        assert not self.relative or cfg.goal_input == 'full', "goal_rep='relative' needs goal_input='full'"
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32))
        self.goal_in = 2 if cfg.goal_input == 'xy' else STATE_DIM
        self.phi = GoalEncoder(STATE_DIM + self.goal_in if self.relative else self.goal_in, cfg.goal_dim, h, l, st)
        self.value = Value(cfg.goal_dim, h, l, st)
        self.target_value = Value(cfg.goal_dim, h, l, st)
        self.target_value.load_state_dict(self.value.state_dict())
        self.target_value.requires_grad_(False)
        if getattr(cfg, 'target_phi', 'online') == 'copy':
            self.target_phi = GoalEncoder(self.phi.net[0].in_features, cfg.goal_dim, h, l, st)
            self.target_phi.load_state_dict(self.phi.state_dict())
            self.target_phi.requires_grad_(False)
        else:
            self.target_phi = None
        self.worker = GaussianPolicy(STATE_DIM + cfg.goal_dim, ACTION_DIM, h, l,
                                     const_std=getattr(cfg, 'policy_std', 'learned') == 'const', style=st)
        self.low_dynamics = Residual(ACTION_DIM, h, l, st)
        # Diagnostic only: decodes a latent goal (with the state, for relative goals) to (x, y) for reporting meters.
        self.xy_probe = mlp(cfg.goal_dim + (STATE_DIM if self.relative else 0), 2, h, 2)

    # E and its inverse.
    def encode(self, raw):
        return (raw - self.mean) / self.std

    def decode(self, s):
        return s * self.std + self.mean

    def goal_input(self, raw):
        return raw[..., :2] if self.cfg.goal_input == 'xy' else raw

    def norm_goal(self, g):
        """A goal input (xy or full raw state) in E's coordinates."""
        return (g - self.mean[:2]) / self.std[:2] if self.goal_in == 2 else self.encode(g)

    def goal(self, s, g, freeze=False, target=False):
        """Latent goal z of goal input g, seen from normalized state s: phi(g) or phi([s; E(g)])."""
        enc = self.target_phi if target and self.target_phi is not None else self.phi
        x = torch.cat([s, self.norm_goal(g)], -1) if self.relative else g
        if target:
            with torch.no_grad():
                return enc(x)
        return call(enc, freeze, x)

    def latent_goal_of_state(self, s, ref=None, freeze=False):
        """phi(G(s)) for a normalized state s; relative goals are seen from the state `ref`."""
        return self.goal(ref if ref is not None else s, self.goal_input(self.decode(s)), freeze=freeze)

    def task_goal_input(self, goal_xy, standing_qpos=None):
        """Goal input for the environment's target (x, y): the position itself, or a full state at the target."""
        if self.goal_in == 2:
            return goal_xy
        full = self.mean.expand(*goal_xy.shape[:-1], STATE_DIM).clone()
        if getattr(self.cfg, 'goal_pose', 'mean') == 'standing':
            assert standing_qpos is not None, "goal_pose='standing' needs the ant's reset qpos"
            full[..., 2:15] = torch.as_tensor(standing_qpos[2:15], dtype=full.dtype, device=full.device)
            full[..., 15:] = 0.0
        full[..., :2] = goal_xy
        return full

    def task_goal(self, goal_xy):
        """Latent final goal g* for absolute goal representations (kept for diagnostics)."""
        assert not self.relative
        return self.goal(None, self.task_goal_input(goal_xy))

    def probe_xy(self, s, z):
        """Diagnostic (x, y) in metres of a latent goal z (seen from s for relative goals)."""
        x = torch.cat([s, z], -1) if self.relative else z
        return self.xy_probe(x) * self.std[:2] + self.mean[:2]

    def act(self, s, g):
        return self.worker(s, g).clamp(-1, 1)

    def v(self, s, z):
        v1, v2 = self.value(s, z)
        return (v1 + v2) / 2


# Director -> HWM spectrum (spec Section 12.1) and HIQL. 'hwm' takes command_type / hwm_actor_target from the config
# so old checkpoints rebuild unchanged. 'match' sizes the actor so the module's parameters match another preset's.
HIGH_PRESETS = {
    'director': dict(output='latent', loss='nll'),                                   # M0
    'm1': dict(output='latent', loss='se'),                                          # M1: objective
    'm2': dict(output='state', loss='se'),                                           # M2: on-manifold subgoal
    'm2w': dict(output='state', loss='se', match='hwm'),                             # M2, capacity-matched to HWM
    'm3': dict(output='command', loss='se', command_type='displacement'),            # M3: explicit f_H
    'hwm': dict(output='command'),                                                   # M4
    'hiql': dict(output='latent', loss='nll', actor_goal='raw'),                     # HIQL's high actor
}


def high_spec(cfg, name):
    spec = dict(HIGH_PRESETS[name])
    if name == 'hwm':
        spec['loss'] = 'se' if getattr(cfg, 'hwm_actor_target', 'command') == 'outcome' else 'command_nll'
        spec['command_type'] = getattr(cfg, 'command_type', 'actions')
    spec.setdefault('actor_goal', 'latent')
    return spec


class HighLevel(nn.Module):
    """pi_H, Gamma and f_H of one high level, on top of the shared low level."""

    def __init__(self, shared, cfg, name, hidden=None):
        super().__init__()
        self.shared = [shared]  # Not a submodule: shared weights are owned once.
        self.name, self.K, self.cfg = name, cfg.K, cfg
        spec = self.spec = high_spec(cfg, name)
        self.output, self.loss_type = spec['output'], spec['loss']
        assert self.output in ('latent', 'state', 'command') and self.loss_type in ('nll', 'se', 'command_nll')
        assert self.loss_type != 'nll' or self.output == 'latent', 'nll is defined for latent outputs only'
        assert self.loss_type != 'command_nll' or self.output == 'command'
        if spec.get('match') and hidden is None:
            hidden = self._matched_hidden(shared, cfg, spec['match'])
        hidden = hidden or cfg.hidden
        goal_in = cfg.goal_dim if spec['actor_goal'] == 'latent' else shared.goal_in
        out = {'latent': cfg.goal_dim, 'state': STATE_DIM, 'command': cfg.command_dim}[self.output]
        self.actor = high_policy(cfg, STATE_DIM + goal_in, out, hidden)
        if self.output == 'command':
            self.command_type = spec['command_type']
            assert not (self.command_type == 'actions' and (getattr(cfg, 'high_samples', 'full') == 'clip'
                                                            or getattr(cfg, 'high_target', 'fixed') == 'goal_clip')), \
                "action-sequence commands need full K-step windows (high_samples='full', high_target='fixed')"
            enc_in = cfg.K * ACTION_DIM if self.command_type == 'actions' else 2 * STATE_DIM
            self.command_encoder = mlp(enc_in, 2 * cfg.command_dim, cfg.hidden, cfg.layers, style=style(cfg))
            self.high_dynamics = Residual(cfg.command_dim, cfg.hidden, cfg.layers, style(cfg))

    def _matched_hidden(self, shared, cfg, ref):
        target = n_params(HighLevel(shared, cfg, ref))
        lo, hi = 8, 8192
        while lo < hi:
            mid = (lo + hi) // 2
            if n_params(HighLevel(shared, cfg, self.name, hidden=mid)) < target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @property
    def low(self):
        return self.shared[0]

    @property
    def explicit_f_H(self):
        return self.output == 'command'

    def actor_goal(self, s, g):
        """The actor's goal input: the latent task goal phi(.) or the normalized raw goal (HIQL)."""
        return self.low.goal(s, g) if self.spec['actor_goal'] == 'latent' else self.low.norm_goal(g)

    def raw_output(self, h, c, freeze=False):
        return call(self.actor, freeze, h, c)

    def command(self, h, c):
        """u_tau = pi_H(h_tau, g*): a normalized latent goal (Eq. 27), a predicted state, or a command (Eq. 54)."""
        x = self.actor(h, c)
        if self.output == 'latent':
            return F.normalize(x, dim=-1) * self.low.phi.scale
        if self.output == 'state':
            return h + x
        return x

    def high_transition(self, h, u):
        """Explicit f_H(h, u) (Eq. 36) for commands; otherwise the implicit (f_L, pi_L)^K rollout (Eq. 30)."""
        if self.explicit_f_H:
            return self.high_dynamics(h, u)
        return implicit_transition(self.low, h, self.subgoal(h, u), self.K)

    def predicted_state(self, h, u):
        """The high level's own prediction of s_{t+K} for a command it chose."""
        if self.output == 'state':
            return u
        return self.high_transition(h, u)

    def subgoal(self, h, u):
        """Gamma(h, u): identity (Eq. 28) or phi(G(E^-1(predicted state))) (Eq. 37)."""
        if self.output == 'latent':
            return u
        s_hat = u if self.output == 'state' else self.high_dynamics(h, u)
        return self.low.latent_goal_of_state(s_hat, ref=h)

    def subgoal_xy(self, h, u):
        """Exact subgoal position when the subgoal is phi of a predicted state; None for latent outputs."""
        if self.output == 'latent':
            return None
        s_hat = u if self.output == 'state' else self.high_dynamics(h, u)
        return self.low.decode(s_hat)[..., :2]

    def encode_command(self, actions=None, h=None, h_next=None):
        x = actions if self.command_type == 'actions' else torch.cat([h, h_next], -1)
        mean, log_std = self.command_encoder(x).chunk(2, -1)
        return mean, log_std.clamp(-5, 2)


def implicit_transition(low, h, g, K, freeze=False):
    """Closed-loop rollout of the worker in f_L for K steps with the subgoal held fixed (Eq. 30-31)."""
    s = h
    for _ in range(K):
        a = call(low.worker, freeze, s, g).clamp(-1, 1)
        s = call(low.low_dynamics, freeze, s, a)
    return s


class Agent(nn.Module):
    def __init__(self, cfg, mean, std):
        super().__init__()
        self.low = SharedLowLevel(cfg, mean, std)
        self.high_names = cfg.high_names
        for name in self.high_names:
            assert name in HIGH_PRESETS, f'unknown high level {name!r}; choose from {sorted(HIGH_PRESETS)}'
            self.add_module(name, HighLevel(self.low, cfg, name))

    def method(self, name):
        return getattr(self, name)

    def highs(self):
        return [(n, self.method(n)) for n in self.high_names]


def upgrade_state_dict(state):
    """Checkpoints from before the modular refactor called Director's actor 'manager'."""
    return {k.replace('director.manager.', 'director.actor.', 1): v for k, v in state.items()}
