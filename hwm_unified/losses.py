"""Offline training objectives.

The shared value, worker and f_L are trained once. Director's manager and
HWM's high actor use the same advantage weights, computed from the same
shared value on the same high-level samples, so the only difference between
them is how a subgoal is produced (Section 9.2-9.4).
"""
import torch
import torch.nn.functional as F
from torch.func import functional_call


def expectile_loss(adv, diff, expectile):
    weight = torch.where(adv >= 0, expectile, 1 - expectile)
    return (weight * diff ** 2).mean()


def awr_weight(adv, beta, max_weight):
    return torch.exp(beta * adv).clamp(max=max_weight)


def frozen(module, *args):
    """Call a module with detached weights: gradients reach the inputs, not the module."""
    params = {k: v.detach() for k, v in module.named_parameters()}
    params.update(dict(module.named_buffers()))
    return functional_call(module, params, args)


def plan_term(low, pred, z_star, cfg):
    """Maximize V(f_H(h, u), g*) through a method's own f_H, scale-normalized as in TD3+BC."""
    v1, v2 = frozen(low.value, pred, z_star)
    v = (v1 + v2) / 2
    return -cfg.plan_weight * v.mean() / v.abs().mean().detach().clamp_min(1e-3), v.mean()


def value_loss(low, b, cfg):
    """Action-free IQL on hindsight-relabeled goals (HIQL's GCIVL)."""
    z = low.phi(b['goal'])
    with torch.no_grad():
        z_t = z.detach()
        nv1, nv2 = low.target_value(b['s_next'], z_t)
        v1_t, v2_t = low.target_value(b['s'], z_t)
        q = b['reward'] + cfg.discount * b['mask'] * torch.minimum(nv1, nv2)
        adv = q - (v1_t + v2_t) / 2
        q1 = b['reward'] + cfg.discount * b['mask'] * nv1
        q2 = b['reward'] + cfg.discount * b['mask'] * nv2
    v1, v2 = low.value(b['s'], z)
    loss = expectile_loss(adv, q1 - v1, cfg.expectile) + expectile_loss(adv, q2 - v2, cfg.expectile)
    return loss, {'value/loss': loss, 'value/v': v1.mean(), 'value/adv': adv.mean()}


def worker_loss(low, b, cfg):
    """pi_L: AWR toward a latent subgoal 1..K steps ahead."""
    with torch.no_grad():
        g = low.phi(b['low_goal'])
        adv = low.v(b['s_next'], g) - low.v(b['s'], g)
        w = awr_weight(adv, cfg.beta_low, cfg.max_weight)
    loss = -(w * low.worker.log_prob(b['a'], b['s'], g)).mean()
    return loss, {'worker/loss': loss, 'worker/adv': adv.mean(), 'worker/w': w.mean()}


def low_dynamics_loss(low, b, cfg):
    loss = F.mse_loss(low.low_dynamics(b['s'], b['a']), b['s_next'])
    return loss, {'f_L/mse': loss}


def high_weights(low, b, cfg):
    """Shared high-level AWR weights: progress toward g* over K steps."""
    with torch.no_grad():
        z_star = low.phi(b['h_goal'])
        adv = low.v(b['h_next'], z_star) - low.v(b['h'], z_star)
        return z_star, adv, awr_weight(adv, cfg.beta_high, cfg.max_weight)


def director_loss(director, b, cfg, z_star, w):
    """Manager regresses the latent goal of s_{t+K}, weighted by advantage."""
    with torch.no_grad():
        target = director.low.phi(b['h_subgoal'])
    awr = -(w * director.manager.log_prob(target, b['h'], z_star)).mean()
    loss, metrics = awr, {'director/manager_loss': awr}
    if cfg.plan_weight > 0:
        # Implicit f_H = (f_L, pi_L)^K, differentiated with respect to the goal only.
        n, low = cfg.plan_batch, director.low
        h, zs = b['h'][:n], z_star[:n]
        s, g = h, director.command(h, zs)
        for _ in range(director.K):
            s = frozen(low.low_dynamics, s, frozen(low.worker, s, g).clamp(-1, 1))
        plan, v = plan_term(low, s, zs, cfg)
        loss, metrics = loss + plan, {**metrics, 'director/plan_v': v}
    return loss, metrics


def hwm_loss(hwm, b, cfg, z_star, w):
    """Explicit f_H on macro-actions u = q(a_{t:t+K}), plus the high actor."""
    mean, log_std = hwm.encode_command(b['h_actions'], b['h'], b['h_next'])
    u = mean + torch.randn_like(mean) * log_std.exp()
    pred = hwm.high_transition(b['h'], u)
    model = F.mse_loss(pred, b['h_next'])
    kl = 0.5 * (mean ** 2 + (2 * log_std).exp() - 1 - 2 * log_std).sum(-1).mean()
    if getattr(cfg, 'hwm_actor_target', 'command') == 'outcome':
        low = hwm.low
        with torch.no_grad():
            target = low.phi(b['h_subgoal'])
        pred = frozen(hwm.high_dynamics, b['h'], hwm.command(b['h'], z_star))
        g_pred = frozen(low.phi, low.goal_input(low.decode(pred)))
        actor = (w * ((g_pred - target) ** 2).sum(-1)).mean()
    else:
        actor = -(w * hwm.actor.log_prob(mean.detach(), b['h'], z_star)).mean()
    loss = model + cfg.command_kl * kl + actor
    metrics = {'hwm/f_H_mse': model, 'hwm/kl': kl, 'hwm/actor_loss': actor}
    if cfg.plan_weight > 0:
        # Explicit f_H,phi, differentiated with respect to the command only.
        n = cfg.plan_batch
        h, zs = b['h'][:n], z_star[:n]
        plan, v = plan_term(hwm.low, frozen(hwm.high_dynamics, h, hwm.command(h, zs)), zs, cfg)
        loss, metrics = loss + plan, {**metrics, 'hwm/plan_v': v}
    return loss, metrics


def probe_loss(low, b, cfg):
    """Diagnostic xy decoder for the latent goal space. Never used for control."""
    with torch.no_grad():
        z = low.phi(b['low_goal'])
    target = (b['low_goal'][..., :2] - low.mean[:2]) / low.std[:2]
    loss = F.mse_loss(low.xy_probe(z), target)
    return loss, {'probe/xy_mse': loss}


def total_loss(agent, b, cfg):
    low = agent.low
    metrics, loss = {}, 0.0
    if cfg.stage in ('all', 'low'):
        for fn in (value_loss, worker_loss, low_dynamics_loss, probe_loss):
            l, m = fn(low, b, cfg)
            loss, metrics = loss + l, {**metrics, **m}
    if cfg.stage == 'low':
        return loss, metrics
    z_star, adv, w = high_weights(low, b, cfg)
    metrics.update({'high/adv': adv.mean(), 'high/w': w.mean()})
    for fn, method in ((director_loss, agent.director), (hwm_loss, agent.hwm)):
        l, m = fn(method, b, cfg, z_star, w)
        loss, metrics = loss + l, {**metrics, **m}
    return loss, metrics
