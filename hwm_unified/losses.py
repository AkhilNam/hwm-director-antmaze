"""Offline training objectives (spec Sections 4-8).

The shared value, worker and f_L are trained once. Every high level uses the same advantage weights, computed from
the same shared value on the same high-level samples, and the same target latent goal y = phi(G(s_{t+K})). High levels
differ only in their HighLevel axes (output, loss, command type); stop-gradients keep them off the shared weights.
"""
import torch
import torch.nn.functional as F

from .model import frozen, implicit_transition


def expectile_loss(adv, diff, expectile):
    weight = torch.where(adv >= 0, expectile, 1 - expectile)
    return (weight * diff ** 2).mean()


def awr_weight(adv, beta, max_weight):
    return torch.exp(beta * adv).clamp(max=max_weight)


def plan_term(low, pred, z_star, cfg):
    """Maximize V(f_H(h, u), g*) through a method's own f_H, scale-normalized as in TD3+BC."""
    v1, v2 = frozen(low.value, pred, z_star)
    v = (v1 + v2) / 2
    return -cfg.plan_weight * v.mean() / v.abs().mean().detach().clamp_min(1e-3), v.mean()


def value_loss(low, b, cfg):
    """Action-free IQL on hindsight-relabeled goals (HIQL's GCIVL).

    Absolute goals use one z for s and s'. Relative goals are encoded from each state, phi([s; g]) and phi([s'; g]),
    and the target network uses its own copy of phi when target_phi='copy'.
    """
    z = low.goal(b['s'], b['goal'])
    with torch.no_grad():
        if low.relative or low.target_phi is not None:
            z_t, zn_t = low.goal(b['s'], b['goal'], target=True), low.goal(b['s_next'], b['goal'], target=True)
        else:
            z_t = zn_t = z.detach()
        nv1, nv2 = low.target_value(b['s_next'], zn_t)
        v1_t, v2_t = low.target_value(b['s'], z_t)
        q = b['reward'] + cfg.discount * b['mask'] * torch.minimum(nv1, nv2)
        adv = q - (v1_t + v2_t) / 2
        q1 = b['reward'] + cfg.discount * b['mask'] * nv1
        q2 = b['reward'] + cfg.discount * b['mask'] * nv2
    v1, v2 = low.value(b['s'], z)
    loss = expectile_loss(adv, q1 - v1, cfg.expectile) + expectile_loss(adv, q2 - v2, cfg.expectile)
    return loss, {'value/loss': loss, 'value/v': v1.mean(), 'value/adv': adv.mean()}


def worker_loss(low, b, cfg):
    """pi_L: AWR toward a latent subgoal 1..K (or exactly K) steps ahead."""
    with torch.no_grad():
        g = low.goal(b['s'], b['low_goal'])
        g_next = low.goal(b['s_next'], b['low_goal']) if low.relative else g
        adv = low.v(b['s_next'], g_next) - low.v(b['s'], g)
        w = awr_weight(adv, cfg.beta_low, cfg.max_weight)
    loss = -(w * low.worker.log_prob(b['a'], b['s'], g)).mean()
    return loss, {'worker/loss': loss, 'worker/adv': adv.mean(), 'worker/w': w.mean()}


def low_dynamics_loss(low, b, cfg):
    loss = F.mse_loss(low.low_dynamics(b['s'], b['a']), b['s_next'])
    return loss, {'f_L/mse': loss}


def probe_loss(low, b, cfg):
    """Diagnostic xy decoder for the latent goal space. Never used for control."""
    with torch.no_grad():
        z = low.goal(b['s'], b['low_goal'])
    x = torch.cat([b['s'], z], -1) if low.relative else z
    target = (b['low_goal'][..., :2] - low.mean[:2]) / low.std[:2]
    loss = F.mse_loss(low.xy_probe(x), target)
    return loss, {'probe/xy_mse': loss}


def high_targets(low, b, cfg):
    """Shared high-level quantities: latent task goals, target subgoal y, AWR weights (progress toward g* in K steps)."""
    with torch.no_grad():
        z_star = low.goal(b['h'], b['h_goal'])
        z_star_next = low.goal(b['h_next'], b['h_goal']) if low.relative else z_star
        adv = low.v(b['h_next'], z_star_next) - low.v(b['h'], z_star)
        y = low.goal(b['h'], b['h_subgoal'])
        return {'z_star': z_star, 'y': y, 'adv': adv, 'w': awr_weight(adv, cfg.beta_high, cfg.max_weight)}


def high_loss(hl, b, cfg, t):
    """One high level's loss: its actor term, plus f_H's own prediction loss for command outputs."""
    low, h, w, y = hl.low, b['h'], t['w'], t['y']
    c = hl.actor_goal(h, b['h_goal']).detach()
    metrics, loss = {}, 0.0
    if hl.explicit_f_H:
        mean, log_std = hl.encode_command(b['h_actions'], h, b['h_next'])
        u = mean + torch.randn_like(mean) * log_std.exp()
        model = F.mse_loss(hl.high_dynamics(h, u), b['h_next'])
        kl = 0.5 * (mean ** 2 + (2 * log_std).exp() - 1 - 2 * log_std).sum(-1).mean()
        loss = model + cfg.command_kl * kl
        metrics.update({f'{hl.name}/f_H_mse': model, f'{hl.name}/kl': kl})

    if hl.loss_type == 'nll':
        actor = -(w * hl.actor.log_prob(y, h, c)).mean()
    elif hl.loss_type == 'command_nll':
        actor = -(w * hl.actor.log_prob(mean.detach(), h, c)).mean()
    else:
        # Squared error in goal space between the subgoal the actor would produce and the data outcome. f_H and phi
        # are called with frozen weights, so this term trains only the actor.
        x = hl.actor(h, c)
        if hl.output == 'latent':
            g = F.normalize(x, dim=-1) * low.phi.scale
        else:
            s_hat = h + x if hl.output == 'state' else frozen(hl.high_dynamics, h, x)
            g = low.latent_goal_of_state(s_hat, ref=h, freeze=True)
        actor = (w * ((g - y) ** 2).sum(-1)).mean()
    loss = loss + actor
    metrics[f'{hl.name}/actor_loss'] = actor

    if cfg.plan_weight > 0:
        # Maximize V(own prediction of s_{t+K}, g*) through the high level's own f_H, differentiated w.r.t. u only.
        n = cfg.plan_batch
        hn, cn, zs = h[:n], c[:n], t['z_star'][:n]
        u = hl.command(hn, cn)
        if hl.output == 'latent':
            pred = implicit_transition(low, hn, u, hl.K, freeze=True)
        elif hl.output == 'state':
            pred = u
        else:
            pred = frozen(hl.high_dynamics, hn, u)
        plan, v = plan_term(low, pred, zs, cfg)
        loss = loss + plan
        metrics[f'{hl.name}/plan_v'] = v
    return loss, metrics


def total_loss(agent, b, cfg):
    low = agent.low
    metrics, loss = {}, 0.0
    if cfg.stage in ('all', 'low'):
        for fn in (value_loss, worker_loss, low_dynamics_loss, probe_loss):
            l, m = fn(low, b, cfg)
            loss, metrics = loss + l, {**metrics, **m}
    if cfg.stage == 'low':
        return loss, metrics
    t = high_targets(low, b, cfg)
    metrics.update({'high/adv': t['adv'].mean(), 'high/w': t['w'].mean()})
    for _, hl in agent.highs():
        l, m = high_loss(hl, b, cfg, t)
        loss, metrics = loss + l, {**metrics, **m}
    return loss, metrics
