"""Fast end-to-end checks on synthetic data and the live AntMaze simulator."""
import numpy as np
import torch

from hwm_unified.config import Config
from hwm_unified.data import OfflineData, synthetic_episodes
from hwm_unified.evaluate import evaluate_policy, prediction_error, wall_fraction, worker_reach
from hwm_unified.losses import total_loss
from hwm_unified.model import Agent

TRAIN_MAP = [[1, 1, 1, 1, 1], [1, 'g', 0, 0, 1], [1, 1, 1, 0, 1], [1, 'r', 0, 0, 1], [1, 1, 1, 1, 1]]
SPEC = {'id': 'AntMaze_UMaze-v4', 'max_episode_steps': 60,
        'kwargs': {'maze_map': TRAIN_MAP, 'reward_type': 'sparse', 'continuing_task': True, 'reset_target': False}}


def small_cfg(**kw):
    return Config(K=5, hidden=64, layers=2, batch_size=32, eval_episodes=2, **kw)


def make(cfg):
    data = OfflineData(synthetic_episodes(n_episodes=6, length=60), cfg, 'cpu')
    return data, Agent(cfg, *data.normalizer)


def test_shapes_and_relabeling():
    cfg = small_cfg()
    data, _ = make(cfg)
    b = data.sample(torch.Generator().manual_seed(0))
    assert b['s'].shape == (32, 29) and b['goal'].shape == (32, 2)
    assert b['h_actions'].shape == (32, cfg.K * 8)
    assert set(b['reward'].unique().tolist()) <= {-1.0, 0.0}
    assert torch.equal(b['mask'], -b['reward'])


def test_stop_gradients_isolate_high_levels():
    """High-level losses must not change shared phi, V, worker or f_L, for every preset."""
    from hwm_unified.losses import high_loss, high_targets
    from hwm_unified.model import HIGH_PRESETS
    cfg = small_cfg(high_levels=','.join(HIGH_PRESETS))
    data, agent = make(cfg)
    b = data.sample(torch.Generator().manual_seed(1))
    t = high_targets(agent.low, b, cfg)
    loss = sum(high_loss(hl, b, cfg, t)[0] for _, hl in agent.highs())
    loss.backward()
    assert all(p.grad is None for p in agent.low.parameters())
    for name, hl in agent.highs():
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in hl.actor.parameters()), name


def test_director_f_h_is_closed_loop_rollout():
    cfg = small_cfg()
    _, agent = make(cfg)
    h, g = torch.randn(4, 29), agent.low.phi(torch.randn(4, 2))
    s = h
    for _ in range(cfg.K):
        s = agent.low.low_dynamics(s, agent.low.act(s, g))
    assert torch.allclose(agent.director.high_transition(h, g), s)
    # Gamma is the identity for Director, f_H then phi for HWM.
    u = agent.director.command(h, g)
    assert torch.equal(agent.director.subgoal(h, u), u)
    v = agent.hwm.command(h, g)
    assert torch.allclose(agent.hwm.subgoal(h, v), agent.low.latent_goal_of_state(agent.hwm.high_transition(h, v)))


def test_training_step_and_live_rollout():
    cfg = small_cfg()
    data, agent = make(cfg)
    opt = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(5):
        loss, metrics = total_loss(agent, data.sample(), cfg)
        opt.zero_grad(); loss.backward(); opt.step()
        assert torch.isfinite(loss)
    assert {'director', 'hwm', 'implicit', 'f_L_open_loop'} <= set(prediction_error(agent, data, cfg, horizon=3, n=8))
    for name in ('director', 'hwm'):
        res = evaluate_policy(agent, name, SPEC, cfg, 'cpu', episodes=1)
        assert res['episodes'] == 1 and res['min_goal_distance'] > 0


def test_wall_fraction():
    # (-4, 0) is the wall cell (2, 1); (4, 0) is open in the training map.
    assert wall_fraction(SPEC, [[-4.0, 0.0]]) == 1.0
    assert wall_fraction(SPEC, [[4.0, 0.0]]) == 0.0


def test_worker_reach_restores_dataset_states():
    cfg = small_cfg()
    data, agent = make(cfg)
    res = worker_reach(agent, data, SPEC, cfg, 'cpu', n=3, radius=0.01)
    assert res['cases'] == 3 and 0 <= res['reached'] <= 1


def test_two_stage_training(tmp_path):
    """Stage high must leave the frozen low level bit-for-bit unchanged."""
    from hwm_unified.train import main
    common = ['--synthetic', '--K', '5', '--hidden', '32', '--layers', '2', '--batch-size', '16',
              '--log-every', '5', '--eval-every', '1000', '--save-every', '10', '--steps', '10']
    main(['--run-dir', str(tmp_path / 'low'), '--stage', 'low', *common])
    low = torch.load(tmp_path / 'low' / 'last.pt', weights_only=False)['agent']
    main(['--run-dir', str(tmp_path / 'high'), '--stage', 'high',
          '--low-checkpoint', str(tmp_path / 'low' / 'last.pt'), '--seed', '1', *common])
    high = torch.load(tmp_path / 'high' / 'last.pt', weights_only=False)['agent']
    for k, v in low.items():
        if k.startswith('low.'):
            assert torch.equal(v, high[k]), k
    assert any(not torch.equal(low[k], high[k]) for k in low if k.startswith('director.'))


def test_trim_after_goal():
    from hwm_unified.data import trim_after_goal
    s = np.zeros((11, 29), np.float32)
    s[:, 0] = np.arange(11)  # x moves 0..10; the goal sits at x = 4
    ep = {'states': s, 'actions': np.zeros((10, 8), np.float32), 'desired_goal': np.tile([4.0, 0.0], (11, 1))}
    (out,), info = trim_after_goal([ep], keep=2)
    assert len(out['actions']) == 6 and len(out['states']) == 7 and info['removed_frac'] == 0.4
    assert trim_after_goal([ep], keep=-1)[0][0] is ep


def test_high_goals_are_future_states_of_same_episode():
    cfg = small_cfg()
    data, _ = make(cfg)
    gen = torch.Generator().manual_seed(3)
    for _ in range(20):
        h = data.high_idx[torch.randint(len(data.high_idx), (256,), generator=gen)]
        u = torch.rand(256, generator=gen)
        hg = torch.round((h + 1) * (1 - u) + data.end[h] * u).long()
        assert torch.all(hg > h) and torch.all(hg <= data.end[h])
    b = data.sample(gen)
    assert b['h_goal'].shape == (32, 2)


def test_geodesic_goes_around_the_umaze_wall():
    from hwm_unified.evaluate import make_env
    from hwm_unified.metrics import Geodesic
    env = make_env(SPEC)
    geo = Geodesic(env.unwrapped.maze)
    d = geo.distance([-4.0, -4.0], [-4.0, 4.0])   # start and goal on either side of the wall
    env.close()
    assert 14.0 < d < 26.0                         # straight line would be 8 m
    assert abs(geo.distance([-4.0, 4.0], [-4.0, 4.0])) < 0.5


def test_subgoal_support_and_parameter_counts():
    from hwm_unified.metrics import SubgoalSupport, parameter_counts
    cfg = small_cfg()
    data, agent = make(cfg)
    sup = SubgoalSupport(data, cfg.K)
    i = int(data.high_idx[0])
    xy, fut = data.raw[i, :2].numpy()[None], data.raw[i + cfg.K, :2].numpy()[None]
    ok, _ = sup.check(xy, fut)
    assert ok.all()
    ok_far, _ = sup.check(xy, fut + 50.0)
    assert not ok_far.any()
    pc = parameter_counts(agent)
    assert pc['shared_total'] > 0 and pc['director_high'] > 0 and pc['hwm_high'] > 0


def test_displacement_command_mode():
    cfg = small_cfg(command_type='displacement')
    data, agent = make(cfg)
    loss, metrics = total_loss(agent, data.sample(torch.Generator().manual_seed(0)), cfg)
    assert torch.isfinite(loss) and 'hwm/f_H_mse' in metrics
    assert agent.hwm.command_encoder[0].in_features == 2 * 29
    assert {'director', 'hwm'} <= set(prediction_error(agent, data, cfg, horizon=2, n=8))


def test_mixture_high_actor_keeps_modes_apart():
    from hwm_unified.model import MixturePolicy
    torch.manual_seed(0)
    pol = MixturePolicy(3, 2, 64, 2, n=4)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    x = torch.zeros(512, 3)
    for _ in range(600):   # bimodal targets: (+2, 0) or (-2, 0) for the same input
        y = torch.where(torch.rand(512, 1) < 0.5, torch.tensor([[2.0, 0.0]]), torch.tensor([[-2.0, 0.0]]))
        loss = -pol.log_prob(y, x).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    out = pol(torch.zeros(1, 3))
    assert out[0, 0].abs() > 1.5      # a Gaussian would average to ~0
    cfg = small_cfg(high_actor='mixture')
    data, agent = make(cfg)
    loss, _ = total_loss(agent, data.sample(torch.Generator().manual_seed(0)), cfg)
    assert torch.isfinite(loss)


def test_hwm_outcome_actor_trains_only_actor():
    cfg = small_cfg(hwm_actor_target='outcome')
    data, agent = make(cfg)
    b = data.sample(torch.Generator().manual_seed(2))
    from hwm_unified.losses import high_loss, high_targets
    t = high_targets(agent.low, b, cfg)
    agent.zero_grad()
    loss, m = high_loss(agent.hwm, b, cfg, t)
    loss.backward()
    assert all(p.grad is None for p in agent.low.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.hwm.actor.parameters())


def test_spectrum_presets_train_and_roll_out():
    """M0..M4 (+ capacity-matched M2) train side by side and report the new closed-loop metrics."""
    from hwm_unified.model import n_params
    cfg = small_cfg(high_levels='director,m1,m2,m2w,m3,hwm', hwm_actor_target='outcome')
    data, agent = make(cfg)
    opt = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(3):
        loss, metrics = total_loss(agent, data.sample(), cfg)
        opt.zero_grad(); loss.backward(); opt.step()
        assert torch.isfinite(loss)
    assert {'m1/actor_loss', 'm2/actor_loss', 'm3/f_H_mse', 'hwm/f_H_mse'} <= set(metrics)
    assert agent.m3.command_type == 'displacement' and agent.hwm.command_type == 'actions'
    # The capacity-matched M2 has (nearly) as many high-level parameters as HWM; plain M2 has far fewer.
    assert abs(n_params(agent.m2w) - n_params(agent.hwm)) / n_params(agent.hwm) < 0.05
    assert n_params(agent.m2) < 0.5 * n_params(agent.hwm)
    h, z = torch.randn(4, 29), agent.low.phi(torch.randn(4, 2))
    for name, hl in agent.highs():
        u = hl.command(h, z)
        g = hl.subgoal(h, u)
        assert g.shape == (4, cfg.goal_dim) and torch.allclose(g.norm(dim=-1), torch.full((4,), cfg.goal_dim ** 0.5), atol=1e-4)
        assert (hl.subgoal_xy(h, u) is None) == (hl.output == 'latent'), name
        assert hl.predicted_state(h, u).shape == (4, 29)
    for name in ('m1', 'm2'):
        res = evaluate_policy(agent, name, SPEC, cfg, 'cpu', episodes=1)
        assert res['own_pred_err_m'] is not None and res['manifold_residual'] is not None
    # phi of a position inside the maze lies on the grid manifold (residual ~ 0); the residual measures distance to it.
    from hwm_unified.evaluate import goal_grid, make_env
    env = make_env(SPEC)
    grid = goal_grid(agent, env.unwrapped.maze, res=0.25)
    env.close()
    on = agent.low.phi(torch.tensor([[0.0, 0.0], [4.0, 4.0]]))
    assert torch.cdist(on, grid).min(-1).values.max() < 0.2


def test_state_output_subgoal_is_phi_of_predicted_state():
    cfg = small_cfg(high_levels='m2')
    _, agent = make(cfg)
    h, z = torch.randn(4, 29), agent.low.phi(torch.randn(4, 2))
    u = agent.m2.command(h, z)
    assert torch.allclose(u, h + agent.m2.actor(h, z))
    assert torch.allclose(agent.m2.subgoal(h, u), agent.low.phi(agent.low.decode(u)[:, :2]))
    assert torch.allclose(agent.m2.subgoal_xy(h, u), agent.low.decode(u)[:, :2])


def test_old_checkpoint_keys_upgrade():
    from hwm_unified.model import upgrade_state_dict
    cfg = small_cfg()
    _, agent = make(cfg)
    old = {k.replace('director.actor.', 'director.manager.'): v for k, v in agent.state_dict().items()}
    assert any(k.startswith('director.manager.') for k in old)
    _, fresh = make(cfg)
    fresh.load_state_dict(upgrade_state_dict(old))
    for k, v in agent.state_dict().items():
        assert torch.equal(v, fresh.state_dict()[k]), k


def test_hiql_preset():
    """Internal HIQL: relative phi([s; g]) on full goals, fixed low offset, const std, raw obs, online target phi."""
    from hwm_unified.config import PRESETS
    from hwm_unified.losses import high_loss, high_targets
    p = {k: v for k, v in PRESETS['hiql'].items() if k not in ('steps', 'val_fraction')}
    cfg = small_cfg(**p)
    data, agent = make(cfg)
    low = agent.low
    assert low.relative and low.target_phi is None and low.phi.net[0].in_features == 58
    # Parameter counts equal OGBench's (printed from the official network at a977253).
    from hwm_unified.model import n_params
    full = Config(**{**p, 'high_levels': 'hiql'})
    big = Agent(full, np.zeros(29), np.ones(29))
    assert (n_params(big.low.phi), n_params(big.hiql.actor), n_params(big.low.worker), n_params(big.low.value)) == \
        (563722, 560650, 549896, 1098754)
    # OGBench layer order: Linear -> GELU -> LayerNorm.
    assert [type(m).__name__ for m in big.low.phi.net[:3]] == ['Linear', 'GELU', 'LayerNorm']
    assert torch.equal(low.mean, torch.zeros(29)) and torch.equal(low.std, torch.ones(29))
    assert not any(n.endswith('log_std') for n, _ in low.worker.named_parameters())
    assert agent.high_names == ['hiql'] and agent.hiql.actor.mean[0].in_features == 29 + 29
    b = data.sample(torch.Generator().manual_seed(0))
    assert b['goal'].shape == (32, 29)
    # Relative goals depend on the state they are seen from.
    s2 = b['s'][torch.randperm(32)]
    assert not torch.allclose(low.goal(b['s'], b['goal']), low.goal(s2, b['goal']))
    t = high_targets(low, b, cfg)
    high_loss(agent.hiql, b, cfg, t)[0].backward()
    assert all(p.grad is None for p in low.parameters())
    agent.zero_grad()
    opt = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(3):
        loss, _ = total_loss(agent, data.sample(), cfg)
        opt.zero_grad(); loss.backward(); opt.step()
        assert torch.isfinite(loss)
    res = evaluate_policy(agent, 'hiql', SPEC, cfg, 'cpu', episodes=1)
    assert res['episodes'] == 1 and res['manifold_residual'] is None and res['handoff_frac'] == 0


def test_hiql_sampling_options():
    cfg = small_cfg(low_goal_offset='fixed', high_samples='clip', high_levels='director')
    data, _ = make(cfg)
    assert torch.equal(data.high_idx, data.trans_idx)
    gen = torch.Generator().manual_seed(0)
    for _ in range(5):
        b = data.sample(gen)
        assert torch.isfinite(b['h_next']).all()
    # Fixed offset: label every state's x with its index; the worker's goal is then exactly min(i + K, end).
    data.raw[:, 0] = torch.arange(data.n, dtype=torch.float32)
    data.mean.zero_(); data.std.fill_(1.0)
    b = data.sample(gen)
    i = b['s'][:, 0].round().long()
    assert torch.equal(b['low_goal'][:, 0].round().long(), torch.minimum(i + cfg.K, data.end[i]))
    h = b['h'][:, 0].round().long()
    assert torch.equal(b['h_next'][:, 0].round().long(), torch.minimum(h + cfg.K, data.end[h]))
    assert (h + cfg.K > data.end[h]).any()   # clipped samples near the episode end are used
    import pytest
    with pytest.raises(AssertionError):
        make(small_cfg(high_samples='clip', high_levels='hwm', command_type='actions'))


def test_cli_preset_and_bool_flags(tmp_path):
    from hwm_unified.train import main
    main(['--run-dir', str(tmp_path / 'h'), '--synthetic', '--preset', 'hiql', '--K', '5', '--hidden', '32',
          '--layers', '2', '--batch-size', '16', '--log-every', '5', '--eval-every', '1000', '--save-every', '10',
          '--steps', '10', '--normalize-obs', 'true'])
    import json
    c = json.loads((tmp_path / 'h' / 'config.json').read_text())
    assert c['goal_rep'] == 'relative' and c['high_levels'] == 'hiql' and c['normalize_obs'] is True
    assert c['steps'] == 10   # explicit flags override the preset


def test_goal_clipped_high_target():
    """high_target='goal_clip': the K-step target never passes the sampled high-level goal (OGBench HGCDataset)."""
    cfg = small_cfg(high_target='goal_clip', high_samples='clip', high_levels='director')
    data, _ = make(cfg)
    data.raw[:, 0] = torch.arange(data.n, dtype=torch.float32)
    data.mean.zero_(); data.std.fill_(1.0)
    b = data.sample(torch.Generator().manual_seed(0))
    h, hg, hn = (b[k][:, 0].round().long() for k in ('h', 'h_goal', 'h_next'))
    assert torch.equal(hn, torch.minimum(torch.minimum(h + cfg.K, data.end[h]), hg))
    assert (hn == hg).any() and (hn < hg).any()
    assert torch.equal(b['h_subgoal'][:, 0].round().long(), hn)


def test_diagnostics_with_clipped_high_samples():
    """K-step diagnostics must stay in range when high-level samples include states near episode ends (HIQL)."""
    from hwm_unified.metrics import SubgoalSupport
    cfg = small_cfg(high_samples='clip', high_target='goal_clip', high_levels='director')
    data, agent = make(cfg)
    assert len(data.high_idx) > len(data.full_idx) and torch.all(data.full_idx + cfg.K <= data.end[data.full_idx])
    res = worker_reach(agent, data, SPEC, cfg, 'cpu', n=3, radius=0.01)
    assert res['cases'] == 3
    SubgoalSupport(data, cfg.K)
    assert 'director' in prediction_error(agent, data, cfg, horizon=2, n=8)
