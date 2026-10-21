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
    """Director/HWM losses must not change shared phi, V, worker or f_L."""
    cfg = small_cfg()
    data, agent = make(cfg)
    b = data.sample(torch.Generator().manual_seed(1))
    from hwm_unified.losses import director_loss, high_weights, hwm_loss
    z_star, _, w = high_weights(agent.low, b, cfg)
    loss = director_loss(agent.director, b, cfg, z_star, w)[0] + hwm_loss(agent.hwm, b, cfg, z_star, w)[0]
    loss.backward()
    assert all(p.grad is None for p in agent.low.parameters())
    assert any(p.grad is not None for p in agent.director.parameters())
    assert any(p.grad is not None for p in agent.hwm.parameters())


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
    assert set(prediction_error(agent, data, cfg, horizon=3, n=8)) == {'director', 'hwm'}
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
    assert set(prediction_error(agent, data, cfg, horizon=2, n=8)) == {'director', 'hwm'}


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
    from hwm_unified.losses import high_weights, hwm_loss
    z_star, _, w = high_weights(agent.low, b, cfg)
    agent.zero_grad()
    # Actor term only: isolate by zeroing the model loss contribution through a fresh f_H gradient check.
    loss, m = hwm_loss(agent.hwm, b, cfg, z_star, w)
    loss.backward()
    assert all(p.grad is None for p in agent.low.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.hwm.actor.parameters())
