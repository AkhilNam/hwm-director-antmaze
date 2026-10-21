"""Experiment configuration shared by Director and HWM.

Everything except the high-level choice (Director manager vs HWM actor +
explicit f_H) is shared, so the two methods differ only in the variable the
unified framework (Section 9) asks us to isolate.
"""
from dataclasses import dataclass, asdict, field


@dataclass
class Config:
    # Data. split_seed fixes the train/val episode split; seed drives training randomness.
    dataset_id: str = 'D4RL/antmaze/umaze-v1'
    # 'state': (x, y) from the simulator. 'topview': (x, y) estimated from a 64x64 top-view image by a CNN
    # (rho = state estimator, Eq. 26); proprioception is unchanged. D4RL only.
    obs: str = 'state'
    val_fraction: float = 0.05
    split_seed: int = 0
    # Keep this many steps after an episode first reaches its own goal, then cut
    # (removes the expert's dead-end hovering). -1 keeps whole episodes.
    trim_after_goal: int = -1
    seed: int = 0

    # 'low' trains only the shared E/phi/V/pi_L/f_L (Step 1). 'high' loads a frozen
    # low level from low_checkpoint and trains Director and HWM on top (Steps 2-3).
    # 'all' trains everything jointly.
    stage: str = 'all'
    low_checkpoint: str = ''

    # Shared temporal abstraction: subgoal horizon and high-level period K.
    K: int = 25

    # Goal space. 'xy' feeds the ant's (x, y) into the learned goal encoder phi,
    # which matches the task goal g* exactly. 'full' uses the whole state.
    goal_input: str = 'xy'
    goal_dim: int = 10

    # Goal-conditioned value (HIQL-style action-free IQL on relabeled goals).
    discount: float = 0.99
    expectile: float = 0.7
    p_cur_goal: float = 0.2
    p_traj_goal: float = 0.5
    p_rand_goal: float = 0.3
    tau: float = 0.005
    # High-level actor goals. 'traj_uniform' (official HIQL, HGCDataset with
    # actor_p_trajgoal=1, actor_geom_sample=False) samples a future state of the same
    # trajectory uniformly up to its end, so long-range goals are trained. 'value' reuses
    # the value-goal mix (current / geometric future / random), the earlier behaviour.
    high_goal_sampling: str = 'traj_uniform'

    # Advantage-weighted regression temperatures, identical for both methods.
    beta_low: float = 3.0
    beta_high: float = 3.0
    max_weight: float = 100.0

    # HWM macro-action u and explicit f_H(s_t, u) -> s_{t+K}. 'actions': u = q(a_{t:t+K}), a compressed
    # action sequence. 'displacement': u = q(s_t, s_{t+K}), a latent displacement (Section 6 lists both).
    command_type: str = 'actions'
    # High-level actor for BOTH methods: 'gaussian' (one mode) or 'mixture' (mixture of Gaussians, which keeps
    # the multiple directions in diverse data apart instead of averaging them).
    high_actor: str = 'gaussian'
    # HWM actor target. 'command': weighted regression onto u = q(.) (imitating commands). 'outcome': choose u so
    # that the explicit f_H prediction lands on the advantageous data outcome, phi(G(f_H(h, u))) ~ phi(G(s_{t+K})),
    # with the same advantage weights and goal-space target as Director's manager. f_H itself is trained only by
    # its own prediction loss.
    hwm_actor_target: str = 'outcome'
    mixture_components: int = 5
    command_dim: int = 16
    command_kl: float = 1e-3

    # Both high levels also maximize V(f_H(h, u), g*) through their own f_H:
    # Director through the implicit (f_L, pi_L)^K rollout, HWM through f_H,phi.
    # Off by default: on UMaze it hurt Director (80% -> 68%) and left HWM unchanged
    # (62% -> 60%), consistent with exploiting model and value errors. Kept as an ablation.
    plan_weight: float = 0.0
    plan_batch: int = 256

    # Optimization.
    hidden: int = 512
    layers: int = 3
    batch_size: int = 1024
    lr: float = 3e-4
    steps: int = 300_000
    log_every: int = 1000
    eval_every: int = 50_000
    save_every: int = 50_000

    # Evaluation.
    eval_episodes: int = 50
    # 'auto' evaluates in whichever maze layout (env_spec or eval_env_spec) has the
    # fewest dataset positions inside its walls, preferring eval_env_spec on a tie;
    # 'train' / 'eval' force one.
    eval_env: str = 'auto'
    replan_every: int = 0   # 0 means every K steps, as in Eq. (9)-(10).
    # Near-goal handoff, identical for both methods: when V(s, g*) says the task goal
    # is within K steps, the worker gets phi(g*) itself instead of the high-level
    # subgoal. 0 disables it; 2 always gives the worker phi(g*) (flat control baseline).
    handoff: int = 1
    # Also hand off when the ant is within this many metres of the task goal (0 disables). Covers mazes where
    # V is poorly resolved right next to the goal (D4RL Medium).
    handoff_radius: float = 2.0
    device: str = 'auto'

    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
