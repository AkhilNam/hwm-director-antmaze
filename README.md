# Unified hierarchical world model: Director and HWM

**Results:** `docs/RESULTS_D4RL.md` (main, original D4RL AntMaze) · full tables `docs/FINAL_TABLE_D4RL.md` · earlier Minari results `docs/RESULTS_2026-10-21.md`.


Implements the professor's four-step plan from `hierarchical_world_model_unified.pdf`:
one codebase where Director and HWM are two instantiations of
M_hier = (π_H, f_H, π_L, f_L), trained offline on the same top-view-state AntMaze data.

| | Shared (Step 1) | Director (Step 2) | HWM (Step 3) |
|---|---|---|---|
| E | fixed 29D state normalization | shared | shared |
| goal space | learned φ(x, y) ∈ R^10 | shared | shared |
| π_L | goal-conditioned worker, AWR | shared | shared |
| f_L | one-step residual MLP | shared | shared |
| π_H | | manager → latent goal | high actor → macro-action u |
| Γ | | identity (Eq. 28) | φ(G(f_H(h, u))) (Eq. 37) |
| f_H | | (f_L, π_L)^K rollout (Eq. 30) | explicit f_H,φ(h, u) → s_{t+K} (Eq. 36) |

Code: `hwm_unified/model.py` (the M_hier classes), `losses.py`, `data.py`, `evaluate.py`, `train.py`.

## Modular components (branch `modular-refactor`)

Every component is now a config axis. The full specification and audit are in `docs/manuscript/unified_spec.pdf`.

- **High levels**: one `HighLevel` class built from `output` (latent / state / command), `loss` (nll / se / command_nll),
  `command_type`, and `actor_goal`. Named presets in `model.HIGH_PRESETS` (`director`=M0, `m1`, `m2`, `m2w`, `m3`, `hwm`=M4,
  `hiql`). Any subset trains side by side on identical batches: `--high-levels director,m1,m2,m2w,m3,hwm`.
- **Low level**: `goal_rep` (absolute / relative), `goal_input`, `normalize_obs`, `policy_std`, `low_goal_offset`,
  `high_samples`, `high_target`, `target_phi`, `mlp_style`.
- **Internal HIQL**: `--preset hiql` matches OGBench `impls/agents/hiql.py` at a977253 (same parameter counts, losses,
  sampling, and per-step execution). Explicit flags override the preset.
- The default config reproduces the previous code bit for bit, and old checkpoints still load.

```
python -m hwm_unified.train --run-dir runs/spectrum_s0 --stage high --low-checkpoint runs/low/step_0300000.pt \
    --high-levels director,m1,m2,m2w,m3,hwm --hwm-actor-target outcome
python -m hwm_unified.train --run-dir runs/hiql_internal_s0 --preset hiql --dataset-id d4rl:antmaze-medium-diverse-v2
```

## Training recipe

Offline, policy-only at test time (no MPC for either method, Section 9.3), following HIQL
(Park et al., 2023), the published offline version of Director's idea:

- **Value**: V(s, φ(g)) learned by action-free IQL on hindsight-relabeled goals
  (current / future-in-episode / random), reward −1 until the goal is reached. This avoids
  the sparse-reward problem that stopped the online baseline: every state is somebody's goal.
- **Worker π_L**: advantage-weighted regression toward φ(x, y) of a state 1..K steps ahead.
- **Director manager**: AWR regression of φ(x, y) of s_{t+K}, weighted by exp(β·[V(s_{t+K}, g*) − V(s_t, g*)]).
- **HWM**: macro-action u = q(a_{t:t+K}) (a compressed action sequence), f_H(s_t, u) ≈ s_{t+K},
  and a high actor regressing u with **the same** advantage weights as Director.
- **Planning through f_H** (`plan_weight`, default 0, ablation only): both high levels additionally maximize
  V(f_H(h, u), g*) by backpropagating through their own f_H with its weights frozen. Director goes through
  the implicit (f_L, π_L)^K rollout and HWM through the explicit f_H,φ. This is the policy-learning
  counterpart of HWM's original planning, which searches over f_H, while test-time compute stays matched.
  The advantage-weighted term keeps commands close to the data. On UMaze it hurt Director and did not
  help HWM, so it is off by default.
- **Near-goal handoff** (`handoff`, default 1, identical for both methods): when V(s, g*) says the task goal
  is within K steps, the worker gets φ(g*) instead of the high-level subgoal. Without it both methods stall
  about 1 m short of the goal, because the dataset's expert hovers around per-episode goal positions that
  differ by up to ±1 m, so the high level learns "stay here" near the goal. The original HWM uses the same idea,
  with flat low-level planning for the final steps. A flat control, where the worker always gets φ(g*), scores 0%
  on UMaze, so the hierarchy is what navigates.
- **Trimming the expert's hovering** (`trim_after_goal`, 25 in the current runs): in D4RL UMaze, 92% of episodes reach
  their own goal (median step 217 of 700) and then hover there, which is 60% of all transitions. With hindsight
  relabeling, those hovering states are dead ends: no data leaves them, so V(s, g) ≈ −1/(1−γ) for any other goal.
  Measured on the full-size Stage 1: V near the goal (0.5–2 m) has median −60 to −78, *worse* than at 2–4 m (−28).
  Both high levels therefore stall about 1 m short, and the value-based handoff never fires. Cutting each episode
  25 steps after its first arrival removes those tails (59.7% of transitions). This is data preprocessing for the
  shared Stage 1, so it affects both methods identically.
- **Two stages**: `--stage low` trains the shared E/φ/V/π_L/f_L (Step 1). `--stage high --low-checkpoint ...`
  freezes it and trains only Director's manager and HWM's high level (Steps 2–3); a test checks that the frozen
  weights stay bit-for-bit identical.

Director and HWM use the same batches, the same weights and the same shared low level; stop-gradients
(tested in `tests/test_smoke.py`) keep the high levels from modifying the shared weights. So the only
experimental variable is whether f_H is learned explicitly (Section 9, Eq. 51).

Documented adaptations: state input rather than pixels; a learned goal encoder on (x, y) as the latent
goal space instead of RSSM features; AWR objectives instead of Director's imagined actor-critic.
K = 25 by default (HIQL's AntMaze subgoal horizon); the subgoal is held for K steps (Eq. 9–10)
unless `--replan-every` is set.

## Metrics (Section 9.5)

`python -m hwm_unified.full_eval <checkpoint> --replan-every {1|25}` reports every Section 9.5 metric for both
methods on the same seeds:

| Metric | How it is measured |
|---|---|
| Success rate | Fixed D4RL start → goal (dataset's eval layout when its walls match the data), 100 episodes |
| Path efficiency | Path length to success ÷ geodesic shortest reachable path (fine-grid Dijkstra, walls inflated 0.4 m) |
| Subgoal validity | Fraction of subgoals within 0.5 m of some K-step future in the data that starts within 1 m of the current position (G_D(h), Eq. 53) |
| Subgoal reachability | Worker within 0.5 m of the subgoal after K steps in episodes; plus the restored-state worker test on held-out data (exact-K, any-time-within-K, within-2K) |
| Long-horizon prediction error (with `command_type=displacement`, the HWM command is encoded from the true next state, so this checks that f_H lands where the command says, like Director's metric with its hindsight subgoal) | Error of h_{τ+m}, m = 1..8, on held-out episodes; mean and median (the median is robust to rare runaway f_L rollouts) |
| OOD sensitivity | Success from starts in every open maze cell, grouped by dataset coverage of the start cell (low/mid/high terciles) |
| Compute cost | Parameters per component; ms per high-level decision and per low-level step; training steps/s in `train.jsonl` |

`maze_check.json` (written at training start) records the dataset positions inside walls for each layout.

## Running

Local smoke test (synthetic data, no download):

```sh
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest
.venv/bin/python -m pytest -q tests
.venv/bin/python -m hwm_unified.train --run-dir runs/smoke --synthetic --steps 300 --eval-every 300
```

Real runs go on AWS (the Minari dataset is about 600 MB and is downloaded on the instance):

```sh
scripts/aws/preflight.sh            # credentials and GPU quota; launches nothing
scripts/aws/launch.sh               # g4dn.xlarge, shuts itself off after MAX_HOURS
scripts/aws/setup.sh                # copy code, build the environment
scripts/aws/run.sh umaze_s0 --seed 0
scripts/aws/status.sh
scripts/aws/fetch.sh                # logs and metrics only, never checkpoints
scripts/aws/stop.sh                 # or --terminate when finished
```

## Modal and the AWS mirror

Full-size runs currently go on Modal (`scripts/modal/app.py`, app `hwm-unified`, volume `hwm-unified-runs`).
`scripts/modal/launch.py` enforces a hard $100 cap: each job reserves hours × $2.60 and has a matching time limit,
and the ledger is in `scripts/modal/ledger.json`.

Everything is mirrored to `s3://hwm-unified-038323432951`:

- `modal-runs/`: every Modal run (logs, metrics, **checkpoints**), synced hourly by the scheduled Modal
  function `sync_to_s3`, which uses a key that can only read and write this bucket.
- `runs/`: AWS CPU runs (synced from the instance every 10 minutes).
- `code/`: code snapshots; `code/unified-latest.tar.gz` is the most recent.

Migrating to AWS GPU: `scripts/aws/launch.sh` (with `INSTANCE_TYPE=g6e.xlarge` or `g5.xlarge`), `setup.sh`, then on the
instance `aws s3 sync s3://hwm-unified-038323432951/modal-runs/umaze_low_s0 runs/umaze_low_s0` and train with
`--stage high --low-checkpoint runs/umaze_low_s0/step_0600000.pt`. The dataset re-downloads from Minari.
