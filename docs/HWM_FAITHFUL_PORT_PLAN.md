# Faithful HWM Port Plan

**Status:** Architecture plan complete. **M1–M8 implemented**. Corrected full L1 retrain **`13207553` COMPLETED**. Validation **`13258144` COMPLETED**. **M9 = MOSTLY RESOLVED**. **M10 = MOSTLY RESOLVED** (training). Full L2 **`13260066` COMPLETED**. Post-train eval **`13264568` medium 22.5% and hard `13325429` 17.5% are INVALID** (unpinned starts). Pin fix in `DiverseMazeEnvAdapter.reset`; official-start medium job **`13348145`**. Not ready for a controlled Director-vs-HWM comparison until pinned numbers exist.

**Date:** 2026-09-09 (M1–M4); M5–M9: 2026-09-10; render validation: 2026-09-11; L1 train: 2026-09-13–14; M9 eval: 2026-09-14; M9 blocker diagnosis: 2026-09-14; local-control: 2026-09-14; latent diag: 2026-09-14; VICReg-scale: 2026-09-14; f_L RNG fix: 2026-09-14; corrected retrain: 2026-09-14–15; corrected validation: 2026-09-16; M10 L2 smoke+launch: 2026-09-16; M10 close: 2026-09-16; hierarchy gap diagnosis: 2026-09-18–19

**Original HWM reference:** [kevinghst/HWM_PLDM](https://github.com/kevinghst/HWM_PLDM) at SHA `e197375b844692a0a2e1342889f95a78edced07a` (read-only). Local clone used for tracing: `hwm-original-repro`.

**Unified repo:** [AkhilNam/hwm-director-antmaze](https://github.com/AkhilNam/hwm-director-antmaze). Existing simplified Director/HWM is the **raw-state baseline** and must remain reproducible.

**First validation target:** original Diverse Maze hierarchical planning, not AntMaze.

**Reference original-code reproduction (already obtained, do not overwrite):**

| Split | Our original-code result | Paper (approx.) |
| --- | --- | --- |
| medium | 82.5% | ~95% |
| hard | 90.0% | ~83% |

Source of our numbers: original eval summary `l2_d4rl_medium_planning_success_rate = 0.825`, `l2_d4rl_hard_planning_success_rate = 0.9`.

---

## 0. How to read this document

Original HWM is **not** a raw-state MLP plus a candidate-Q manager. It is a two-level Joint-Embedding Predictive Architecture (HJEPA / PLDM) with:

1. a **learned visual representation** (Level-1 encoder),
2. a **Level-1 residual conv predictor** over primitive 2D actions,
3. a **Level-2 residual conv predictor** over inferred latent macro-actions `z`,
4. **hierarchical MPPI** (no learned `pi_H` network).

Professor Wu's abstraction `M_hier = (pi_H, f_H, pi_L, f_L)` is still the right scientific language, but the original HWM mapping is imperfect. The imperfect parts are called out in Section 7 rather than forced.

Naming in *our* repo going forward:

| Name | Meaning | Code location |
| --- | --- | --- |
| `HWMRawState` | Current simplified HWM (identity `E`, 29D AntMaze, MLP `f_H`, candidate/`Q_H`) | existing `src/hwm_director/` — **do not replace** |
| `HWMFaithful` | New independently implemented HWM targeting original Diverse Maze | proposed `src/hwm_faithful/` |

---

## 1. End-to-end original HWM dataflow

### 1.1 Two-stage training (verified from YAML + `train.py`)

The ICML Diverse Maze system is trained in **two stages**, not jointly.

**Stage A — Level 1 only** (`pldm/configs/diverse_maze/icml/large_diverse_25maps.yaml`):

- `hjepa.disable_l2: true`
- `hjepa.train_l1: true`
- `hjepa.freeze_l1: false`
- Objectives: `VICRegObs`, `IDM`, `PredictionProprio`
- Data: `maze2d_large_diverse_25maps` images + `data.p`
- Sequence length `n_steps = 15`

**Stage B — Level 2 on frozen Level 1** (`large_diverse_25maps_l2.yaml`):

- `train_l1: false`, `freeze_l1: true`, `load_l1_only: true`
- Loads a pretrained L1 checkpoint
- `disable_l2: false`
- Objectives: `PredictionObs`, `PredictionProprio`
- VICReg coefficients appear in the YAML but are **not** in `objectives_l2.objectives` (unused for L2)
- L2 sequence: `l2_n_steps = 6`, `l2_step_skip = 10`

This matches the checkpoint name used in reproduction: `load_from_l1248-seed248_epoch=5_sample_step=10789632.ckpt`.

### 1.2 Observation pipeline

Point-mass maze (`maze2d_large_diverse`), **not** Ant.

- Simulator state: `(x, y, vx, vy)` in `R^4`
- Images: top-down RGB, **98×98**, rendered from `(x, y)`
- Primitive action: 2D (`R^2`), typically acceleration/force in `[-1, 1]` after bounding
- Dataset generation and eval both use `action_repeat = 4`, `action_repeat_mode = 'id'`
  - one dataset / planner step = four identical physics steps
- Offline training data: 25 maze layouts, 2000 episodes/layout, episode length 100 wrapper steps (`pldm_envs/diverse_maze/configs/maze2d_large/25maps.yaml`)
- HuggingFace snapshot used by the authors: `kevinghst/maze2d-large-diverse-25maps`

### 1.3 Forward pass at training time (`HJEPA.forward_posterior`)

For the L2 config (`train_l1 = false`):

1. Dataset returns **subsampled** image sequence `l2_states` and **chunked** primitive actions `l2_actions`.
2. Frozen L1 backbone encodes each subsampled image + proprio vel → spatial representation.
3. L2 backbone is `identity_encoder`: it concatenates L1 `obs_component` and L1 `proprio_component`. It does **not** mean the whole HWM is identity/raw-state.
4. For each L2 step, a posterior MLP maps the 10-step primitive-action chunk → latent `z ∈ R^8` (deterministic mean).
5. L2 conv predictor residual-predicts the next L1 representation, conditioned on `z`.
6. Losses compare predicted vs encoded L2 `obs_component` and `proprio_component`.

### 1.4 Forward pass at planning time

No posterior. MPPI proposes `z` sequences (L2) and primitive action sequences (L1). Predictors are rolled out open-loop in representation space. The environment is queried only for the first primitive action of the L1 plan, then the real image is re-encoded.

### 1.5 Evaluation

`Evaluator.evaluate()`:

1. Train location **probers** (linear/conv maps from `obs_component` → `(x, y)`). Used for plots, not for the success bit.
2. If `eval_l2` and not `disable_l2_planning`: run `HierarchicalD4RLMPCEvaluator` on medium and hard start/goal files.
3. Success = binary env reward = `||xy - target_xy||_2 < 0.5`.

The L2 YAML sets `disable_planning: true` (skips **flat L1-only** planning) and `disable_l2_planning: false` (runs hierarchical planning).

---

## 2. Shape-level walkthrough

Shapes below are traced from:

- encoder config `d4rl_a` + 98×98 input + conv arithmetic
- `MeNet6`, `IdentityEncoder`, `ConvPredictor`, `SequencePredictor`
- `D4RLDataset.__getitem__`
- `JEPA` posterior_input_dim override
- `TwoLvlPlanner` / `MPPIPlanner` / `LearnedDynamics`

`B` is batch (training) or number of parallel envs (planning). Time is leading in the model (`T × B × ...`) after `transpose(0, 1)` in `train.py`.

### 2.1 Level-1 encoder

```
image I_t                          [B, 3, 98, 98]
proprio vel v_t = (vx, vy)         [B, 2]

late proprio expander (id_expand):
  v_t tiled spatially              [B, 2, 43, 43]

visual conv (d4rl_a, 5 layers):
  98 → 94 → 45 → 43 → 43 → 43
obs_component o_t                  [B, 16, 43, 43]
proprio_component p_t              [B,  2, 43, 43]
encodings h_t = concat(o_t, p_t)   [B, 18, 43, 43]   ← fused L1 state
```

`backbone_width_factor: 2` is present in YAML and in `BackboneConfig`, but **no Python code reads it**. Actual channels are those in `ENCODER_LAYERS_CONFIG["d4rl_a"]`.

L1 `input_dim: 4` in YAML is also unused; `Trainer` infers `input_dim` from the dataset tensor (`[3, 98, 98]`).

### 2.2 Level-1 predictor (`conv2` / `d4rl_b_p`)

```
h_t                                [B, 18, 43, 43]
a_t primitive action               [B, 2]
action expander (arch = id):       [B,  2, 43, 43]
concat                             [B, 20, 43, 43]
conv residual → ĥ_{t+1}            [B, 18, 43, 43]
  split last 2 channels as proprio
predicted obs                      [B, 16, 43, 43]
predicted proprio                  [B,  2, 43, 43]
```

`z_dim = 0` at Level 1. The predictor is conditioned on primitive actions only.

Training sequence (`n_steps = 15`):

```
images                             [15, B, 3, 98, 98]
actions                            [14, B, 2]
encoded h                          [15, B, 18, 43, 43]
predictions (incl. t=0 copy)       [15, B, 18, 43, 43]
loss uses timesteps 1..14 vs encoded 1..14
```

### 2.3 Level-2 input and latent `z`

`l2_n_steps = 6`, `l2_step_skip = 10`:

```
wrapper-time window length         = 6 * 10 + 1 = 61

l2_states  (images, skip 10)       [7, B, 3, 98, 98]
l2_proprio_vel (skip 10)           [7, B, 2]
l2_locations (xy, skip 10)         [7, B, 2]

primitive actions over 60 steps    [60, B, 2]
chunked l2_actions                 [6, B, 10, 2]
flattened posterior input          [6, B, 20]     # 10 * action_dim 2

L1 encode_only on l2_states:
  o_τ                              [7, B, 16, 43, 43]
  p_τ                              [7, B,  2, 43, 43]

L2 identity_encoder:
  encodings H_τ = concat(o_τ, p_τ) [7, B, 18, 43, 43]
```

Posterior (`posterior_arch = 32-32`, `posterior_input_type = actions`):

```
MLP: 20 → 32 → 32 → 16, then chunk into (mu, std)
LayerNorm on mu
std = softplus(std) + z_min_std (0.05)

Because z_stochastic = false:
  z_τ = mu                         [B, 8]
```

`prior_arch = ""` → dummy prior `N(0, I)`. The L2 YAML does **not** include a KL objective, so the prior is unused at train time except for logging tensors.

### 2.4 Level-2 predictor (`conv2` / `l2_d4rl_e_p`)

```
H_τ                                [B, 18, 43, 43]
z_τ                                [B, 8]
action encoder 8-64-8 + expand     [B, 8, 43, 43]
concat                             [B, 26, 43, 43]
  (YAML table starts at 42 in-channels; build_conv overrides layer 0
   with the computed 26)
5-layer conv, residual on H_τ
Ĥ_{τ+1}                            [B, 18, 43, 43]
predicted L2 obs                   [B, 16, 43, 43]
predicted L2 proprio               [B,  2, 43, 43]
```

Open-loop L2 rollout of horizon `T2`:

```
predicted trajectory               [T2+1, B, 18, 43, 43]
```

### 2.5 Planning tensors

**Level-2 MPPI** (latent actions, `action_dim = 0`, `z_dim = 8`):

```
candidate z sequences              [K2, T2, 8]
  medium: K2 = 2000, T2 ≤ 35
  hard:   K2 = 4000, T2 ≤ 47
predicted H trajectory             [T2+1, K2, 18, 43, 43]
cost on flattened obs_component    [K2]
chosen z plan                      [T2, 8] per env
L1 subgoal = pred_obs[1]           [B, 16, 43, 43]
  (first L2-predicted visual map, one macro-step ahead)
```

**Level-1 MPPI** (primitive actions):

```
candidate a sequences              [K1, T1, 2]
  hierarchical: T1 = l2_step_skip = 10
  medium K1 = 500; hard K1 = 1000
  flat L1-only (not used in L2 yaml): T1 ≤ 128
predicted h trajectory             [T1+1, K1, 18, 43, 43]
chosen primitive plan              [T1, 2] per env
executed action                    [2]   (first remaining action)
```

After `unnormalize_action`, the env receives a 2D maze action, **not** an 8D Ant torque.

### 2.6 Goal representation

The goal is **not** raw `(x, y)` inside the planner.

```
render goal image at target xy, vel = 0
  I*                               [B, 3, 98, 98]
L1 encode (proprio target = zeros)
  o*                               [B, 16, 43, 43]
L2 identity concat
  H* flattened obs                 [B, 16 * 43 * 43] = [B, 29584]
```

MPPI cost is MSE in this representation (`cost_entity = obs_component`, `repr_target = true`).

A separately trained **location prober** maps `obs_component → (x, y)` for logging/plots only.

---

## 3. Level-1 training objective

Config: `large_diverse_25maps.yaml` → `objectives_l1`.

Let `o_t` be L1 `obs_component`, `p_t` proprio component, `ĥ` the residual conv prediction, `a_t` primitive action.

**Sample.** Uniform windows of `n_steps = 15` consecutive wrapper steps from `maze2d_large_diverse_25maps`. Images `[15, B, 3, 98, 98]`, actions `[14, B, 2]`, proprio vel `[15, B, 2]`. Channel-wise image / action / proprio normalization (`normalizer_hardset` uses fixed RGB/action/vel stats in `pldm_envs/utils/normalizer.py`).

**Predictor.** Open-loop residual rollout for 14 steps, teacher-encoded starts from `h_0`, actions `a_0..a_13`. JEPA-style: encode the full window with the backbone, predict forward from `h_0`.

**Losses (all used):**

1. **VICRegObs** (`sim_coeff = 1`, `std_coeff ≈ 29.4`, `cov_coeff ≈ 17.9`, `std_coeff_t ≈ 2.92`)
   - `sim_loss` is MSE(`o_{t+1}`, `ô_{t+1}`) — this **is** the visual prediction term
   - variance/covariance regularizers on flattened `o` (and a temporal std term)
2. **IDM** (`coeff ≈ 4.81`, conv subclass `a`)
   - predict `a_t` from concat(`h_t`, `h_{t+1}`)
3. **PredictionProprio** (`global_coeff ≈ 2.42`)
   - MSE(`p_{t+1}`, `p̂_{t+1}`)

There is **no** separate `PredictionObs` entry; visual prediction is the VICReg invariance/sim term.

L1 is **not** trained with a latent `z`.

---

## 4. Level-2 training objective

Config: `large_diverse_25maps_l2.yaml` → `objectives_l2`. L1 frozen.

**Sample.** Same episodes. For each index:

- images every 10 wrapper steps, length 7 (`τ = 0..6`)
- 60 consecutive primitive actions, split into 6 chunks of 10

`step_skip = 10` means: L2's one step corresponds to 10 dataset / wrapper steps (40 physics steps given `action_repeat = 4`).

Macro horizon in training: **6 L2 steps**.

**What `z` is.** A deterministic 8D code inferred from the **chunk of 10 primitive actions** that actually occurred between `τ` and `τ+1`. It is an *action abstraction*, not a state. Posterior input type is `actions`, not `term_states`.

**Predictor.** Residual conv, conditioned on `z_τ` (not on primitive `a`). Because `action_dim = 0` and `z_dim = 8`, primitive actions never enter the L2 predictor directly.

**Losses actually optimized:**

```
L = 2.416 * MSE(o_{τ+1}, ô_{τ+1}) + 2.416 * MSE(p_{τ+1}, p̂_{τ+1})
```

YAML also lists VICReg hyperparameters and a probe block. Those are **not** in `objectives:`. KL is also absent. So L2 training in this config is **pure representation prediction**, with `z` coming from the action posterior.

---

## 5. Exact role of latent `z`

`z ∈ R^8` is the **Level-2 action**, i.e. the high-level control variable.

| Mode | How `z` is obtained | Used as |
| --- | --- | --- |
| L2 training | `z = LayerNorm(MLP_32-32(flatten(a_{t:t+10}))).mu` | conditioner of `f_H` |
| L2 planning | MPPI samples `z_{0:T2-1}` around a nominal trajectory, `N(0, 10^2 I)` by default | open-loop macro actions |
| L1 | `z` is not used | primitive `a ∈ R^2` instead |

Properties from code:

- `z_stochastic = false` → always the mean, never a reparameterized sample
- `z_discrete = false`
- `z_min_std = 0.05` still parameterizes a std head, but the std is unused for sampling
- Mutual exclusion in `JEPA`: a level has either `action_dim > 0` or `z_dim > 0`, not both
- At planning time `LearnedDynamics` calls `forward_multiple(..., latents=action)` when `model.config.action_dim == 0`
- `z_reg_coeff = 0.1` is passed into MPPI. The torch MPPI **computes** a Normal(0,1) NLL regularizer on latent actions, but in the current `mppi_torch.py` that tensor is **not added** to `cost_total`. Treat this as an original-code ambiguity (Section 16).

`z` is the closest original-HWM object to a high-level action `g_τ` in Wu's notation, except it is **not** an x/y subgoal. The x/y subgoal is only an *emergent* decoded location of the first L2-predicted visual map.

---

## 6. Hierarchical planning flow

Code path: `MPCEvaluator._perform_h_mpc` → `_perform_mpc(..., bilevel_planning=True)` → `TwoLvlPlanner.plan` → env `step`.

### 6.1 One replan cycle (plain English)

1. **Encode the current real observation.** Render 98×98 RGB, normalize, run L1 backbone with current proprio vel. This yields `o_t, p_t, h_t`.
2. **Level-2 current state.** For this checkpoint L2 backbone is identity, so `H_t = concat(o_t, p_t)`. (TwoLvlPlanner even skips calling L2 backbone and passes the L1 `BackboneOutput` into the L2 planner with `repr_input=True`.)
3. **Level-2 MPPI proposes a sequence of latent macro-actions** `z_0, z_1, ..., z_{T2-1}` in `R^8`. Medium: up to 35 steps, 2000 samples, `noise_sigma = 10`, `lambda = 0.0025`.
4. **Level-2 world model** residual-rolls `H_{τ+1} = f_H(H_τ, z_τ)` in representation space. Cost is MSE between predicted `obs_component` (flattened) and the **goal image encoding**. `sum_all_diffs: true` → all future L2 steps contribute.
5. **Best L2 plan** is the MPPI importance-weighted update of the nominal `z` sequence (Williams et al. 2017).
6. **Level-1 target** is `pred_obs[1]`: the *first* L2-predicted visual map (one skip of 10 wrapper steps), not the whole L2 trajectory and not raw xy.
7. **Level-1 MPPI** optimizes a length-10 primitive action sequence so that L1 predicted visual features match that L2 subgoal (`cost_entity = obs_component`). Medium: 500 samples, `noise_sigma = 5`.
8. **Primitive action sent to the env** is the first remaining L1 action, unnormalized, shape `(2,)`.
9. **Env steps.** `ActionRepeatWrapper` applies that action 4 times (`mode = id`). One planner loop iteration = 4 physics steps.
10. **Replan.** `replan_every = 4` wrapper steps. Between replans the code slices `actions[:, i % 4:]` and still executes index 0 of that slice, i.e. L1 actions 0,1,2,3 of the last plan. Then re-encode the real image and repeat.

### 6.2 Mathematics (one hierarchical step)

Let `E_1` be the L1 encoder, `f_1` the L1 predictor, `f_2` the L2 predictor, `φ` flatten of `obs_component`.

Goal encoding:

```
H* = E_2(E_1(I*, v*=0))
c_2(z_{0:T2}) = Σ_{k=1}^{T2} || φ(f_2^k(H_t, z_{0:k-1})) - φ(H*) ||^2
ẑ = MPPI(c_2)
```

Subgoal for L1:

```
o_sg = obs_component( f_2(H_t, ẑ_0) )     # pred_obs[1]
```

L1 plan of length `K=10`:

```
c_1(a_{0:9}) = Σ_{j} || φ(f_1^j(h_t, a_{0:j-1})) - φ(o_sg) ||^2
â = MPPI(c_1)
env ← â_0   (repeated 4 physics steps)
```

### 6.3 Horizons and the two-stage MPC wrapper

For **medium** (`n_steps = 500`, `max_plan_length_l2 = 35`, `final_trans_steps = 15`, `step_skip = 10`):

```
max_plan_horizon_l2 = 35 * 10 = 350 wrapper steps
stage-1 hierarchical max_steps = min(500 - 15, 350) = 350
stage-2 flat L1 MPC for 15 more wrapper steps
total wrapper steps used ≈ 365  (500 is not fully consumed)
```

Hard: `max_plan_length_l2 = 47` → stage-1 cap `470`, plus 15 flat L1.

`final_trans_steps` exists because the authors found hierarchical MPC “might have some issue with fine-grained control” near the goal (`mpc.py` comment). Stage 2 uses **only** `f_L` / L1 MPPI toward the encoded goal.

`probe_depth: false` in the L2 YAML, so `determine_optimal_depths` is not used in the default eval.

### 6.4 Success

`CustomMazeEnv._is_goal_reached(goal_dist_threshold=0.5)`:

```
|| xy_t - xy* ||_2 < 0.5  ⇒  reward = 1, else 0
```

Report success rate = fraction of envs for which some `reward_history` entry is truthy before timeout. `n_envs = 40` per difficulty. Starts/targets from `starts_targets_9_12.pt` (medium) and `starts_targets_13_16.pt` (hard).

---

## 7. Mapping into `M_hier = (pi_H, f_H, pi_L, f_L)`

Do **not** pretend this is a clean 1-1 with the current AntMaze code.

| Wu symbol | Original HWM | Notes |
| --- | --- | --- |
| `ρ` / `E` | L1 visual encoder `MeNet6` (`d4rl_a`) + late proprio expander | Learned. Output is spatial `[16+2, 43, 43]`, not 29D identity. |
| `f_L` | L1 residual conv predictor, primitive `a ∈ R^2` | Predictive model in **representation** space, not `s_{t+1} = s_t + MLP([s,a])`. |
| `pi_L` | **L1 MPPI planner** (`Level1MPPIPlanner`, M4), not a BC worker | Online planning: `pi_L(h, o*; f_L)`. No cloned neural worker. |
| `f_H` | L2 residual conv predictor on `z ∈ R^8` | **Implemented (M6)** as `Level2Predictor`. Operates on L1 features, skip 10. |
| `pi_H` | **L2 MPPI planner** (`Level2MPPIPlanner`, M7) | Online planning: `pi_H(H, o*; f_H)`. Not a learned manager, not candidate retrieval, not `Q_H`. |

Imperfect fits (say so rather than force them):

1. Original HWM has **no learned closed-loop worker**. Real actions always come from MPPI + `f_L`, never from `a = pi_L(s, g_xy)`.
2. High-level action is **latent `z`**, not a 2D subgoal. The L1 planner's target is a **predicted visual feature map**.
3. `f_H` does not take `(h, g_xy)`; it takes `(H, z)`.
4. There is a **second** `pi_L`-like object in stage-2 MPC (flat L1 MPPI to the **final goal encoding**, not to an L2 subgoal).
5. L2 `identity_encoder` is identity **on L1 features**, not identity on raw state.
6. Original HWM does not share a neural `pi_L` with Director. A later unified comparison will have to decide whether “faithful HWM on AntMaze” keeps MPPI as `pi_L` or replaces it with a worker.

**One-sentence mapping that is still honest:**

> Original HWM is hierarchical MPC on two learned predictive models: `pi_H = MPPI(f_H)`, `f_H = L2 JEPA`, `pi_L = MPPI(f_L)`, `f_L = L1 JEPA`, `E = L1 visual encoder`.

---

## 8. Gap table vs current unified implementation

Current repo (`src/hwm_director/`): identity `E`, 29D AntMaze, BC worker, one-step MLP `f_L`, K=10, explicit MLP `f_H` on `(s, g_xy)`, SoftReach + `Q_H` over offline candidates. Results to preserve: Director ~32% success, HWM ~22% on AntMaze umaze.

| # | Original HWM component | Purpose | Original file / class | Input shape | Output shape | Training objective | Our current equivalent | Status | Proposed implementation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Visual observation encoder | `ρ`: RGB → spatial features | `encoders.py::MeNet6`, subclass `d4rl_a` | `[B,3,98,98]` | `[B,16,43,43]` | L1 VICReg/IDM/pred (encoder trained with L1) | `IdentityEncoder`, `E(s)=s` | **MISSING** | Clean `VisualEncoder` in `hwm_faithful` |
| 2 | L1 learned representation | JEPA state `h = concat(o,p)` | `jepa.py::JEPA` + late proprio fuse | image + `[B,2]` vel | `[B,18,43,43]` | VICRegObs + IDM + PredProprio | 29D raw state | **MISSING** | L1 encoder module; keep identity encoder in baseline |
| 3 | L1 predictive WM `f_L` | `ĥ_{t+1}=h_t+Conv([h_t,a_t])` | `conv_predictors.py::ConvPredictor` `d4rl_b_p` | `[B,18,43,43]`, `[B,2]` | `[B,18,43,43]` | visual sim + proprio MSE | MLP residual on 29D+8D action | **MISSING** (different domain and architecture) | `Level1WorldModel` conv residual |
| 4 | Proprioception | vel fused as 2 extra channels | `MeNet6` late `id_expand`; maze2d has empty qpos | `[B,2]` | `[B,2,43,43]` | PredictionProprio | packed into 29D vector, no separate stream | **MISSING** as a separate stream | `ProprioExpander` |
| 5 | L2 input representation | L1 features, not raw pixels | `encoders.py::IdentityEncoder` (`arch=identity_encoder`) | L1 o,p | concat `[B,18,43,43]` | none (identity) | n/a (we have no L1 features) | **MISSING** | `Level2IdentityBackbone` with an explicit comment that this is identity-on-L1 |
| 6 | Temporal abstraction | L2 step = 10 wrapper steps | `d4rl.py` `skip_frame=l2_step_skip`; `HJEPA.step_skip` | length-61 window | 7 L2 states, 6 chunks | — | `K=10` is a worker horizon, not a learned skip | **PARTIAL** | Dataset sampler with `step_skip=10` |
| 7 | L2 predictive WM `f_H` | `Ĥ_{τ+1}=H_τ+Conv([H_τ,enc(z)])` | `ConvPredictor` `l2_d4rl_e_p` | `[B,18,43,43]`, `[B,8]` | `[B,18,43,43]` | PredictionObs+Proprio | MLP `f_H_phi(h, g_xy)` 31→29 in `hwm_director` | **IMPLEMENTED** in `hwm_faithful` (M6) | `Level2Predictor` / `Level2WorldModel` |
| 8 | Latent `z` / action abstraction | high-level action | `sequence_predictor.py` posterior `32-32`; `misc.py::PosteriorContinuous` | `[B,20]` | `[B,8]` | implicit via prediction | none (`g_τ` is xy) | **MISSING** | `LatentActionPosterior` |
| 9 | L1 planner | online primitive MPC | `mppi_planner.py`, `mpc.py` | `h_t`, target repr | `a ∈ R^2` | none (planning) | BC MLP worker | **MISSING** | `Level1MPPI` |
| 10 | L2 planner | online latent MPC | same, `latent_actions=True` | `H_t`, goal repr | `z ∈ R^8` | none | candidate/`Q_H` manager in `hwm_director` | **IMPLEMENTED** in `hwm_faithful` (M7) | `Level2MPPIPlanner` |
| 11 | Hierarchical MPPI | L2 plan → first predicted state → L1 plan → env | `two_lvl_planner.py`, `hmpc.py` | current image | env action `(2,)` | none | SoftReach over dataset subgoals | **IMPLEMENTED** planner-side in `hwm_faithful` (M7); no env loop | `HierarchicalPlanner` |
| 12 | Goal representation | encoded goal **image** | `mpc.py::_encode_targets` + `NormEvalWrapper.get_target_obs` | render at xy* | flattened `o*` | none | raw `desired_goal` `(2,)` | **MISSING** | encode goal the same way as observations |
| 13 | Training objectives | L1 VICReg+IDM+proprio; L2 pred obs+proprio | `objectives/{vicreg,idm,prediction}.py` | JEPA ForwardResult | scalar | as named | BC / 1-step MSE / K-step MSE | **MISSING** | `hwm_faithful/losses` |
| 14 | Normalization | per-channel image, action, loc, vel; optional L2 z bounds at eval | `pldm_envs/utils/normalizer.py` | raw tensors | z-scored | stats hardset for maze2d | `StateNormalizer` on 29D | **PARTIAL** (idea exists, stats/domain differ) | Diverse Maze normalizer, do not reuse AntMaze stats |
| 15 | Offline dataset | 25 maps, 98×98 npy + `data.p` episodes | `D4RLDataset`, HF `kevinghst/maze2d-large-diverse-25maps` | — | windows of images/actions | — | Minari AntMaze umaze | **MISSING** | `diverse_maze.py` loader around existing `data.p` / `images.npy`; do not regenerate |
| 16 | Evaluation pipeline | probe + hierarchical MPC on medium/hard trials | `evaluation/evaluator.py`, `hmpc.py` | 40 envs/split | success rate | — | AntMaze env rollouts, 50 seeds | **MISSING** | `eval/diverse_maze_eval.py` |
| 17 | Success metric | `||xy-xy*||<0.5` | `ant_draw.py::CustomMazeEnv._is_goal_reached` | xy | 0/1 | — | AntMaze 0.5 m (same threshold, different env) | **PARTIAL** | Keep 0.5 on Diverse Maze xy |
| 18 | Checkpointing | `{model,optim,epoch,step}` + ensemble blobs; `load_l1_only` strips L2/posterior | `train.py::{save_model,maybe_load_model}` | — | `.ckpt` | — | separate `.pt` per module | **PARTIAL** | New ckpt format for faithful models; do not clobber `checkpoints/f_h_explicit.pt` |
| 19 | Horizon / depth | L2 `T2` shrinks as time passes; min 3; L1 hierarchical horizon fixed at skip 10; then 15-step L1 finish | `mpc.py` `plan_size` math; `final_trans_steps=15` | — | — | — | fixed `K=10` manager interval | **MISSING** | replicate receding L2 horizon + final L1 |
| 20 | L2 plan → L1 plan → env action | `pred_obs[1]` is L1 target; execute `a_0`; action_repeat 4; replan every 4 | `two_lvl_planner.py`, `mpc.py` loop | — | `a ∈ R^2` | — | manager outputs `g_xy`, worker outputs 8D torque every step | **MISSING** | exact control stack for Diverse Maze first |

### Why the missing pieces matter scientifically

- **Learned representation.** Original HWM plans in a VICReg-regularized visual latent. Raw 29D Ant coordinates are a different scientific object. Claiming “our HWM vs original HWM” without this is not comparable.
- **L1 predictive latent model.** `f_L` is what L1 MPPI uses as the short-horizon world model. Our MLP `f_L` cannot substitute because it lives in a different observation space and is not used for MPC.
- **L2 hierarchy + `z`.** This *is* the “explicit high-level world model.” Our `f_H_phi(s, g_xy)` predicts K-step state given a coordinate subgoal; original `f_H` predicts L1 features given a latent macro-action inferred from 10 primitive actions.
- **Hierarchical MPPI.** Original `pi_H`/`pi_L` are planners. Our `pi_H` is retrieval+`Q_H` and `pi_L` is BC. That is a different control algorithm, not an implementation detail.
- **Temporal abstraction.** Skip-10 plus `z` chunks is how L2 becomes a long-horizon model. Our `K=10` is only the worker execution interval.
- **Visual Diverse Maze task.** We already have an original-code number on this exact benchmark. AntMaze 29D cannot falsify a faithful HWM until this number is matched.

---

## 9. MUST MATCH

Scientifically required before we may say our implementation is comparable to original HWM on Diverse Maze:

1. **Learned visual encoder** (not `E(s)=s`), operating on 98×98 RGB + proprio vel.
2. **Two-level predictive hierarchy**: L1 predictor on primitive actions; L2 predictor on latent `z`.
3. **L2 identity-on-L1** (no second visual encoder in the ICML L2 config).
4. **Temporal abstraction** `step_skip = 10` with chunked 10-step action posteriors.
5. **Explicit L2 world model** `H_{τ+1} = f_H(H_τ, z_τ)` with residual conv (or a documented equivalent that predicts the same L1 features).
6. **Deterministic 8D `z`** inferred from actions at train time; sampled by MPPI at plan time.
7. **Hierarchical planning**: L2 MPPI → first predicted L2 state as L1 target → L1 MPPI → primitive action.
8. **Same task data**: `maze2d_large_diverse_25maps` train, `maze2d_large_diverse_probe` eval, 25 maps, image obs.
9. **Same success metric**: Euclidean xy error `< 0.5`.
10. **Same eval protocol family**: medium/hard start-target files, `n_envs = 40`, `action_repeat = 4`, `replan_every = 4`, binary goal reward.
11. **Two-stage training**: train/freeze L1, then train L2 (the released recipe).
12. **Planning in representation space** with goal **image** encoding, not raw xy cost (unless an ablation shows xy cost matches the original numbers, which would itself be a result).

---

## 10. SHOULD MATCH

Likely to affect numbers; small clean deviations are acceptable if documented:

1. Exact conv widths / `d4rl_a`, `d4rl_b_p`, `l2_d4rl_e_p` layer tables.
2. VICReg coefficients and IDM on L1.
3. Residual + GroupNorm + ReLU details; `predictor_ln` on L2.
4. MPPI hyperparameters: `num_samples`, `noise_sigma`, `lambda_`, medium/hard overrides.
5. `final_trans_steps = 15` flat L1 finish.
6. Hard-set normalization statistics vs recomputed stats.
7. Location prober architecture (needed for original plots; not for success).
8. `min_plan_length = 3`, receding `T2`, `sum_all_diffs`.
9. Action bounding (`min_step`/`max_step`, L2 latent percentile bounds at eval).
10. Batch size 128, Adam, `base_lr ≈ 0.0176`, 3 L1 epochs / 5 L2 epochs.
11. `compile_model` / `torch.compile` (original L2 yaml leaves default True in `TrainConfig` except L1 yaml sets False).

---

## 11. Implementation details we can safely change

Not scientifically load-bearing:

1. File layout, class names, OmegaConf vs dataclasses, wandb vs local logs.
2. Dead YAML fields: `backbone_width_factor`, L1 `input_dim: 4`, L2 VICReg block that is not in `objectives`.
3. `torch.compile`, CUDA hardcoded `.cuda()` vs a `device` argument.
4. Plotting, heatmaps, wandb videos.
5. Exact MPPI third-party code structure, as long as the algorithm (sampling, importance weights, receding horizon) is the same.
6. Ensemble predictor path (`ensemble_size = 1` in this config).
7. RSSM / Transformer / Wall-dataset `encode_actions` (sum of primitives) — unused here.
8. Checkpoint filename scheme, as long as L1 can be loaded frozen into L2.
9. DataLoader worker counts, prefetch, `num_workers`.
10. Whether we wrap existing `HierarchicalWorldModel` with an alias `HWMRawState` or leave the old class name and document the alias.

---

## 12. Proposed clean module structure

Do **not** copy `pldm/` files. Do **not** modify `src/hwm_director/`. Add a sibling package.

```
src/hwm_faithful/
  __init__.py                 # exports HWMFaithful; documents HWMRawState = existing class
  config.py                   # Diverse Maze / two-level hyperparams (our dataclasses)

  models/
    visual_encoder.py         # MeNet6-equivalent, d4rl_a topology
    proprio.py                # Expander2D late fusion
    conv_predictor.py         # residual conv predictor used by both levels
    latent.py                 # action posterior (20→8) and dummy/learned prior
    level1.py                 # encoder + f_L (primitive-action predictor)
    level2.py                 # identity-on-L1 backbone + f_H (z predictor)
    hjepa.py                  # thin wrapper: encode L1, skip, infer z, predict L2

  losses/
    prediction.py             # MSE on obs / proprio components
    vicreg.py                 # L1 visual VICReg
    idm.py                    # L1 inverse dynamics

  data/
    diverse_maze.py           # windows, skip=10, chunked actions, image mmap
    normalize.py              # image/action/vel/location stats

  planning/
    mppi.py                   # single-level MPPI over a predictor
    hierarchical.py           # L2 then L1, pred_obs[1] as subgoal
    cost.py                   # repr-target MSE on obs_component

  eval/
    diverse_maze_eval.py      # 40-env medium/hard, 0.5 success
    env_wrappers.py           # action_repeat, image obs, binary goal

scripts/
  train_hwm_faithful_l1.py
  train_hwm_faithful_l2.py
  eval_hwm_faithful_diverse_maze.py
```

Existing baseline stays:

```
src/hwm_director/             # HWMRawState / Director — untouched
scripts/train_hwm.py          # baseline HWM
scripts/train_director.py
checkpoints/f_h_explicit.pt   # baseline, gitignored
```

Optional later alias (no behavior change):

```python
# src/hwm_director/models/hwm.py
HierarchicalWorldModel  # keep
HWMRawState = HierarchicalWorldModel  # add when implementing, not before review
```

This structure follows the original *modules* (encoder, two JEPAs, posterior, MPPI, HMPC) without the original's Wall/RSSM/ensemble/transformer surface area.

---

## 13. Implementation milestones

Order is driven by code: L1 is a frozen encoder for L2, and hierarchical planning needs both predictors plus MPPI. Diverse Maze eval is the gate before any AntMaze port.

| ID | Milestone | Exit criterion |
| --- | --- | --- |
| **M0** | Dataset + observation pipeline parity (loader only; **no regeneration**) | Can iterate `data.p` + `images.npy`, produce L1 windows `[15,3,98,98]` and L2 windows `[7,3,98,98]` + chunked `[6,10,2]` actions; normalizer stats match hardset |
| **M1** | L1 visual encoder + proprio fusion | **IMPLEMENTED** (2026-09-09). Synthetic 98×98 forward: visual `[B,16,43,43]`, fused `[B,18,43,43]`. See Section 17. |
| **M2** | L1 residual conv world model | **IMPLEMENTED** (2026-09-09). Recursive 14-step rollout `[15,B,18,43,43]`; residual on all 18 fused channels; action expand to 2 spatial channels. See Section 18. |
| **M3** | L1 training + representation checks | **IMPLEMENTED** (2026-09-09) for **objectives + tiny overfit only**. VICRegObs+IDM+PredProprio match released L1 YAML; full Diverse Maze training and location probes are later. See Section 19. |
| **M4** | L1 MPPI | **IMPLEMENTED** (2026-09-09). Original MPPI semantics, representation cost, synthetic + random-weight smoke. No full Diverse Maze eval. See Section 20. |
| **M5** | L2 skip-10 + identity backbone + latent `z` | **IMPLEMENTED** (2026-09-10). Temporal abstraction, posterior, action encoder `8-64-8`. See Section 21. |
| **M6** | L2 residual conv predictor `f_H` | **IMPLEMENTED** (2026-09-10). `l2_d4rl_e_p`, residual on all 18 channels, recursive T=6 rollout, PredictionObs+Proprio. See Section 22. |
| **M7** | Hierarchical MPPI | **IMPLEMENTED** (2026-09-10) for `pi_H` + `pred_obs[1]` handoff + final-transition planner call. No env loop / Diverse Maze eval. See Section 23. |
| **M8** | End-to-end Diverse Maze eval | medium + hard, 40 envs, success `< 0.5` m; **not started** |
| **M9** | Compare to original-code reproduction | Target: medium **82.5%**, hard **90.0%**. Report gaps; do not tune on AntMaze |
| **M10** | Only after M9, port faithful pieces into Wu `M_hier` on AntMaze | New code paths; baseline 32%/22% numbers remain |

Suggested first implementation after this review: **M1 with a fake M0** (synthetic tensors + dataset *interface*), then real M0 when we are allowed to wire the existing HF files. Do not start M5–M10 first.

---

## 14. Which milestone to implement first

**First: M1 (encoder + shape tests) on synthetic 98×98 tensors**, with the M0 dataset API sketched but not bound to a multi-gigabyte `images.npy` until you approve data use.

Reason:

- Every later module's shapes are determined by the encoder (`16×43×43`).
- It needs no dataset download/regeneration.
- It is CPU-feasible and immediately falsifiable.
- It does not touch `hwm_director`.

Immediately after M1: M0 against the **already downloaded** original-repro files (read-only), still no training.

---

## 15. GPU / compute by milestone

No hour estimates. Relative cost only. PACE = Georgia Tech cluster GPUs.

| Milestone | Device | Likely GPU memory | Local GPU enough? | PACE? | Relative compute |
| --- | --- | --- | --- | --- | --- |
| M0 loader | CPU | — | yes | no | tiny (I/O bound; images.npy is multi-GB) |
| M1 encoder shapes | CPU or tiny GPU | ≪ 2 GB | yes | no | tiny |
| M2 L1 predictor shapes | CPU or tiny GPU | ≪ 4 GB | yes | no | tiny |
| M3 L1 training | GPU | ~8–16 GB at batch 128, T=15, 98×98 conv | maybe a single 16–24 GB GPU | **yes if local is small** | **medium** |
| M4 L1 MPPI | GPU | grows with `num_samples × horizon × 18×43×43`; 500×128 is heavy | unlikely for full 40-env | **yes** | **large** |
| M5–M6 L2 train (frozen L1 encode) | GPU | L1 encode of 7-frame windows + L2 conv; batch 128 | maybe | recommended | **medium** |
| M7 hierarchical MPPI | GPU | L2 2000×35 plus L1 500×10 per env; original uses `n_envs_batch_size=20` to avoid OOM | no | **required** | **large** |
| M8–M9 40-env medium+hard | GPU | same as M7 × many replans | no | **required** | **large** |
| M10 AntMaze port | TBD | TBD | TBD | TBD | after M9 only |

Original `Trainer` calls `self.model.cuda()` with no CPU fallback. Faithful training/eval should be treated as GPU-only.

---

## 16. Ambiguities / items that need more investigation

1. **`z_reg_coeff` is computed but not applied** in `mppi_torch.py::_compute_rollout_costs`. Is the paper's L2 latent regularizer actually on in the released code? Need a decision: match dead code (no reg) or match the YAML intention (add the term).
2. **`backbone_width_factor: 2` is unused.** Matching YAML vs matching executed channels (`d4rl_a` as written) — we should match executed channels.
3. **L2 VICReg is configured but not in `objectives`.** Confirm with authors/paper whether L2 VICReg was used in the reported ICML run. Released L2 yaml does not apply it.
4. **`n_steps: 500` vs binding `max_plan_length_l2 * skip`.** Medium uses 350+15 wrapper steps, not 500. Report should cite the executed horizon.
5. **TwoLvlPlanner passes L1 `BackboneOutput` into L2 MPPI with `repr_input=True`**, skipping L2 `IdentityEncoder`. Equivalent only because L2 is identity-on-L1. A clean reimplementation should call L2 encode explicitly.
6. **L1 hierarchical cost vs 16 vs 18 channels.** Cost uses `obs_component` (16 ch). `pred_encoder = L2.backbone` with `using_proprio=True` then slices 16+2 from a 16-channel tensor (empty proprio slice). It still matches `pred_obs[1]` (16 ch). We should implement the *intended* comparison (L1 visual map vs L2-predicted visual map) and note this slice quirk.
7. **Training `images.npy` for 25maps.** Original-repro currently has `data.p` and an `images/` directory; probe split has `images.npy` (2.8G). Confirm which image store the ICML run used before M3. Do not regenerate.
8. **Checkpoint vs YAML `load_checkpoint_path`.** Reproduction used `load_from_l1248-seed248_epoch=5_...ckpt`; L2 yaml comments a different path (`3-9-1-seed248_...`). Pin one.
9. **KL / stochastic `z`.** Code supports both; this config uses neither. Paper language may still say “latent.” Our writeups should say “deterministic action-inferred `z`.”
10. **Prober vs planner.** Official `eval_only` still trains location probers. Success does not use them. Decide whether M8 trains probers or only logs xy from the env.
11. **`error_threshold: 1.0` and `final_trans_norm_cutoff: 4`** in hierarchical config are not obviously used in `_perform_h_mpc`. Dead?
12. **Director sharing.** Original HWM has no neural `pi_L`. M10 must choose: (a) keep MPPI as `pi_L` on AntMaze pixels/state, or (b) replace L1 MPPI with the BC worker and only port `E`/`f_L`/`f_H`. That is a later scientific decision, not a coding one for M1–M9.

---

## Preservation constraints (repeated)

- Do not modify original HWM.
- Do not delete or overwrite `src/hwm_director/` simplified Director/HWM.
- Do not start training, PACE jobs, or image regeneration in this phase.
- Do not port into 29D AntMaze until Diverse Maze parity (M9).
- Baseline AntMaze numbers (Director ~32%, HWM ~22%) remain the raw-state baseline.

---

## 17. M1 implementation (Level-1 encoder)

**Status: IMPLEMENTED.** M2 is implemented separately (Section 18). M3+ remain not started.

### Files

```
src/hwm_faithful/shapes.py
src/hwm_faithful/__init__.py
src/hwm_faithful/models/__init__.py
src/hwm_faithful/models/visual_encoder.py   # VisualEncoder
src/hwm_faithful/models/proprio.py          # ProprioExpander
src/hwm_faithful/models/level1_encoder.py   # Level1Encoder
tests/test_hwm_faithful_level1_encoder.py
scripts/smoke_hwm_faithful_level1.py
```

`src/hwm_director/` was not modified.

### Original mapping

| Ours | Original |
| --- | --- |
| `VisualEncoder` | `MeNet6.layers` via `build_conv(ENCODER_LAYERS_CONFIG["d4rl_a"], (3,))` |
| `ProprioExpander` | `Expander2D` / late `id_expand` in `MeNet6._build_proprio_encoder` |
| `Level1Encoder` | `MeNet6.forward` with `early_proprio` ignored, `late_proprio.fuse=true` |
| `output.visual` | `BackboneOutput.obs_component` |
| `output.proprio_map` | `BackboneOutput.proprio_component` |
| `output.fused` | `BackboneOutput.encodings` = `cat([obs, late_proprio], dim=1)` |

### Layer sequence and shapes (`B` arbitrary)

| Step | Op | Output |
| --- | --- | --- |
| input | RGB | `[B, 3, 98, 98]` |
| block0 | Conv 3→16, k=5, s=1, p=0 + GN(4) + ReLU | `[B, 16, 94, 94]` |
| block1 | Conv 16→32, k=5, s=2, p=0 + GN(8) + ReLU | `[B, 32, 45, 45]` |
| block2 | Conv 32→32, k=3, s=1, p=0 + GN(8) + ReLU | `[B, 32, 43, 43]` |
| block3 | Conv 32→32, k=3, s=1, p=1 + GN(8) + ReLU | `[B, 32, 43, 43]` |
| block4 | Conv 32→16, k=1, s=1, p=0 (no GN, no ReLU) | `[B, 16, 43, 43]` |
| proprio | spatial broadcast of `[B, 2]` | `[B, 2, 43, 43]` |
| fused | `cat(visual, proprio_map, dim=1)` | `[B, 18, 43, 43]` |

First 16 fused channels are visual; last 2 are proprio (same as original).

### Parameter counts

| Module | Trainable params |
| --- | --- |
| `VisualEncoder` | 33,296 |
| `ProprioExpander` | 0 |
| `Level1Encoder` | 33,296 |

This matches the original executed topology: `d4rl_a` first-layer in-channels overridden from the table's 6 to RGB 3; GroupNorm affine on the first four convs; last 1×1 conv has bias and no norm. `backbone_width_factor: 2` is unused in original Python and unused here.

Live original check (read-only `hwm-original-repro`, `build_backbone(menet6, d4rl_a, proprio=2, 98×98)`): **33,296** trainable params, `output_dim=(18, 43, 43)`, forward `encodings [2,18,43,43]`. Same as ours.

### Implementation differences (intentional)

- Clean modules instead of copying `MeNet6` / `build_conv` / the full `ENCODER_LAYERS_CONFIG` table.
- No `.cuda()`; device follows input tensors.
- `ProprioExpander` uses `expand` + `contiguous` rather than `repeat`; values are identical (each scalar channel is constant over H×W).
- Typed public API (`Level1EncoderOutput`) instead of `BackboneOutput`.
- Explicit shape checks with `ValueError` (original asserted or failed inside conv).
- No early-proprio, location, or local-patch branches (those are off in the Diverse Maze L1 config).

### Tests

```
PYTHONPATH=src python -m pytest tests/test_hwm_faithful_level1_encoder.py -q
PYTHONPATH=src python scripts/smoke_hwm_faithful_level1.py
```

Results (CPU, 2026-09-09): `10 passed in 430.36s`. Smoke: fused `[4, 18, 43, 43]`, `visual=33296 proprio=0 total=33296`, `scalar loss 0.246135`, visual grads ok.

### Not in M1

Predictor / `f_L`, losses, L2, `z`, MPPI, datasets, training.

---

## 18. M2 implementation (Level-1 residual conv predictor)

**Status: IMPLEMENTED.** M3+ remain not started. Architecture and rollout semantics only; no training objectives.

### Files

```
src/hwm_faithful/models/action_encoder.py     # PrimitiveActionEncoder
src/hwm_faithful/models/conv_predictor.py     # Level1Predictor
src/hwm_faithful/models/level1_world_model.py # Level1WorldModel (E + f_L)
tests/test_hwm_faithful_level1_predictor.py
scripts/smoke_hwm_faithful_level1_predictor.py
src/hwm_faithful/shapes.py                    # ACTION_DIM, PREDICTOR_IN_CHANNELS
```

`src/hwm_director/` was not modified. Original HWM was not modified.

### Original mapping

| Ours | Original |
| --- | --- |
| `PrimitiveActionEncoder` | `ConvPredictor.action_encoder` = `Expander2D` when `action_encoder_arch='id'` |
| `Level1Predictor` | `ConvPredictor` (`predictor_arch=conv2`, subclass `d4rl_b_p`) |
| `Level1Predictor.compute_delta` | `self.layers(cat([h, a_map], dim=1))` |
| `fused = h + delta` | `ConvPredictor.forward`: `x = x + current_state` if `residual` |
| `obs_component` / `proprio_component` | `SequencePredictor._separate_obs_proprio_from_fused_repr` (last 2 channels = proprio) |
| `Level1Predictor.rollout` | `SequencePredictor.forward_multiple` |
| `Level1WorldModel` | `JEPA` encoder + predictor, L1 only (`z_dim=0`) |
| `Level1PredictorOutput` | `SingleStepPredictorOutput` |
| `Level1RolloutOutput` | `PredictorOutput` (predictions / obs / proprio) |

Factory path: `build_predictor` → `build_single_predictor` → `arch=="conv2"` → `ConvPredictor`. YAML `rnn_converter_arch`, `rnn_layers`, `rnn_state_dim` are unused for this arch. `predictor_ln` defaults false; `final_ln` is `Identity` and is **not applied** in `ConvPredictor.forward`.

### Action-conditioning path

```
a_t  [B, 2]
  -> Expander2D / PrimitiveActionEncoder (no MLP, 0 params)
  -> action_map [B, 2, 43, 43]
  -> cat([h_t, action_map], dim=1)   # h first, action last
  -> [B, 20, 43, 43]
```

`z_dim=0`: no latent, no prior/posterior. Primitive action only.

### Predictor layer sequence (`group_factor=8`, not the encoder's 4)

| Step | Op | Output |
| --- | --- | --- |
| h | fused L1 state | `[B, 18, 43, 43]` |
| a | primitive action | `[B, 2]` |
| expand | spatial broadcast | `[B, 2, 43, 43]` |
| concat | channel cat | `[B, 20, 43, 43]` |
| block0 | Conv 20→32, k=3, s=1, p=1 + GN(4) + ReLU | `[B, 32, 43, 43]` |
| block1 | Conv 32→32, k=3, s=1, p=1 + GN(4) + ReLU | `[B, 32, 43, 43]` |
| block2 | Conv 32→18, k=3, s=1, p=1 (no GN, no ReLU) | `[B, 18, 43, 43]` |
| residual | `h_next = h + delta` | `[B, 18, 43, 43]` |
| split | first 16 visual, last 2 proprio | `[B, 16, 43, 43]` + `[B, 2, 43, 43]` |

Table `d4rl_b_p` is `[(20,32,3,1,1), (32,32,3,1,1), (32,18,3,1,1)]`. `build_conv` still overrides first-layer in-channels to the actual concat width (20). Last conv has no GroupNorm/ReLU (`last_layer_act_norm=False`).

### Residual semantics (critical)

Original **`ConvPredictor`** (the executed L1 class) adds residual to the **full fused 18-channel state**:

```
delta = conv(cat(h, a_map))
h_next = h + delta
```

This includes proprio channels. Do not confuse with `ConvLocalPredictor`, which comments "only apply residual to obs" — that class is not used by Diverse Maze L1 (`predictor_arch=conv2`). No LayerNorm after the add.

### Rollout convention

Original `forward_multiple`:

- Input `state_encs[0]` = `h0`, `actions` length `T` (JEPA training: `T = n_steps - 1 = 14`)
- Loop uses **predicted** `current_state`, not ground-truth `state_encs[t]`
- Output `predictions` shape **`[T+1, B, 18, 43, 43]`**
- Index 0 is `h0`; index `t+1` is `f(h_t, a_t)`

Live original check: `T=3` → `predictions (4, B, 18, 43, 43)`, `rollout[0] == h`, `out == h + layers(cat(h, a_map))`.

### Parameter counts

| Module | Ours | Original |
| --- | --- | --- |
| action expander | 0 | 0 (`Expander2D`) |
| conv predictor | **20,370** | **20,370** (`ConvPredictor.layers`) |
| unused `final_ln` | omitted | `Identity` (0 params) |

Live original instantiation (`build_predictor(conv2, d4rl_b_p, residual=true, action_encoder_arch=id, z_dim=0)`): 20,370 trainable params. Same as ours.

Breakdown: Conv(20,32,3)+bias 5,792; GN(32) 64; Conv(32,32,3)+bias 9,248; GN(32) 64; Conv(32,18,3)+bias 5,202. Total 20,370.

World-model total = encoder 33,296 + predictor 20,370 = 53,666.

### Implementation differences (intentional)

- Clean modules instead of copying `ConvPredictor` / `SequencePredictor` / the full `ConvPredictorConfig` table.
- No unused `final_ln` Identity, prior/posterior, ensemble, RNN, or `z` heads (`z_dim=0`).
- `expand` + `contiguous` rather than `repeat` (values identical).
- Typed outputs; explicit `ValueError` on bad shapes.
- No `.cuda()`; device follows inputs.

### Tests

```
PYTHONPATH=src python -m pytest tests/test_hwm_faithful_level1_predictor.py -q
PYTHONPATH=src python scripts/smoke_hwm_faithful_level1_predictor.py
```

Results (CPU, 2026-09-09): `16 passed in 2345.10s`. Live original `ConvPredictor`: 20,370 params; one-step `[2,18,43,43]`; T=3 rollout `[4,2,18,43,43]`; residual `h + conv(cat(h,a_map))` holds.

Smoke: one-step `[4,18,43,43]`, 14-step rollout `[15,4,18,43,43]` with `rollout[0]=h0`, `predictor=20370 action=0 encoder=33296 world_model=53666`, `scalar loss 26.421385`, predictor grads ok, encode→predict `[4,18,43,43]`.

### Not in M2

VICReg / IDM / proprio losses, optimizer, training loop, dataset loader, Level 2, latent `z`, MPPI, hierarchical planning, AntMaze.

---

## 19. M3 implementation (Level-1 objectives)

**Status: IMPLEMENTED** for objective parity + tiny synthetic overfit. Full Diverse Maze training and probes are later. M4 MPPI is Section 20.

### Files

```
src/hwm_faithful/losses/coefficients.py
src/hwm_faithful/losses/vicreg_obs.py
src/hwm_faithful/losses/inverse_dynamics.py
src/hwm_faithful/losses/prediction_proprio.py
src/hwm_faithful/losses/level1_objective.py
src/hwm_faithful/losses/__init__.py
src/hwm_faithful/models/level1_world_model.py   # encode_sequence / encode_and_rollout
tests/test_hwm_faithful_level1_losses.py
scripts/smoke_hwm_faithful_level1_losses.py
scripts/overfit_hwm_faithful_level1_tiny.py
```

`src/hwm_director/` was not modified. Original HWM was not modified.

### Original mapping

| Ours | Original |
| --- | --- |
| `vicreg_obs` | `VICRegObjective` (`pred_attr='obs'`) + inner `PredictionObjective` |
| `InverseDynamics` | `IDMObjective.action_predictor` via `build_conv(CONV_LAYERS_CONFIG['a'])` |
| `idm_loss` | `IDMObjective.__call__` with `use_pred=false` |
| `prediction_proprio` | `PredictionObjective` (`pred_attr='proprio'`) |
| `Level1Objective` | sum of `objectives_l1` `total_loss` in `pldm/train.py` |

Traced files: `pldm/objectives/{vicreg,idm,prediction,__init__}.py`, `pldm/train.py` (build + sum), `pldm/models/misc.py::Projector` / `build_projector`, `pldm/models/utils.py::{flatten_conv_output,build_conv}`.

### Active released L1 YAML (`large_diverse_25maps.yaml`)

```
objectives:
  - ObjectiveType.VICRegObs
  - ObjectiveType.IDM
  - ObjectiveType.PredictionProprio
```

| Field | Value | Used? |
| --- | --- | --- |
| `vicreg_obs.sim_coeff` | 1 | yes (obs prediction MSE) |
| `vicreg_obs.std_coeff` | 29.409481669124336 | yes (t=0 encoded obs) |
| `vicreg_obs.cov_coeff` | 17.8664279184067 | yes (t=0 encoded obs) |
| `vicreg_obs.std_coeff_t` | 2.9199 | yes (encoded obs t=1..T-1, across time) |
| `vicreg_obs.sim_coeff_t` | 0 | no (term skipped) |
| `vicreg_obs.cov_coeff_t` | 0 | no (term skipped) |
| `vicreg_obs.projector` | `id` | Identity, 0 params |
| `vicreg_obs.adjust_cov` | true | yes |
| `vicreg_obs.cov_per_feature` | false | unused branch |
| `idm.coeff` | 4.810550706458433 | yes |
| `idm.arch` / `arch_subclass` | `conv` / `a` | yes |
| `idm.use_pred` | false | yes (GT encodings only) |
| `prediction_proprio.global_coeff` | 2.416154262252218 | yes |
| `probe` | coeff 1, subclass b | **inactive** (not in `objectives`) |

`repr_dim` passed to the factory is `level1.spatial_repr_dim = (18, 43, 43)`. VICRegObs projector is Identity so this size is unused. IDM uses it as fused spatial input: concat channels 36.

### VICRegObs (executed math)

No learned projector. Targets are **not** detached.

**Similarity (invariance)** is original `PredictionObjective` on **visual** maps:

```
sim = mean( (obs_gt[1:] - obs_pred[1:])^2 )
```

`obs_*` are `[T,B,16,H,W]`. This is **not** a cosine / VICReg-on-predictions term.

**Std / cov** regularize **encoded** `obs_gt` only (not predictions):

```
z = flatten(obs_gt)                         # [T, B, 16*H*W]
# batch VICReg at t=0, K=B:
x = z[:1] - mean_K(z[:1])                   # [1, B, D]
std = mean_D( relu(1 - sqrt(var_K(x) + 1e-4)) )
cov = ( ||X^T X / (B-1)||_F^2 - ||diag||^2 ) / D / (D-1)
# temporal std on t=1..T-1, K=T-1, per batch item:
std_t = mean over B of the same hinge, var across time
```

`var` is PyTorch unbiased (`unbiased=True`). `adjust_cov=true` divides by `(D-1)` in addition to `D` (original comment). Covariance is implemented with the `K×K` Gram, algebraically equal to the original `D×D` einsum (unit-tested).

```
L_vicreg = 1·sim + 17.866…·cov + 29.409…·std + 2.9199·std_t
```

### IDM

`use_pred=false`:

```
curr, next = h_gt[:-1], h_gt[1:]            # fused [T-1,B,18,43,43]
x = cat(curr, next, dim=2).flatten(0,1)     # [(T-1)B, 36, 43, 43]
a_hat = ConvIDM_a(x)                        # [(T-1)B, 2]
L_idm = 4.810… · MSE(a_hat, actions.flatten(0,1))
```

Architecture (original `build_conv` default `group_factor=4`): Conv36→32 + GN(8)+ReLU, MaxPool2, Conv32→32 + GN+ReLU, MaxPool2, Conv32→32 + GN+ReLU, Flatten, Linear(3200, 2). Spatial 43→21→10.

### PredictionProprio

Spatial maps, not `[B,2]`:

```
L_prop = 2.416… · mean( (proprio_gt[1:] - proprio_pred[1:])^2 )
```

`proprio_*` are `[T,B,2,43,43]`. No decoder.

### Temporal indexing

| Term | Left | Right |
| --- | --- | --- |
| VICReg sim / PredProprio | `pred[1:]` | `gt[1:]` |
| IDM pair | `h_gt[t], h_gt[t+1]` | `actions[t]` |
| VICReg std/cov | `obs_gt[0]` only | — |
| VICReg std_t | `obs_gt[1:]` across time | — |

`h_pred[0] = h_gt[0]` is excluded from prediction MSEs. Recursive `h_pred[t+1] = f_L(h_pred[t], a_t)`.

### Detach / gradients

No `detach` in any of the three objectives.

- Encoder: sim (as target), std/cov/std_t, IDM, PredProprio (as target)
- Predictor: sim, PredProprio (not IDM)
- IDM head: IDM only

### Parameter counts

| Module | Ours | Original |
| --- | --- | --- |
| VICReg projector | 0 | 0 (`Identity`) |
| PredProprio | 0 | 0 |
| IDM | **35,490** | **35,490** (`build_conv` subclass `a`, input `(36,43,43)`) |

### Tests / smoke / overfit

```
PYTHONPATH=src python -m pytest tests/test_hwm_faithful_level1_losses.py -q
PYTHONPATH=src python scripts/smoke_hwm_faithful_level1_losses.py
PYTHONPATH=src python scripts/overfit_hwm_faithful_level1_tiny.py
```

Unit tests (CPU, 2026-09-09): `13 passed in 1516.30s`.

Smoke (CPU, T=15, B=2): `h_gt`/`h_pred` `[15,2,18,43,43]`, `h_pred[0]=h_gt[0]`, `total=66.059`, `vicreg_obs=33.274` (sim 8.581, std 0.764, cov 0.00790, std_t 0.710), `idm=7.122`, `pred_proprio=25.663`; encoder/predictor/IDM grads ok. Params encoder 33,296 / predictor 20,370 / IDM 35,490.

Tiny overfit (deterministic T=15, B=2, Adam `lr=1e-3`, 15 steps, no dataset):

| step | total | vicreg | idm | pred_proprio |
| --- | --- | --- | --- | --- |
| 0 | 54.808 | 37.293 | 3.340 | 14.175 |
| 7 | 24.600 | 23.179 | 0.220 | 1.201 |
| 14 | 20.323 | 19.514 | 0.086 | 0.723 |

Total **54.808 → 20.323**.

### Differences from original

- No `.cuda()`; device follows tensors.
- VICReg cov uses the `K×K` Gram (same scalar as `D×D` einsum; required for CPU 16×43×43).
- Clean modules; unused temporal-zero branches omitted.
- `encode_sequence` flattens T×B through the M1 encoder (same per-frame map).

### Not in M3

Full Diverse Maze training, location probes, optimizer schedule/epochs from YAML, dataset loader, Level 2, `z`, hierarchical planning, AntMaze. Level-1 MPPI is M4 (Section 20).

---

## 20. M4 implementation (Level-1 MPPI / `pi_L`)

**Status: IMPLEMENTED** for planner architecture, cost, sampling/update semantics, and synthetic validation. No Diverse Maze environment loop, no 500/1000-sample eval, no Level 2.

Faithful HWM `pi_L` is this planner, **not** the BC worker in `src/hwm_director/`.

```
a_{0:T-1} = pi_L(h_t, o*; f_L)
```

`h_t` is the current fused L1 state `[B,18,43,43]`, `o*` is the target **visual** map `[B,16,43,43]`, `f_L` is the M2 residual conv predictor. The first action of the returned sequence is the one eventually sent to the environment.

### Files

```
src/hwm_faithful/planning/config.py
src/hwm_faithful/planning/actions.py
src/hwm_faithful/planning/costs.py
src/hwm_faithful/planning/mppi.py
src/hwm_faithful/planning/level1_planner.py
src/hwm_faithful/planning/__init__.py
tests/test_hwm_faithful_mppi.py
scripts/smoke_hwm_faithful_level1_mppi.py
```

### Original files / classes traced (SHA `e197375`)

| Original | Role |
| --- | --- |
| `pldm/planning/planners/mppi_torch.py` `MPPI` | sampling, bound, perturbation cost, weights, `U` update |
| `pldm/planning/planners/mppi_planner.py` `MPPIPlanner` | per-env controllers, `@torch.no_grad` `plan()`, one `command()` |
| `pldm/planning/planners/mppi_planner.py` `LearnedDynamics` | T-loop of one-step `forward_multiple`; `train(False)` |
| `pldm/planning/planners/mppi_planner.py` `RunningCost` | **actual** L1 step cost (visual MSE) |
| `pldm/planning/objectives_v2.py` `ReprTargetMPCObjective` | target storage; linspace `__call__` is **not** the MPPI step cost |
| `pldm/planning/planners/enums.py` `MPPIConfig`, `PlannerConfig` | defaults; YAML overrides `lambda_=0.0025` |
| `pldm/planning/utils.py` `normalize_actions` | Euclidean-norm rescale, **not** per-component `[0,1]` clip |
| `pldm/planning/mpc.py` | planner construction, `replan_every` env loop, `unnormalize_action` |
| `pldm_envs/utils/normalizer.py` `unnormalize_action` | `a * std + mean` after the planner bound |

### Exact MPPI equations (executed original)

Let `U ∈ R^{T×2}` be the nominal plan (unbounded internally). Covariance `Σ = noise_sigma · I` with **`noise_sigma = 5` the diagonal variance**, not the std (`std = √5`).

```
ε ~ N(0, Σ)                         # [K, T, 2]
ũ = bound(U + ε)                    # Euclidean-norm rescale into [min_step, max_step]
ε' = ũ − U                          # clipped residual
c_k^roll = Σ_{t=t0}^{T-1} mean_D (flatten(o_{t+1}^{(k)}) − flatten(o*))^2
c_k^pert = λ Σ_{t,i} U_{t,i} (Σ^{-1} ε')_{k,t,i}
c_k = c_k^roll + c_k^pert
β = min_k c_k
ω_k = exp(−(c_k − β) / λ) / Σ_j exp(−(c_j − β) / λ)
U ← U + Σ_k ω_k ε'_k
```

`z_reg` is not applied at L1 (`latent_actions=False`). `noise_abs_cost=False`. `u_per_command=-1` returns the full `U`.

**Refinement iterations: 1.** `MPPIPlanner.num_refinement_steps` defaults to 1 and is never looped. `plan()` calls `command(..., shift_nominal_trajectory=False)` once.

### Candidate / action tensor layout

| Tensor | Layout |
| --- | --- |
| original noise / candidates | `[K, T, 2]` per env |
| original stacked return | `[B, T, 2]` |
| our batched K×B rollout | candidates `[K, T, B, 2]` → model `[T, K·B, 2]` → fused `[T+1, K, B, 18, 43, 43]` |
| returned `action_sequence` | `[B, T, 2]` (bound, then unnormalize) |
| returned `predicted_trajectory` | `[T+1, B, 18, 43, 43]` from **unbounded** `U` (original quirk) |

No Python loop over `K`. Loop over `B` matches original per-env controllers.

### Action bounds / transform

YAML `min_step=0`, `max_step=1`, `clamp_actions=False` does **not** clip components to `[0, 1]`.

```
coeff = min(max(||a||, 0), 1) / (||a|| + 1e-6)
a ← a * coeff
```

Magnitude is projected onto the unit disk; direction (including negatives) is preserved. Applied (1) to sampled candidates inside MPPI and (2) to the returned plan. Then `unnormalize_action`: `a * std + mean`. M4 synthetic uses identity stats (`mean=None`). Dataset maze stats (`std ≈ 0.41`) are not invented here.

Internal `U` is **not** re-bounded after the weighted update (original).

Pipeline:

```
sampled internal action  →  Euclidean-norm bound  →  f_L input (candidates)
nominal U (unbounded)    →  Euclidean-norm bound  →  unnormalize  →  env action
```

### Representation cost (executed `RunningCost`)

- Cost entity: `obs_component` only → visual `[K, 16, 43, 43]`, **proprio excluded**.
- `mean` over flattened feature dim of squared error (MSE), then **sum** selected timesteps.
- `h0` is not costed. MPPI costs the state **after** each dynamics step (`ĥ_1 … ĥ_T`).
- `sum_all_diffs=true` → every predicted step, equal weights.
- `sum_all_diffs=false` → last `sum_last_n` (default 3) predicted steps.
- YAML `loss_coeff_first` / `loss_coeff_last` are **unused** on the MPPI running-cost path (they only affect `ReprTargetMPCObjective.__call__`). M4 default `apply_loss_coeff_ramp=False`.
- Flat L1: `pred_encoder=None` (hierarchical L1-to-L2 encoder is M7, not M4).

### Warm start vs receding horizon (do not confuse)

1. **Inside `plan()` (implemented):** `shift_nominal_trajectory=False` on `command()`. If `plan_size < last_plan_size`, shift `U` that many times then `change_horizon`. Hierarchical L1 horizon is typically fixed at `l2_step_skip=10`, so this often no-ops.
2. **Env loop (`mpc.py`, not implemented in M4):** replan every `replan_every=4`. Between replans, execute `planned_actions[j, 0]` from `actions[:, i % replan_every:]`. That is **not** MPPI's internal shift.

`Level1MPPIPlanner.shift_nominal_trajectory()` exists for later env callers; `plan()` does not call it.

### No-grad

`Level1MPPIPlanner.plan` is `@torch.no_grad()`. Predictor `train(False)` during planning, then restored. Matches `MPPIPlanner.plan` + `LearnedDynamics.before/after_planning_callback`.

### Mapping to `pi_L`

```
pi_L = Level-1 MPPI over f_L
     ≠ BC worker in hwm_director
```

This is an online planning procedure induced by the learned Level-1 world model. That is the scientific HWM vs Director difference at the low-level controller.

### Tests

```
PYTHONPATH=src python -m pytest tests/test_hwm_faithful_mppi.py -q
PYTHONPATH=src python scripts/smoke_hwm_faithful_level1_mppi.py
```

Results (CPU, 2026-09-09): **24 passed in 93.50s**.

Toy additive dynamics (`s ← s + a`, target `[0.6, 0]`, K=48, T=3): **initial cost 0.540000 → optimized 0.035837**.

HWM random-weight smoke (K=8, T=3, B=1): fused `[1,18,43,43]`, target `[1,16,43,43]`, candidates `[8,3,2]`, trajectory `[4,1,18,43,43]`, exec cost **8.165 → 8.132**, returned actions `[1,3,2]`, finite, no grads.

### Differences from original

- Clean modules instead of copying UM-ARM-Lab `mppi_torch` / `LearnedDynamics`.
- `K` candidates rolled with M2 `predictor.rollout` (batched) rather than a Python T-loop of one-step `forward_multiple`. Recurrence is the same.
- Diagonal `Σ` sampled as `N(0,1)*√noise_sigma` instead of `MultivariateNormal` (identical for `diag(5,5)`).
- Bound applied to the full `[K,T,2]` tensor. Original `_slice_control` indexes `T` as if it were flattened `T·ν`; for `ν=2` it still covers every timestep, but is a leftover bug. Values match if each vector is independently norm-rescaled.
- Identity action unnormalize unless dataset `mean`/`std` are passed. No `.cuda()`.
- No ensemble, latent `z`, `pred_encoder`, `z_reg` (L1 unused), or env/MPC loop.
- `MPPIConfig.lambda_` dataclass default in original is `0.005`; released Diverse Maze planning YAML uses **`0.0025`**. We follow the YAML.

### Not in M4

Level-2 world model, latent `z`, Level-2 MPPI, hierarchical planner, Diverse Maze eval, full training, AntMaze, BC worker, `Q_H`, SoftReach, RSSM, datasets, PACE jobs. Level-2 skip/`z` is M5 (Section 21).

---

## 21. M5 implementation (L2 skip-10 inputs and latent `z`)

**Status: IMPLEMENTED** for temporal abstraction, identity L2 state, train-time posterior, and L2 action encoder. Level-2 predictor `f_H` is M6 (Section 22).

### Files

```
src/hwm_faithful/level2/temporal_abstraction.py
src/hwm_faithful/level2/identity.py
src/hwm_faithful/level2/posterior.py
src/hwm_faithful/level2/action_encoder.py
src/hwm_faithful/level2/freeze.py
src/hwm_faithful/level2/__init__.py
tests/test_hwm_faithful_level2_inputs.py
scripts/smoke_hwm_faithful_level2_inputs.py
```

### Original files / classes traced (SHA `e197375`)

| Original | Role |
| --- | --- |
| `pldm_envs/diverse_maze/d4rl.py` `D4RLDataset` | `l2_n_steps_total = 6*10+1 = 61`; image/proprio **skip 10**; actions **no skip** then `split(10)` |
| `large_diverse_25maps_l2.yaml` | `l2_step_skip=10`, `l2_n_steps=6`, `chunked_actions=true`, `stack_states=1` |
| `pldm/models/encoders/encoders.py` `IdentityEncoder` | concat L1 `obs_component` + `proprio_component`; 0 params |
| `pldm/models/hjepa.py` `HJEPA.forward_posterior` | frozen L1 `encode_only=True` on already-subsampled `l2_states` |
| `pldm/models/jepa.py` | L2 `posterior_input_dim = l1_action_dim * step_skip` (=20) |
| `pldm/models/misc.py` `PosteriorContinuous`, `MLP` | 20→32→32→16, LayerNorm(mu), softplus+min_std |
| `pldm/models/predictors/sequence_predictor.py` | flatten chunk; **`z = mu`**; `sample()` unused |
| `pldm/models/predictors/conv_predictors.py` `ConvPredictor` | `action_encoder_arch='8-64-8'` then `Expander2D` |
| `pldm/train.py` | `freeze_l1`: `requires_grad=False` on all L1 params |

### Exact state subsampling

Window length 61. Images/proprio/locations: `[start : start+61 : 10]`.

L2 states are L1 times **0, 10, 20, 30, 40, 50, 60** relative to the window → **7** tensors `[7, B, 18, 43, 43]` after identity concat.

This is **not** encoding every L1 frame then pooling. The dataset already drops 9 of every 10 images; frozen L1 encodes only those 7 frames. Subsampling an already-encoded dense fused sequence at the same indices is equivalent (deterministic encoder).

L2 identity backbone adds **no** extra proprio expander and **no** normalization. Input is L1 visual `[B,16,43,43]` + L1 proprio map `[B,2,43,43]` → fused `[B,18,43,43]`.

### Exact action chunk boundaries

Primitive actions: `actions[start : start+60]` (**`skip_frame` is not applied to actions**).

Then `split(l2_step_skip=10)`:

| chunk | L1 action indices | connects |
| --- | --- | --- |
| 0 | `[0:10]` | `H_0` (t=0) → `H_1` (t=10) |
| 1 | `[10:20]` | t=10 → 20 |
| 2 | `[20:30]` | |
| 3 | `[30:40]` | |
| 4 | `[40:50]` | |
| 5 | `[50:60]` | t=50 → 60 |

Shape after original stack + batch transpose: `[6, B, 10, 2]`.

### Flatten order

`view(B, -1)` on `[B, 10, 2]` is C-order:

```
[a_0x, a_0y, a_1x, a_1y, ..., a_9x, a_9y] ∈ R^20
```

YAML `posterior_input_dim: 20` is overwritten in `JEPA.__init__` by `2 * 10`; same value.

### Posterior architecture

```
20 → Linear+ReLU 32 → Linear+ReLU 32 → Linear 16
chunk → (mu, std_raw) each R^8
mu  = LayerNorm(8)(mu)
std = softplus(std_raw) + 0.05
z   = mu
```

No BatchNorm (`MLP` default `norm=None`). Live original `PosteriorContinuous`: **2272** params. Ours: **2272**.

### Meaning of `z`

`z ∈ R^8` is the **Level-2 action / macro-action**.

- **Not** an (x, y) subgoal
- **Not** a state representation
- **Not** a learned high-level policy output

**Train:** 10 primitive actions → posterior → `z`.  
**Plan (later M7):** L2 MPPI proposes `z` directly; the posterior is not used.

### Deterministic semantics and `z_min_std`

Released `z_stochastic=false`. Executed `SequencePredictor.forward_multiple` sets `posterior = posterior_mu` with **no** `rsample`. `PosteriorContinuous.sample()` exists and is unused on this path.

`z_min_std=0.05` still enters `std = softplus(std_raw) + 0.05`. That `std` is stored (`posterior_vars`) but does **not** affect `z`. Released L2 objectives have **no KL**, so the std half of the last linear gets **no prediction-loss gradient**.

### Action encoder `8-64-8` (separate from posterior)

```
z [B,8]
  Linear 8→64 + ReLU
  Linear 64→8            # last ReLU removed
  Expander2D → [B, 8, 43, 43]
```

The arch string **includes the input width** (unlike `posterior_arch='32-32'`). Live original: **1096** params. Ours: **1096**. Identity backbone: **0**.

### Freeze L1

`freeze_l1=true` sets `requires_grad=False` on every L1 parameter. It does not call `eval()`. L2 posterior and action encoder remain trainable.

### Tests

```
PYTHONPATH=src python -m pytest tests/test_hwm_faithful_level2_inputs.py -q
PYTHONPATH=src python scripts/smoke_hwm_faithful_level2_inputs.py
```

Results (CPU, 2026-09-10): **15 passed in 3.25s**.

Smoke: L1 fused `[61,2,18,43,43]` → L2 states `[7,2,18,43,43]`, chunks `[6,2,10,2]`, flat `[6,2,20]`, `z` `[6,2,8]`, encoded spatial `[6,2,8,43,43]`; indices `(0,10,...,60)`; first chunk `[0,10)`; posterior 2272; action encoder 1096; identity 0; repeated `z` equal; L1 frozen trainable=0 / no param grads; posterior + action-encoder MLP grads yes.

### Differences from original

- Clean modules; no `SequencePredictor` / `ConvPredictor` / dataset I/O.
- `ReLU()` not `ReLU(inplace=True)` (values identical).
- Dense fused + subsample is supported as equivalent to original “subsample images then encode”.
- Optional `stochastic=True` exists for tests; released path is deterministic `z=mu`.
- L2 MPPI / hierarchical planner are later (M7).

### Not in M5

Level-2 MPPI, hierarchical planner, Diverse Maze eval, full training, AntMaze, datasets, PACE jobs. `f_H` and L2 prediction losses are M6 (Section 22).

---

## 22. M6 implementation (Level-2 residual predictor `f_H`)

**Status: IMPLEMENTED** for architecture parity, parameter parity of executed `f_H`, recursive rollout, PredictionObs + PredictionProprio, tiny overfit, and M5→M6 smoke. **M7 is not started.**

### Mapping

```
f_H(H_t, z_t) → Ĥ_{t+1}
```

`f_H` is the Level-2 residual predictive world model conditioned on latent macro-action `z ∈ R^8`. One L2 transition spans **10 Level-1 wrapper steps**. Posterior is train-time only; planning later proposes `z` directly into `f_H`.

Wu status after M6: `E` = L1 encoder, `f_L` = L1 predictor, `pi_L` = L1 MPPI, `f_H` = this module. Missing: `pi_H` = L2 MPPI (M7).

### Files

```
src/hwm_faithful/level2/predictor.py
src/hwm_faithful/level2/world_model.py
src/hwm_faithful/losses/prediction_obs.py
src/hwm_faithful/losses/level2_objective.py
tests/test_hwm_faithful_level2_predictor.py
scripts/smoke_hwm_faithful_level2_predictor.py
scripts/overfit_hwm_faithful_level2_tiny.py
scripts/count_original_l2_predictor_params.py
```

Also: `shapes.py` (`L2_PREDICTOR_IN_CHANNELS=26`), `losses/coefficients.py` (`PRED_OBS_COEFF`).

### Original classes / functions traced (SHA `e197375`)

| Original | Role |
| --- | --- |
| `pldm/models/predictors/predictors.py` `build_predictor` | `predictor_arch=conv2` → `ConvPredictor` |
| `ConvPredictorConfig["l2_d4rl_e_p"]` | 5-layer conv table (first in-ch **42 overridden**) |
| `pldm/models/utils.py` `build_conv(..., group_factor=8)` | GN+ReLU on all but last conv |
| `ConvPredictor.forward` | `z → MLP 8-64-8 → Expander2D → cat([H, z_map], 1) → conv → residual` |
| `SequencePredictor.forward_multiple` | open-loop from `state_encs[0]`; `z = posterior_mu` |
| `IdentityEncoder` | concat L1 visual+proprio; **0** learned params; no extra norm |
| `pldm/objectives/prediction.py` `PredictionObjective` | `(enc[1:]-pred[1:]).pow(2).mean() * global_coeff` |
| `large_diverse_25maps_l2.yaml` `objectives_l2` | **only** PredictionObs + PredictionProprio |

YAML `predictor_ln: true` constructs `SequencePredictor.final_ln = LayerNorm((18,43,43))` (**66564** params). `ConvPredictor.forward` **never applies it**. We omit it (executed path, not the unused YAML name).

### Exact L2 state into the predictor

`H_t ∈ [B, 18, 43, 43]`: channels `0:16` visual, `16:18` expanded proprio. Full fused 18-channel state. No new learned L2 encoder, no extra normalization, no compression. Identity backbone is concat-only (M5).

### Exact `z` conditioning and predictor input

```
z [B, 8]
  → Linear 8→64 + ReLU
  → Linear 64→8
  → Expander2D → z_map [B, 8, 43, 43]
x = cat([H, z_map], dim=1)     # [B, 26, 43, 43]
```

Order is **H then z_map**. `action_encoder_arch` includes the input width 8.

### Exact `l2_d4rl_e_p` executed layers

Table entry starts at 42 in-channels; `build_conv` overrides layer 0 to **26**. `group_factor=8` → `GroupNorm(32//8)=GroupNorm(4)`. Spatial size stays 43 (`k=5,s=1,p=2`). Last layer: Conv only (no GN, no ReLU).

| # | in → out | k | s | p | norm | act |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 26 → 32 | 5 | 1 | 2 | GN(4) | ReLU |
| 2 | 32 → 32 | 5 | 1 | 2 | GN(4) | ReLU |
| 3 | 32 → 32 | 5 | 1 | 2 | GN(4) | ReLU |
| 4 | 32 → 32 | 5 | 1 | 2 | GN(4) | ReLU |
| 5 | 32 → 18 | 5 | 1 | 2 | none | none |

### Residual semantics

```
delta = conv(cat(H, z_map))     # [B, 18, 43, 43]
H_next = H + delta              # all 18 fused channels
```

No post-add normalization. Residual is **not** visual-only.

### Parameter counts (live original vs ours)

Original instantiated with released L2 predictor config; counted `.layers` + `.action_encoder` only (not posterior, not unused LN).

| Module | Original | Ours |
| --- | --- | --- |
| action encoder `8-64-8` | **1096** | **1096** |
| conv `l2_d4rl_e_p` | **112402** | **112402** |
| **`f_H` total** | **113498** | **113498** |
| posterior (not part of `f_H`) | 2272 | 2272 |
| identity backbone | 0 | 0 |
| unused `final_ln` | 66564 | **omitted** (never applied) |

Trainable L2 graph (posterior + `f_H`): **115770**.

### Rollout

`H0 [B,18,43,43]`, `z_seq [T,B,8]` → `[T+1,B,18,43,43]`.

`pred[0] = H0`; `pred[t+1] = f_H(pred[t], z[t])` using **predicted** `H`, not teacher-forced GT.

Released training: `T = 6` → `[7, B, 18, 43, 43]`.

### Training forward (no optimizer)

`H_gt [7,B,18,43,43]`, chunks `[6,B,10,2]`:

1. posterior each chunk → `z [6,B,8]` (`z = mu`)
2. open-loop `f_H` from `H_gt[0]` → `H_pred [7,B,18,43,43]`

Exposes `z`, `posterior_mu`, `posterior_std`, `H_gt`, `H_pred`.

### Exact L2 losses

Released `objectives_l2.objectives`: **PredictionObs**, **PredictionProprio** only. No VICReg, IDM, or KL.

Original `PredictionObjective.__call__`:

```
encodings = backbone.{obs,proprio}_component[1:]
predictions = pred_output.{obs,proprio}_component[1:]
pred_loss = (encodings - predictions).pow(2).mean()
total = pred_loss * global_coeff
```

No detach. No extra spatial reduction. Index 0 (copied `H0`) is excluded. Both YAML coeffs are `2.416154262252218`.

```
L_obs     = 2.416154262252218 * mean((H_pred[1:, :16] - H_gt[1:, :16])²)
L_proprio = 2.416154262252218 * mean((H_pred[1:, 16:] - H_gt[1:, 16:])²)
L         = L_obs + L_proprio
```

Time alignment: `pred[t]` vs `gt[t]` for `t = 1..6` (predictions of states at L1 times 10,20,…,60).

### Posterior `mu` / `std` gradients under L2 loss

`z = mu`; `std` is computed (`softplus + 0.05`) and stored, but does not enter `f_H` or the prediction losses. **No KL.**

Under actual L2 loss: last posterior linear `32→16` — **mu half (`weight[:8]`) gets gradient**; **std half (`weight[8:]`) gradient is exactly 0**. LayerNorm on mu gets gradient. This is original behavior; we do not “fix” it.

### Tests

```
PYTHONPATH=src python -m pytest tests/test_hwm_faithful_level2_predictor.py -q
PYTHONPATH=src python scripts/smoke_hwm_faithful_level2_predictor.py
PYTHONPATH=src python scripts/overfit_hwm_faithful_level2_tiny.py
```

Results (CPU, 2026-09-10): **21 passed in 105.42s**.

### Tiny overfit

Synthetic `B=2`, 7 L2 states, 6 action chunks. Adam `lr=1e-3`, 40 steps. Train posterior + L2 action encoder + L2 predictor only (no L1).

| | total | obs | proprio |
| --- | --- | --- | --- |
| step 0 | 6.293263 | 3.311854 | 2.981409 |
| step 20 | 0.323978 | 0.296541 | 0.027438 |
| step 39 | 0.061829 | 0.051963 | 0.009866 |

`6.293263 → 0.061829` (decreased). Graph can overfit a tiny deterministic sample.

### Differences from original

- Clean `Level2Predictor` accepts `z` directly; posterior lives on `Level2WorldModel` (train helper), not inside `f_H`.
- Omit unused `SequencePredictor.final_ln` (66564 params, never applied in `ConvPredictor.forward`).
- `ReLU()` not `ReLU(inplace=True)`.
- No `HJEPA` / dataset / optimizer / L2 MPPI / prior / VICReg / IDM / KL.

### Not in M6

Level-2 MPPI, hierarchical planner, environment eval, full Diverse Maze training, AntMaze, datasets, PACE jobs. **M7 is Section 23.**

---

## 23. M7 implementation (Level-2 MPPI `pi_H` + hierarchical handoff)

**Status: IMPLEMENTED** for L2 MPPI equations, z bounds, unused `z_reg`, visual cost, variable T2 helper, `pred_obs[1]` handoff, L1 horizon = 10, final-transition planner call, synthetic tests, and hierarchy smoke. **M8 is not started** (no env loop / Diverse Maze eval).

### Mapping

```
z_{0:T2-1} = pi_H(H_t, o*; f_H)
```

`pi_H` is online MPPI over latent macros `z ∈ R^8`. The first coarse predicted visual `pred_obs[1]` (one L2 step = 10 L1 wrapper steps) is the L1 target:

```
a_{0:9} = pi_L(H_t, pred_obs[1]; f_L)
```

Wu mapping is now complete on the planner/model side:

| symbol | module |
| --- | --- |
| `E` | L1 encoder (M1) |
| `f_L` | L1 residual predictor (M2) |
| `pi_L` | L1 MPPI (M4) |
| `f_H` | L2 residual predictor (M6) |
| `pi_H` | L2 MPPI (M7) |

### Files

```
src/hwm_faithful/planning/level2_planner.py
src/hwm_faithful/planning/hierarchical_planner.py
src/hwm_faithful/planning/config.py          # Level2MPPIConfig, HierarchicalPlannerConfig
src/hwm_faithful/planning/actions.py         # bound_z
src/hwm_faithful/planning/costs.py           # z_regularization
src/hwm_faithful/planning/mppi.py            # optional bound_fn
tests/test_hwm_faithful_level2_mppi.py
tests/test_hwm_faithful_hierarchical_planner.py
scripts/smoke_hwm_faithful_level2_mppi.py
scripts/smoke_hwm_faithful_hierarchical.py
```

### Original classes traced (SHA `e197375`)

| Original | Role |
| --- | --- |
| `pldm/planning/mpc.py` `_construct_planner(l2=True)` | `latent_actions=True`; `clamp_actions=True`; `ReprTargetMPCObjective2` |
| `pldm/planning/planners/mppi_planner.py` `MPPIPlanner` | per-env MPPI; `@torch.no_grad`; one `command(shift=False)` |
| `LearnedDynamics` | `forward_multiple(..., latents=z)` when `action_dim=0` |
| `RunningCost` | actual step cost (visual MSE); not `Objective2.__call__` |
| `mppi_torch.py` `MPPI` | sample, bound, perturbation cost, weights, `U` update |
| `normalize_actions` | L2: **per-component clamp** (`clamp_actions=True`) |
| `two_lvl_planner.py` `TwoLvlPlanner` | `reset_targets(pred_obs[1])`; L1 `plan_size=l2_step_skip` |
| `mpc.py` `_perform_h_mpc` | stage 1 hierarchical; stage 2 `final_trans_steps=15` flat L1 |
| `hmpc.py` `determine_optimal_depths` | **dormant** (`probe_depth=false`) |

### Exact L2 MPPI equations (executed)

`U_H ∈ R^{T2×8}`. `Σ = noise_sigma · I` with **`noise_sigma=10` the diagonal variance** (`std=√10`). `l2_use_latent_mean_std=false` → zero-mean isotropic Gaussian, not dataset latent std.

```
ε ~ N(0, 10 I)                      # [K, T2, 8]
ũ = clamp(U_H + ε, -2.5, 2.5)       # per-component (see bounds)
ε' = ũ − U_H
c_k^roll = Σ_{t=1}^{T2} mean_D (flatten(ô_t^{(k)}) − flatten(o*))^2
c_k^pert = λ Σ_{t,i} U_{t,i} (Σ^{-1} ε')_{k,t,i}
c_k = c_k^roll + c_k^pert           # z_reg NOT added
β = min_k c_k
ω_k = exp(−(c_k − β) / λ) / Σ_j exp(−(c_j − β) / λ)
U_H ← U_H + Σ_k ω_k ε'_k
```

`λ = 0.0025`. **Refinement iterations: 1.** `u_per_command=-1` returns full `U_H`.

Returned `z_sequence` is **bound** `U_H`. Returned trajectory is rolled from **unbounded** `U_H` (same L1 quirk). No `unnormalize` on latent `z`.

### z bounds / transform

YAML `min_step=-2.5`, `max_step=2.5`. Because `latent_actions` forces `clamp_actions=True`, this is **per-component clamp**, not L1's Euclidean-norm rescale, and not a 2.5-radius ball.

Released eval (`l2_latent_bounds_percentile=2.0`) replaces YAML ±2.5 with dataset percentile bounds, then clamps to `(min+0.1, max-0.1)`. Optional `z_min_bounds` / `z_max_bounds` on `Level2MPPIConfig` implement that path.

Quirk **not** used as maze default: without percentile stats, original `shape[-1]==8` branch clamps to leftover **Ant joint limits**. That would prevent faithful maze `z` ranges; M7 defaults to YAML ±2.5 per component.

### `z_reg_coeff=0.1`

Computed inside `_compute_rollout_costs` when `latent_actions`:

```
z_reg = −Normal(0,1).log_prob(ũ).mean(dim=(1,2)) * 0.1
```

**Never added to `cost_total`.** Candidate-dependent, unused. We compute it for diagnostics (`z_reg_applied=False`) and do not “fix” it.

### L2 representation cost

Same `RunningCost` as L1: **visual `obs_component` only** `[K,16,43,43]`, flattened MSE, **sum** over predicted steps (`h0` excluded). `sum_all_diffs=true` → all `t=1..T2`. Proprio excluded. Target is the **encoded final goal image** visual map (L2 identity `obs_component` is still 16 channels). No extra normalization. `loss_coeff_*` unused on this path. `Objective2.__call__` is unused by MPPI.

### Plan horizon

**Active (env loop, not inside `plan()`):**

```
T2 = max(min_plan_length, ceil((max_plan_length_l2 * 10 − env_step) / 10))
```

Difficulty override copies `max_plan_length_l2` onto `level2.max_plan_length`: medium **35**, hard **47**. YAML `max_plan_length=18` is the pre-override default. `min_plan_length=3`. Helper: `l2_env_plan_size`.

**Dormant:** `probe_depth=false` → `determine_optimal_depths` is never called.

The planner itself just uses the `plan_horizon` argument (like L1).

### Warm start

Inside `plan()`: `shift_nominal_trajectory=False`. If `plan_size < last_plan_size`, shift `U` that many times then `change_horizon`. Env `replan_every=4` is **not** implemented here (env loop, M8).

### L2→L1 handoff

Exact original:

```
l1_planner.reset_targets(l2_result.pred_obs[1].detach(), repr_input=True)
l1_planner.plan(..., plan_size=self.l2_step_skip)
```

- L1 target = first **predicted** L2 visual after current `H` → `[B,16,43,43]`
- Corresponds to **+10** wrapper steps
- Proprio ignored in the L1 target
- Hierarchical L1 does **not** receive the final goal (except stage 2)
- `pred_encoder = L2 IdentityEncoder` on hierarchical L1 is a no-op on already-visual maps

### L1 horizon in hierarchy

**Always `l2_step_skip = 10`.** Does not change near the terminal L2 transition. `final_trans_steps` is a separate later call.

### Final transition

Not inside `TwoLvlPlanner`. Env loop: hierarchical MPC for `n_steps - 15`, then flat L1 MPPI toward the **final goal encoding** for `final_trans_steps=15`. `HierarchicalPlanner.plan_final_transition` is that planner-side call. No env stepping.

### Posterior at plan time

**Unused.** Train: chunk → posterior → `z`. Plan: MPPI samples `z` → `f_H`. Smoke: `posterior calls during plan 0`.

### No-grad

`@torch.no_grad()` on `plan` / `plan_final_transition`. Predictors `train(False)` during planning, then restored. No grads into `f_H`, `f_L`, encoder, or posterior.

### Tests

```
PYTHONPATH=src python -m pytest tests/test_hwm_faithful_level2_mppi.py tests/test_hwm_faithful_hierarchical_planner.py -q
PYTHONPATH=src python scripts/smoke_hwm_faithful_level2_mppi.py
PYTHONPATH=src python scripts/smoke_hwm_faithful_hierarchical.py
```

Results (CPU, 2026-09-10): **22 passed**.

Toy additive `z` (T=1, K=64): **0.180000 → 0.069529**.

Random `f_H` smoke (K=8, T2=3): z `[1,3,8]`, trajectory `[4,1,18,43,43]`, exec **7.697 → 7.663**, finite, `posterior_used=False`, `z_reg_applied=False`, z in `[-2.5,2.5]`.

Hierarchy smoke (L2 K=8 T2=3, L1 K=8 T=10): L1 target `[1,16,43,43]`, primitives `[1,10,2]`, L2 **8.076 → 8.061**, L1 **53.044 → 52.794**, posterior calls **0**.

### Differences / original quirks (not repaired)

- `z_reg` computed, not applied.
- `probe_depth` / `determine_optimal_depths` dormant.
- One MPPI refinement.
- Unbounded `U` used for returned trajectory; bound `z` returned to the caller.
- YAML ±2.5 ignored when dataset percentile bounds exist; Ant 8-dim clamp leftover unused as maze default.
- `ReprTargetMPCObjective2.__call__` unused by MPPI (`RunningCost` is the cost).
- `_slice_control` leftover still covers all timesteps because `norm`/`clamp` is over `nu`.
- No env loop, `replan_every`, `action_repeat`, or Diverse Maze eval (M8).

### Not in M7

Full Diverse Maze evaluation, dataset percentile bound computation, L1/L2 training, AntMaze, PACE jobs.

---

## M8. Diverse Maze data / eval substrate (IMPLEMENTED)

M8 wires `hwm_faithful` to the **same** Diverse Maze pickle, `images.npy`, start/target files, hard-set normalizer, and environment package as original HWM. It does **not** train, does **not** run 40 medium + 40 hard evals, and does **not** regenerate data.

Code: `src/hwm_faithful/data/`. Baseline `src/hwm_director/` is untouched. Original HWM source is read-only.

### Dataset files (existing; not copied)

| Asset | Path | Status on this machine |
| --- | --- | --- |
| 25-map pickle | `hwm-original-repro/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps/data.p` | present (263M, 44959 episodes) |
| 25-map `images.npy` | YAML `/scratch/wz1232/data/maze2d_large_diverse_25maps/images.npy` | **missing locally** (~4.54M frames, would be tens of GB). Do not regenerate. Do not `np.load` without mmap. |
| 25-map PNG subset | `.../maze2d_large_diverse_25maps/images/` | 45012 PNGs only; not the training corpus |
| Probe pickle | `.../maze2d_large_diverse_probe/data.p` | present (1000 episodes) |
| Probe `images.npy` | `.../maze2d_large_diverse_probe/images.npy` | present, **2.91 GB**, mmap |
| Probe PNGs | `.../maze2d_large_diverse_probe/images/` | 101000 PNGs (same frames as npy) |
| Medium starts | `starts_targets_9_12.pt` | present, 40 trials |
| Hard starts | `starts_targets_13_16.pt` | present, 40 trials |
| Easy starts | `starts_targets_5_8.pt` | present, 40 trials |

M8 smokes use the **probe** corpus. Training `images.npy` lives only on the authors' `/scratch/wz1232/data/...` (and possibly a GPU filesystem from the original PACE repro).

### Dataset structure (traced, not guessed)

`torch.load(data.p)` → `list[dict]`:

- `observations`: `[101, 4]` float64 `(x, y, vx, vy)`
- `actions`: `[100, 2]` float32, raw roughly in `[-1, 1]`
- `map_idx`: int (0–24 on 25-map set)

`images.npy`: **uint8 NHWC** `[N, 98, 98, 3]`. Probe `N=101000` matches `1000 * 101`. Sample min/max **25 / 227** (not a full 0–255 span). Original loader: `np.load(..., mmap_mode="r")`.

Train/val: `val_fraction=0.2` is **unused**. `DatasetFactory._create_d4rl_datasets` sets `val_ds=None`. The 25-map pickle is the training set; probe is a separate probing/eval set. `crop_length=null` for train.

Episode boundaries: `cum_lengths` of `len(obs) - max(n_steps, 61) - (stack_states-1)` valid window starts. Probe with L2: 40 starts/episode → 40000 windows.

### Image preprocessing

**Stored images (training/probe npy):** already 98×98. No crop, no resize, no `/255`, no stacking (`stack_states=1`).

```
uint8 NHWC → float32 NCHW  (values stay ~[0, 255])
then (x - state_mean[:,None,None]) / (state_std[:,None,None] + 1e-6)
```

**Live env images:** `render_umaze` → `CenterCrop(426)` → `Resize(98)` → NCHW → same `normalize_state`. Goal image is rendered at the target xy with **zero velocity**, `set_to_obs=False` (state restored).

M1 still sees `[B, 3, 98, 98]` **after** this affine. Numerical parity vs original `normalize_state`: exact (atol 0) on a random uint8 frame.

### Proprio preprocessing

Field: maze `observations[:, 2:]` = `(vx, vy)`. Position is **excluded** from the encoder (empty `proprio_pos`). Eval: `get_proprio_vel` from `qvel`. Normalized with hard-set vel mean/std. Goal proprio for MPPI is **zeros** (`get_target_proprio`).

### Action normalize / unnormalize

Training collate: `(a - mean) / (std + 1e-6)`.
Unnormalize (planner → env): `a * std + mean` (**no** epsilon).
MPPI plans in normalized space, then `unnormalize_action` before `env.step`. YAML `action_repeat=4`, `mode='id'` (four identical physics steps per wrapper step).

### Hard-set stats (`normalizer_hardset=true`, `env_name=maze2d_large_diverse`)

| field | mean | std |
| --- | --- | --- |
| state (RGB) | `[146.5709, 120.0509, 93.3956]` | `[84.9847, 45.3689, 10.3962]` |
| action | `[0.0004, -0.0022]` | `[0.4095, 0.4082]` |
| location | `[4.3646, 4.2948]` | `[2.3662, 2.3378]` |
| proprio_pos | `[0, 0]` | `[0, 0]` (unused; maze pos empty) |
| proprio_vel | `[-0.0291, -0.0461]` | `[1.4084, 1.4102]` |

`min_max_state` is off. Sample-estimated stats in `build_normalizer` are discarded when hard-set fires.

### L1 / L2 windows

L1: images `[15, 3, 98, 98]`, proprio `[15, 2]`, actions `[14, 2]`, xy `[15, 2]`.

L2 primitive: 61 images / 60 actions. Then skip-10 → 7 states, 6 chunks of 10. Original `__getitem__` skip-samples L2 **images/proprio** and chunks **unskipped** actions. Our loader exposes the dense 61-step window and reuses `build_level2_inputs`. Indexing matches original `D4RLDataset[0]` on probe (tested).

### Goal representation

`encode_goal(encoder, goal_image, proprio=zeros)` → visual `[B, 16, 43, 43]`. Same as `mpc._encode_targets` + L2 identity encoder (no-op). Planner target is visual-only. xy is metrics-only.

### Start/target files

Dict: `starts`, `targets` (each `(2,)` xy), `map_layouts` (ASCII maze strings), `block_dists`, `turns`. Length 40. Medium trial 0: start `[3.19, 6.01]`, target `[8.06, 2.65]`, block_dist 10, turns 5.

### Environment adapter

`DiverseMazeEnvAdapter` wraps original `Maze2DEnvsGenerator` / `NormEvalWrapper` / `ActionRepeatWrapper`. Observations from the wrapper are **already** normalized. `step_normalized` unnormalizes with hard-set action stats; `step_raw` is for planner output that already unnormalized (M4/M7). `n_envs` default 1.

### Success metric

**Conceptual:** `success = ||xy - target_xy||_2 < 0.5`.

**Executed original path:** `CustomMazeEnv._is_goal_reached(threshold=0.5)` sets binary **reward**; `HierarchicalD4RLMPCEvaluator._construct_report` counts success if reward became true before horizon `T`.

### Copied-weight parity (architecture only; not the deployed model)

Random original weights copied by Conv2d/GroupNorm/Linear/LayerNorm order:

| module | result |
| --- | --- |
| L1 encoder (`MeNet6` → ours) | match rtol 1e-5 |
| L1 predictor (`ConvPredictor d4rl_b_p`) | match |
| posterior (`PosteriorContinuous 32-32`) | mu/std/z match |
| L2 action encoder (`8-64-8`) | spatial map match |
| L2 predictor (`l2_d4rl_e_p`) | one-step H match |

### Real forwards (probe, untrained weights, no optimizer)

L1: fused/rollout `[15, 2, 18, 43, 43]` finite. Losses (B=2 duplicate for VICReg): total **67.672**, vicreg_obs 38.908, idm 10.875, prediction_proprio 17.889.

L2: `H_gt [7,1,18,43,43]`, chunks `[6,1,10,2]`, `z [6,1,8]`, `H_pred [7,1,18,43,43]`. Losses: total **15.822**, prediction_obs 5.398, prediction_proprio 10.425.

### Memory

`np.load(images.npy, mmap_mode='r')`. Windows copy only the requested 15 or 61 frames. Probe mmap is 2.91 GB on disk; we do not materialize it. Do **not** `np.load` the missing 25-map `images.npy` if it appears later without mmap.

### Tests

```
PYTHONPATH=src python -m pytest tests/test_hwm_faithful_diverse_maze_data.py tests/test_hwm_faithful_diverse_maze_parity.py -q
PYTHONPATH=src python scripts/smoke_hwm_faithful_m8_real_data.py
```

**19 passed** (2026-09-10), including probe integration and original-code parity. Planner regression: 46 passed.

Hierarchical one-action on real encoded probe frames (K=4, untrained): L1 target `[1,16,43,43]`, primitives `[1,10,2]`, first unnormalized action `[-0.0484, 0.4031]`, finite.

Pure unit tests use a tiny synthetic pickle+npy. Probe/original-import tests skip if those paths are missing.

### Env reset/step smoke (gap → GPU job)

Login-node `mujoco_py` selected `LinuxCPUExtensionBuilder` and failed compiling `osmesashim.c` (`GL/osmesa.h` missing). M9 submits a GPU-node smoke (`scripts/sbatch_hwm_faithful_m9_pipeline.sbatch`, job `13067808`) with the known-good original eval environment:

```
MUJOCO_GL=egl
MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
LD_LIBRARY_PATH=...:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia
```

Only `env.reset()` and one `env.step()`. Result JSON: `checkpoints/hwm_faithful/l1_overfit/env_smoke.json` after the job runs. Until that file exists, the env gap is **pending GPU**, not closed.

### Remaining gaps before full training

- Local 25-map `images.npy` (mmap the existing file; do not regenerate). **Still missing; this blocks full M9 L1 training.**
- GPU-node env reset/step (job `13067808`).
- Dataset percentile L2 z bounds (eval-time, not M8/M9).
- Actual L1 training on 25 maps (blocked on images).
- L2 training (M10; do not start until L1 results are reviewed).
- 40 medium + 40 hard eval vs 82.5% / 90.0%.

### Not in M8

L1/L2 training, loading original HWM as our model, full medium/hard eval, dataset regeneration.

---

## M9. Real Level-1 training pipeline (MOSTLY RESOLVED after corrected retrain)

M9 implements an independent Level-1 trainer matching the released L1 setup (`large_diverse_25maps.yaml` at SHA `e197375`). **Level 2 is not trained.** Original pretrained L1 weights are not used as our model. `src/hwm_director/` is untouched.

### 25-map `images.npy` search (do not regenerate)

Searched (no render, no download of a new corpus):

| Location | Result |
| --- | --- |
| YAML `/scratch/wz1232/data/maze2d_large_diverse_25maps/images.npy` | path does not exist here |
| `hwm-original-repro/.../maze2d_large_diverse_25maps/images.npy` | **present after job 13071575**; see render-validation subsection |
| HuggingFace `datasets--kevinghst--maze2d-large-diverse-25maps` | **~281 MB**, pickle/refs only, not the multi-GB image tensor |
| `.../25maps/images/` PNG dir | 45012 files from cancelled render job **12745852**; incomplete |
| Probe `.../maze2d_large_diverse_probe/images.npy` | **present**, 2.91 GB, mmap |

Probe corpus (the only accessible real images):

- path: `/storage/scratch1/2/anampally3/hwm-original-repro/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_probe/images.npy`
- size: 2.91 GB
- shape: `(101000, 98, 98, 3)` uint8 NHWC
- mmap: yes (`mmap_mode='r'`)
- **not** the 4.54M-frame 25-map training set (`EXPECTED_25MAP_FRAMES = 4_540_859`)

`--mode train` requires `--require-25maps` and aborts unless `images.npy` has 4,540,859 frames. Full L1 submitted as job **`13111003`** after 25-map smoke **`13109069`** passed.

### Exact original L1 training loop (traced, not inferred)

Sources: `pldm/train.py`, `DatasetFactory` / `D4RLDataset`, `optimizer_factory.py`, `schedulers.py`, `pldm/data/utils.py`, YAML `large_diverse_25maps.yaml`.

Loop (L1-only, `hjepa.disable_l2: true`):

1. `states/actions` CUDA, `transpose(0, 1)` → time-leading
2. `scheduler.adjust_learning_rate(step)` with `step = epoch * len(loader) + batch_idx`
3. `sample_step += batch_size`
4. `forward_posterior` → encode GT sequence, recursive predictor rollout
5. sum `loss_info.total_loss` over VICRegObs + IDM + PredictionProprio
6. `backward`; `optimizer.step()`
7. log every 100 steps; `quick_debug` returns after 5 steps
8. save when `epoch > 0 and epoch % save_every_n_epochs == 0` or `epoch >= epochs`

`for epoch in range(self.epoch, self.config.epochs + 1)` with `epochs: 3` runs **indices 0,1,2,3** (four passes). We match that via `epoch_end_inclusive=True`.

`val_ds` is `None` (factory). `prioritized: false`. `shuffle=True`, `drop_last=True`. `num_workers=10`, `prefetch_factor=4`. No AMP. No gradient clipping. `compile_model: False`.

L1 windows: `l2_n_steps` defaults to 0, so `max_n_steps = n_steps = 15`. 25-map: 44959 episodes × (101−15) = **3,866,474** windows; with `drop_last` and `batch_size=128` → **30,206** optimizer steps per epoch.

### Active L1 config vs dead YAML

**MODEL (active):** encoder `menet6` / `d4rl_a`, late proprio `id_expand` fuse; predictor `conv2` / `d4rl_b_p` residual, action encoder `id`, `z_dim=0`.

**DATA (active):** `n_steps=15`, `batch_size=128`, `normalize=true`, `normalizer_hardset=true`, dataset `maze2d_large_diverse_25maps`.

**OBJECTIVES (active):** VICRegObs (`sim=1`, `std=29.409481669124336`, `cov=17.8664279184067`, `std_t=2.9199`, `adjust_cov=true`), IDM (`coeff=4.810550706458433`, `arch=conv`, `subclass=a`, `use_pred=false`), PredictionProprio (`2.416154262252218`). Coefficients unchanged.

**OPTIMIZER:** `Adam` (enum value string is `"sgd"`; factory constructs Adam), `base_lr=0.017632900482959527`, `weight_decay=1e-6`. Effective cosine peak `base_lr * 128/256 = 0.00881645`.

**SCHEDULER:** YAML omits `optimizer_schedule` → default **Cosine**, 10% warmup of `epochs * len(loader)`, cosine to `peak * 0.001`. Step 0 has **lr = 0**.

**TRAINING:** `epochs=3`, `seed=246`, `save_every_n_epochs=1`, `resume_if_possible=true`.

**Dead / unused:** `val_fraction=0.2`, `backbone_width_factor=2`, L1 `input_dim=4`, `probe` objective, `sim_coeff_t`/`cov_coeff_t=0`, `wandb`, eval YAML, `hjepa.step_skip=4`.

### Optimizer quirk (IDM head EXCLUDED; runtime-confirmed)

Original `OptimizerFactory` Adam param groups are **only** `model.level1` / `level2`. `IDMObjective` is a standalone `nn.Module`; the IDM **head is not in Adam**. Encoder still receives IDM gradients. `optimizer.step()` does **not** update IDM parameters.

Runtime probe during smoke job **13109069** (`scripts/verify_original_idm_optimizer.py`):

- `idm_n_params=35490`
- `probe_idm_in_param_groups=false`
- `probe_idm_receives_grad=true`
- `probe_idm_changed_after_step=false`
- `probe_level1_changed_after_step=true`

Faithful default is `include_idm_in_optimizer=False`. Flag kept for ablation. Unit tests: `test_default_optimizer_excludes_idm_head`, `test_include_idm_flag_puts_head_in_optimizer`.

Overfit / CPU tests use **Constant** schedule (scaled LR, no warmup-zero) so a 40-step sanity run can move. Full/smoke use Cosine.

### Files

```
src/hwm_faithful/training/
  config.py scheduler.py checkpoint.py dataset.py
  level1_trainer.py diagnostics.py cli.py
scripts/sbatch_hwm_faithful_m9_pipeline.sbatch
scripts/sbatch_hwm_faithful_l1_full.sbatch
tests/test_hwm_faithful_level1_trainer.py
```

Checkpoint keys: `encoder`, `predictor`, `idm`, `optimizer`, `scheduler`, `epoch`, `global_step`, `sample_step`, `config`, `seed`. Format `hwm_faithful_l1`. Resume supported. Independent of original `.ckpt` layout.

### Commands

```
python -m hwm_faithful.training.cli --mode env-smoke --output-dir checkpoints/hwm_faithful/l1_overfit

python -m hwm_faithful.training.cli --mode overfit \
  --data-path $PROBE/data.p --images-path $PROBE/images.npy \
  --output-dir checkpoints/hwm_faithful/l1_overfit --device cuda --no-resume

python -m hwm_faithful.training.cli --mode smoke \
  --data-path $PROBE/data.p --images-path $PROBE/images.npy \
  --output-dir checkpoints/hwm_faithful/l1_smoke --device cuda --no-resume --max-steps 300

# Full L1 (job 13111003)
python -m hwm_faithful.training.cli --mode train \
  --data-path $TRAIN/data.p --images-path $TRAIN/images.npy \
  --output-dir checkpoints/hwm_faithful/l1 --device cuda --require-25maps --num-workers 8 --prefetch-factor 4
```

PACE: `sbatch scripts/sbatch_hwm_faithful_m9_pipeline.sbatch` (job **13067808**). Full L1: `sbatch scripts/sbatch_hwm_faithful_l1_full.sbatch` → job **`13111003`**.

Account/partition reused from original eval: `-A gts-awu36-paid -q inferno -p gpu-v100 --gres=gpu:1`.

### CPU unit tests (2026-09-10)

`tests/test_hwm_faithful_level1_trainer.py` + M8 data tests: **17 passed**. Covers cosine step-0 LR=0, constant scaling, l1-only window count, two-step train, checkpoint save/load/resume, loader shapes.

### Overfit / GPU smoke / full training results

GPU pipeline job **13067808** finished in 11 min on `gpu-v100` (V100 16GB). Env gap **closed**. Full 25-map L1 was **not** launched.

**Env reset/step (GPU, EGL):** `ok=true`. Image `[3,98,98]`, proprio `[2]`, action accepted, reward `0.0` finite, next obs valid. One step only (`episode_run=false`). `xy` moved slightly. JSON: `checkpoints/hwm_faithful/l1_overfit/env_smoke.json`.

**Tiny real overfit (probe, B=4, 8 windows):** this job only ran **2** optimizer steps because the 2-batch loader finished before `max_steps=40`. The trainer now cycles when `max_steps` is set. Even those 2 steps: loss **69.51 → 54.47**, vicreg_sim 10.40→9.43, IDM 9.21→4.13, proprio 17.96→8.96, no NaN, encoder/predictor/IDM grads finite.

**Short GPU smoke (probe, B=128, 300 steps, Cosine):** loss **71.04 → 6.48** (logged step 290). vicreg_obs 37.1→4.75, vicreg_sim  (pred MSE) → **0.012**, IDM 7.36→0.71, proprio 26.6→1.02. Grad norm 1048→25. LR warmed from 0 then cosine. GPU reserved ~13.4 GB / 16 GB. Throughput ~0.6 s/step after warmup. Checkpoint: `checkpoints/hwm_faithful/l1_smoke/epoch=0_sample_step=38400.pt`.

**Resume:** loaded `latest.pt` (`epoch=0 step=299 sample_step=38400`), two more steps, loss 6.36 finite. Intra-epoch resume restarts the cosine `step` index (original-style); first resumed LR was 0.

**Diagnostics on the 300-step smoke ckpt** (probe batch, B=8):

| horizon | visual MSE | visual no-change | proprio MSE | proprio no-change |
| --- | --- | --- | --- | --- |
| 1 | 0.00055 | 0.000037 | **0.011** | 0.067 |
| 5 | 0.0041 | 0.00023 | **0.168** | 0.302 |
| 10 | 0.012 | 0.00022 | **0.539** | 0.817 |
| 14 | 0.021 | 0.00032 | **0.857** | 0.942 |

One-step mean visual 0.0088 vs no-change 0.00023 (maze pixels barely move; no-change is strong). Proprio beats no-change at every horizon. All finite.

**Representation (same batch):** feature std mean 0.0012, **93% of 29584 dims have std < 1e-3**, cov offdiag ~1.6e-9, feature norm mean 225, finite. After 300 steps VICReg has not yet spread the visual map; `std_t` in the train log is still ~0.99 (hinge not satisfied). This is a smoke, not a full 3-epoch run.

**Flat L1 MPPI (K=32, T=10, 2-step overfit weights):** initial cost 44.88 → optimized 43.12, finite actions, env step moved (`xy` changed, image ok).

**25-map GPU smoke (job `13109069`, V100 16GB, B=128, 4 workers, 500 steps):** COMPLETED 02:08:03, `SMOKE_PASS`. Loss **70.30 → 10.19** (step 490). vicreg_obs 37.10→4.55, IDM 7.55→4.58, proprio 25.65→1.05. LR warmed from 0. All finite. `images.npy` mtime still **2026-09-10 17:19:10**. Compute ~0.60–0.66 s/step; wall ~12 s/step (4-worker data starve).

**Diagnose (25-map smoke ckpt, B=8):** prediction `finite=true`. Proprio beats no-change at horizons 1/5/10/14. Visual no-change is still strong (maze pixels barely move). Feature std mean 0.0049; 62% of dims std < 1e-3 (VICReg not yet spread after 500 steps).

**Resume 10 steps:** loaded `latest.pt` (`epoch=0 step=499 sample_step=64000`). Intra-epoch resume restarts cosine `step` (original-style); first resumed LR=0. Loss **10.11** finite. Wrote `epoch=0_sample_step=65280.pt`.

**Loader bench (job `13109211`, V100, same mmap corpus):**

| workers | prefetch | s/batch (load-only) |
| --- | --- | --- |
| 4 | 2 | 12.12 |
| 4 | 4 | 13.92 |
| 8 | 2 | 6.45 |
| **8** | **4** | **5.86 (chosen)** |
| 10 | 2 / 4 | 6.09 / 6.28 |
| 12 | 2 / 4 | 6.23 / 6.91 |

After warmup with 8/4 + `pin_memory` + `persistent_workers` + fork: `data_time ≈ 0.001s`, compute ≈ **0.60s**, GPU util **100%**. Mean data_time 3.55s includes first-batch ~66s + NFS stalls.

**Chosen full-L1 infra (superseded 2026-09-13):** see salvage subsection. Job **`13111003`** used NFS mmap on V100 and stalled at ~11 s/step.

**Full L1 job `13111003`:** canceled 2026-09-12 after 14h29m at epoch 0 step ~4800. **No `.pt` was written** (first save was end of epoch 1). Replacement starts from step 0 with the same scientific config.

### Salvage / node-local relaunch (2026-09-12 → 2026-09-13)

`13111003` read `images.npy` from PACE scratch NFS. After ~14h it was at step ~4800/120824 (~11 s/step) and would miss the 3-day limit. The trainer did not write a mid-epoch checkpoint, so optimizer/scheduler state could not be resumed.

**Checkpoint:** none. `checkpoints/hwm_faithful/l1/CHECKPOINT_REPORT_13111003.json`. Metrics archived as `metrics_job13111003.jsonl`. Replacement is a fresh seed-246 run (same science).

**Node-local staging:** copy `data.p` + `images.npy` to `$TMPDIR/maze2d_large_diverse_25maps` (L40S `/tmp` is 56T local XFS; V100 `/tmp` is 1.7T local XFS). Source files are not modified. Checkpoints stay on persistent scratch.

**GPU candidates**

| Option | Availability | CPUs/GPU | Local `/tmp` | Notes |
| --- | --- | --- | --- | --- |
| L4 | **no partition** | — | — | not on Inferno |
| L40S | idle nodes; 4:1 CPU:GPU | 4 | 56T, yes | benched |
| V100 | idle nodes; 12:1 | 12 | 1.7T, yes | benched |
| A100 | 0 idle at decision; probe only | 4 used for probe | 1.7T, yes | not immediately available |

**Local-copy benches (250 steps, B=128 FP32, seed 246):**

| Job | GPU | CPUs | workers / prefetch | copy | wall/step (incl. step0) | steady compute | data_time | stalls>2s | VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **13126031** | **L40S** | 4 | **3 / 4** | 1452s | 4.06s | **0.38s** | 0.000s | 0 | 11.3 GB |
| 13126032 | V100 | 12 | 8 / 4 | 1360s | 4.12s | 0.77s | 0.000s | 0 | 13.4 GB |

Local copies: shape `(4540859,98,98,3)` uint8, 7/7 sample frames exact vs source, `data.p` size match.

**Winner:** L40S + 4 CPUs + 3 workers + prefetch 4 + `pin_memory` + `persistent_workers` + fork + node-local `/tmp`. Steady wall ≈ **0.38 s/step** (step 0 is ~177s once). Vs old ~11 s/step: **~29×**.

**Resume:** no 13111003 weights to restore. Mid-epoch resume now skips `step <= checkpoint.global_step` so LR does not restart at 0. Crash snapshots every 2000 steps (same payload; science unchanged).

**Replacement full L1:** job **`13156658`**. PACE remapped the L40S request onto **V100** (`atl1-1-01-003-34-0`) with the same local-staging script (4 CPUs / 3 workers; L40S 4:1 cap). **COMPLETED** (see post-training eval subsection). Level 2 not started.

### Full L1 job `13156658` + M9 post-training eval (2026-09-14)

Eval-only. Did not retrain, did not start L2, did not modify checkpoints, `images.npy`, `data.p`, `src/hwm_director/`, or scientific config. Harness: `scripts/eval_hwm_faithful_l1_m9.py`. Artifacts: `artifacts/hwm_faithful/l1_eval/`.

#### Job completion

| | |
| --- | --- |
| Slurm | **COMPLETED** `ExitCode 0:0` |
| Wall | **21:10:57** (2026-09-13 13:16:47 → 2026-09-14 10:27:44) |
| Node / GPU | `atl1-1-01-003-34-0`, Tesla **V100-PCIE-16GB** |
| `.err` | empty |
| Staging | node-local `/tmp` copy 4371s; 7/7 frame checks exact vs source |
| Passes | `epoch 0/1/2/3 done`, each `n_batches=30206` |
| Optimizer steps | **120,824** (`global_step=120823`, last logged step 120800) |
| `sample_step` | **15,465,472** = 120824 × 128 |
| Shutdown | training log printed `DONE`; no traceback / NaN abort |

Science config in `checkpoints/hwm_faithful/l1/config.json` unchanged: B=128, FP32, Adam, cosine+warmup, 4 passes, seed 246, no AMP, no compile, IDM excluded, VICRegObs+IDM+PredictionProprio.

#### Checkpoint integrity

Final: `checkpoints/hwm_faithful/l1/latest.pt` hardlinked to `epoch=3_sample_step=15465472.pt` (inode shared). Format `hwm_faithful_l1`. Loaded OK on the eval GPU.

Present: encoder, `f_L` (predictor), IDM, optimizer (1 Adam group, IDM excluded), scheduler (cosine, `last_lr≈0.002668`), `epoch=3`, `global_step=120823`, `sample_step=15465472`, `config`, `seed=246`, `extra` (empty dict; Python/NumPy/CUDA RNG not stored). Params: encoder **33296**, predictor **20370**, IDM **35490**. IDM weights **equal seed-246 init**.

Also on disk: `config.json`, `metrics.jsonl` (1209 rows), `train_summary.json`, `dead_yaml_fields.json`, epoch-end `epoch=1_sample_step=7732736.pt` / `epoch=2_sample_step=11599104.pt` / `epoch=3_...`, plus 2000-step crash snapshots (64 `.pt` total).

#### Training curves (`metrics.jsonl`, `log_every=100`, 0 NaN/Inf)

| | initial (step 0) | final (step 120800) | min |
| --- | --- | --- | --- |
| total loss | 70.30 | **7.95** | **7.67** (epoch 2, step 88300) |
| VICRegObs | 37.10 | 4.26 | 4.13 |
| vicreg_sim | 10.92 | 0.0138 | 0.0119 |
| IDM (coeff) | 7.55 | 2.83 | 2.69 |
| idm_action | 1.57 | 0.589 | 0.559 |
| PredictionProprio | 25.65 | 0.858 | 0.682 |

Per-epoch mean / last logged total loss: **9.04 / 8.14** (ep0), **8.26 / 8.26** (ep1), **8.17 / 8.04** (ep2), **8.14 / 7.95** (ep3). Step 0→100: 70.30→28.34 (expected first drop). Epoch-boundary deltas +0.09 / −0.04 / +0.13. No exploding loss, no epoch resets.

**LR:** 0 at step 0; warmup ~done by step **9000**; peak **0.00881645** at step **9100** (= `base_lr * 128/256`); cosine floor **~8.82e-6** at end of epoch 2; epoch 3 wrap to **0.00266** (cosine period is `3*30206`, not 4; matches original). Logged compute ~0.78 s/step after local staging.

**IDM:** head frozen (final weights = init). Encoder still got IDM grads (`grad_norm_idm` large at the end because the frozen head is included in the logged IDM module grad). IDM loss **7.55→2.83** anyway. Eval IDM coeff loss 2.94, action MSE **0.611** (256 windows). Objective behaved as intended; optimizer behavior not changed.

#### Representation (256 held-out 25-map windows)

Vs 300-step smoke (mean std ~0.0012, ~93% dims <1e-3):

| | full L1 | 300-step smoke |
| --- | --- | --- |
| feature std mean | **1.023** | 0.0012 |
| median | **1.015** | — |
| min / max std | 0.831 / 1.493 | — |
| frac std <1e-3 | **0.0** | ~0.93 |
| frac std <1e-4 | **0.0** | — |
| per-channel std | ~1.12–1.18 (all 16) | collapsed-ish |
| feature norm mean±std | 235.6 ± 3.73 | ~225 |
| finite | true | true |

Full training **materially un-collapsed** the visual map. Not declared healthy from one metric alone; std/channel spread + finite norms + VICReg `std` term ~0.004 support a usable representation.

#### One-step / recursive `f_L` (same 256 windows)

Diagnostic `one_step_*` is **mean recursive MSE over t=1..14 vs encoded t**, not teacher-forced 1-step. Horizon table is the per-k recursive error vs copy-from-t0.

| | model MSE | no-change MSE | improve (nc/model) |
| --- | --- | --- | --- |
| visual, mean t=1..14 | 0.01382 | 0.01161 | **0.84** (worse) |
| proprio, mean t=1..14 | 0.354 | 0.933 | **2.64** |

| h | visual MSE | visual nc | vis improve | proprio MSE | proprio nc | prop improve |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.00490 | 0.00476 | 0.97 | 0.0808 | 0.153 | **1.89** |
| 3 | 0.0104 | 0.00960 | 0.92 | 0.236 | 0.498 | **2.11** |
| 5 | 0.0129 | 0.0113 | 0.88 | 0.313 | 0.761 | **2.43** |
| 10 | 0.0164 | 0.0134 | 0.82 | 0.434 | 1.203 | **2.78** |
| 14 | 0.0177 | 0.0139 | 0.78 | 0.507 | 1.478 | **2.91** |

All finite. Proprio **beats no-change at every horizon** and stays usable to h=14. Visual is slightly **worse** than copy (maze pixels barely move; L1 trains VICReg sim, not PredictionObs). `vicreg_sim` 10.92→0.014 so the training visual term is small, but action-conditioned visual deltas are not better than persistence. Recursive visual error grows smoothly (no blow-up).

#### `pi_L` closed-loop (eval job `13191551`, 4m30s, V100)

32 medium stored trials, 17 maps, MPPI `K=500` `T=10` `λ=0.0025` `noise_sigma=5` variance, visual-only cost, one refinement, `no_grad`, `step_raw` (already unnormalized). 10 env steps.

| | |
| --- | --- |
| failures / NaN | **0 / 0** |
| mean initial xy distance | 4.220 |
| mean final xy distance | 4.232 |
| mean reduction | **−0.011** |
| improvement fraction | **0.438** (14/32) |
| success (`d<0.5`) | **0.0** |
| planner cost reduced | 0.469 |
| start–end displacement | mean **0.087** (max 0.158) |

Qualitative: 8 xy plots under `artifacts/hwm_faithful/l1_eval/traj_trial_*.png`. Agent stays in a tiny blob at the start; “improved” trials are ~0.06 noise. MPPI predicted visual cost is essentially flat, consistent with visual `f_L` ≲ no-change.

This is **not** hierarchical HWM success (L2 is untrained). It **does** answer “can trained `pi_L`+`f_L` produce locally useful movement toward a visual target?”: **no**.

#### Tests

Login-node `PYTHONPATH=src python -m pytest -q tests/test_hwm_faithful_*.py --ignore=tests/test_hwm_faithful_env.py`: **20 passed**, no failures observed, then stalled on NFS I/O in probe/parity (~40 min; killed). Env tests skipped (login lacks OSMesa/`gymnasium_robotics`). A second CPU subset (no probe/parity) reached **20 passed** with no `F` while still running. **Full current suite did not finish on the login node.** This is an additional incomplete criterion, not the primary blocker.

#### M9 completion criteria

| # | Criterion | Result |
| --- | --- | --- |
| 1 | job completed intended training | **pass** (120824 steps, 4 passes) |
| 2 | final checkpoint loads | **pass** |
| 3 | losses finite | **pass** |
| 4 | representation not obviously degenerate | **pass** (std ~1.02, 0% dead dims) |
| 5 | `f_L` beats no-change meaningfully | **partial** (proprio yes; visual no) |
| 6 | recursive rollout usable over L1 horizon | **partial** (proprio yes; visual ≲ copy, no explosion) |
| 7 | `pi_L` locally useful closed-loop | **fail** |
| 8 | faithful tests pass | **incomplete** on login node |
| 9 | no scientific config drift | **pass** |

**Verdict: M9 = BLOCKED.** Do not start M10 / Level-2 until this closed-loop `pi_L` result is reviewed. Training itself finished faithfully; the blocker is evaluation criteria 7 (and 5/6 visual).

### M9 blocker diagnosis (original vs ours, job `13197713`)

Diagnosis only. No retrain, no L2. Adapter copies released L1 into the faithful stack and runs the same M9 harness. Artifacts: `artifacts/hwm_faithful/l1_parity/`. Tests: `tests/test_hwm_faithful_l1_parity_adapter.py` (**4 passed**).

**Released checkpoints (traced, not guessed):**

| Role | Path |
| --- | --- |
| Official eval (hier. medium/hard) | `pldm/pretrained/load_from_l1248-seed248_epoch=5_sample_step=10789632.ckpt` |
| Eval config | `pldm/configs/diverse_maze/icml/large_diverse_25maps_l2.yaml` (`eval_l1: false`, `eval_l2: true`, `disable_planning: true`) |
| Dedicated L1 | `pldm/pretrained/3-9-1-seed248_epoch=3_sample_step=15465472.ckpt` (YAML `load_checkpoint_path` when training L2) |

L1 tensors in the eval L2 ckpt (**28/28 equal** to the dedicated L1; L1 was frozen). Adapter copy into our modules: encoder/predictor max-abs **0**. Shapes match (visual 16, fused 18, residual `h+δ`).

#### Target construction (original vs our M9 harness)

| Item | Original hierarchical L1 | Original flat L1 | Our M9 harness | Match |
| --- | --- | --- | --- | --- |
| Target image | L2 `pred_obs[1]` (macro subgoal) | rendered goal | rendered goal | vs flat **yes**; vs hier **no** |
| Target proprio | n/a (already L1 visual) | `get_target_proprio` = **zeros** | `encode_goal` zeros | vs flat **yes** |
| Encoder | frozen L1 | same L1 backbone | same encoder as `h0` | yes |
| Cost channels | `obs_component` 16ch | same | visual 16ch | yes |
| Cost time | sum predicted steps, exclude `h0` | same | `obs_traj[1:]`, `sum_all_diffs` | yes |
| Horizon | `l2_step_skip=10` | medium `max_plan_length=200`, `n_steps=500` | **T=10, 10 env steps** | vs hier T **yes**; vs flat length **no** |

This is **not** a bug in visual-cost math vs flat L1. It **is** the wrong target for hierarchical `pi_L` (original L1 chases an L2 subgoal ~10 primitives away, not the maze goal at ~4 units).

#### MPPI (YAML `h_d4rl_planning.level1` vs ours)

| Item | Original executed | Ours | Match |
| --- | --- | --- | --- |
| K | 500 | 500 | yes |
| `noise_sigma` | diag variance **5** (std √5) | variance 5 | yes |
| `lambda_` | 0.0025 | 0.0025 | yes |
| bounds | Euclidean rescale `[0,1]` | same | yes |
| refine | one `command()`, no shift | same | yes |
| unnormalize | `a*std+mean` after bound | same | yes |

Dataclass defaults (`lambda_=0.005`, `sum_all_diffs=false`) are **not** the YAML path. We use YAML.

#### Planner eval (same script; 32 medium trials, T=10, K=500)

**Caveat:** `from_stored_trial` starts were **not identical** across original-harness / ours-harness / native (env reset / gym-register side effects). Displacement scale is still comparable.

| | Original L1 in our harness | Our trained L1 | Native original MPPIPlanner (8 trials) |
| --- | --- | --- | --- |
| mean d0 → d1 | 4.351 → 4.350 | 4.111 → 4.109 | 3.766 → 3.617 |
| mean reduction | **0.001** | **0.002** | 0.149 (small N) |
| improved | 0.625 | 0.469 | 0.75 |
| success d<0.5 | 0.031 | 0.062 | 0.125 |
| mean / max displacement | **0.337 / 0.83** | **0.076 / 0.14** | 0.318 / 0.77 |
| cost reduced | 0.781 | 0.594 | — |
| NaN/fail | 0 | 0 | 0 |

Released L1 **also does not** close 4-unit goals in 10 steps. It **does** move more than ours (~4× displacement). Native original motion scale matches original-in-our-harness (~0.32), so the adapter/MPPI loop is not dead; native's extra mean reduction is a different 8-start sample (including a trial already at d0=0.11).

#### Offline prediction (same 256 25-map windows)

| | Original L1 | Ours |
| --- | --- | --- |
| visual h=1 MSE (nc) | **0.574 (0.863)** improve **1.50** | 0.0049 (0.0048) **0.97** |
| visual h=14 | **0.697 (1.486)** **2.13** | 0.0187 (0.0145) **0.78** |
| proprio h=1 | **0.016 (0.096)** **6.16** | 0.080 (0.143) **1.78** |
| proprio h=14 | **0.065 (1.672)** **25.6** | 0.590 (1.735) **2.94** |
| feature std mean | 1.091 | 1.018 |

Original **beats no-change on visual**. Ours does not. Absolute original visual MSE is larger because consecutive latents actually move (pairwise latent MSE ~1.4 vs ours ~0.01). Ours is temporally too smooth: copy-the-last-frame is a better visual predictor than `f_L`.

#### Cost / action ranking (10 states × 256 sequences; first-action xy progress)

Desired: **negative** Spearman(cost, progress) if lower visual cost ⇒ more xy progress.

| | Original | Ours |
| --- | --- | --- |
| Spearman (pooled) | **+0.35** (wrong sign) | **+0.18** (wrong sign) |
| frac top-10% cost improve | 0.51 | 0.40 |
| mean progress best10 / worst10 | 0.078 / **0.168** | −0.33 / −0.46 |

Neither visual cost ranks first-actions by xy progress. Original still injects more motion.

#### Latent vs xy (256 pairs)

Spearman xy vs latent MSE: original **0.23**, ours **0.36**. Ours is slightly more monotonic in this metric, but the scale of latent change is tiny (smooth encoder), which is why visual no-change wins.

#### Failure classification

**C — expected L1 behavior / metric misinterpretation**, with a documented visual-`f_L` gap.

Not A: released L1 through our harness does not produce useful distance reduction to the maze goal either.  
Not B as the main story: native original MPPIPlanner motion scale matches the adapter (~0.32 m); the harness is not a no-op. Starts were not pinned, so native vs adapter reduction is not a matched A/B test.  
Not D as written: original ranking vs xy is also weak/wrong-sign. Original *is* a better visual predictor vs no-change and moves more.

**Recommended next action (one):** Pin deterministic starts and re-evaluate both L1s on **nearby visual targets** (Δxy ≲ 1, T=10), i.e. the job hierarchical `pi_L` actually has. Do **not** retrain until that local-control number exists. If original then succeeds and ours fails, the class becomes A/D and we trace seed-248 vs 246 / VICReg temporal scale. If both fail, keep C and only then consider M10 under the original hierarchical protocol.

That local-control eval is now done (job **`13198517`**, below). Class is **A**.

**M9 remains BLOCKED. M10 not started.**

### M9 paired local-control (job `13198517`)

Pinned starts, nearby visual targets, same MPPI (T=10, K=500, variance 5, λ=0.0025). 32 trials × 4 distances. **128/128 pairs matched** (start mismatch = 0). Artifacts: `artifacts/hwm_faithful/l1_local_control/`. Tests: `tests/test_hwm_faithful_l1_local_control.py` (**4 passed**).

**Trial construction:** Official medium stored starts (`starts_targets_9_12.pt`). Target = start + D·unit vector, D ∈ {0.25, 0.5, 0.75, 1.0} m, open `O` cell, 4-connected reachable within 3 blocks. Goal image via `NormEvalWrapper.get_target_obs` (official render + normalize). Unique gym ids; `set_state`/`set_target` re-pin before each model.

| Bucket | Model | N | d0 → d1 | mean / median red. | improved | reach d<0.25 | mean / max disp | cost↓ | fail/NaN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.25 | orig | 32 | 0.250 → 0.141 | **0.109 / 0.148** | 0.875 | 0.875 | 0.235 / 0.406 | 0.969 | 0 |
| 0.25 | ours | 32 | 0.250 → 0.259 | **−0.009 / −0.008** | 0.500 | 0.500 | 0.110 / 0.260 | 0.688 | 0 |
| 0.50 | orig | 32 | 0.500 → 0.110 | **0.390 / 0.406** | 1.000 | 0.938 | 0.439 / 0.683 | 0.938 | 0 |
| 0.50 | ours | 32 | 0.500 → 0.486 | **0.014 / 0.005** | 0.531 | 0.000 | 0.120 / 0.242 | 0.688 | 0 |
| 0.75 | orig | 32 | 0.750 → 0.246 | **0.504 / 0.550** | 0.969 | 0.812 | 0.560 / 0.676 | 1.000 | 0 |
| 0.75 | ours | 32 | 0.750 → 0.742 | **0.008 / 0.009** | 0.531 | 0.000 | 0.101 / 0.221 | 0.625 | 0 |
| 1.00 | orig | 32 | 1.000 → 0.397 | **0.603 / 0.640** | 1.000 | 0.000 | 0.630 / 0.718 | 1.000 | 0 |
| 1.00 | ours | 32 | 1.000 → 1.007 | **−0.007 / −0.003** | 0.469 | 0.000 | 0.079 / 0.180 | 0.562 | 0 |

**Aggregates (128 trials):** original d 0.625→0.224, red. **0.401**, improved 0.961, reach 0.656, disp 0.466. Ours d 0.625→0.623, red. **0.002**, improved 0.508, reach 0.125, disp 0.102.

**Paired (same trials):** orig better reduction on **95.3%** of trials; mean Δred. **+0.400**; mean Δdisp **+0.364**. 0.25 m ours “reach 50%” is start-at-threshold jitter, not control.

**Trajectories:** original walks toward the rendered local target (~0.4–0.6 m in 10 steps). Ours jitters in place (~0.1 m). At 1.0 m original does not finish inside 0.25 m (horizon too short) but still closes ~0.60 m; ours does not close at all.

**Reclassification:** **A — training reproduction failure**, mechanism **over-smooth visual `f_L` / cost geometry (D-adjacent)**. Prior class C was right about the *final-goal* M9 test being the wrong protocol; it is not the story for local control. Harness is not B: original through this pinned harness succeeds.

**Next action (one):** Do **not** start L2. Trace why our visual latents are temporally over-smooth (seed 246 vs original 248, VICReg, residual predictor) before any retrain.

**M9 remains BLOCKED. M10 not ready.**

### M9 paired latent diagnostics (job `13200647`)

16 matched local-control trials (IDs 5,9,26,29,38,42,57,59,70,86,88,90,97,102,107,124; 4 per distance bucket) where original progresses and ours does not. Same pin protocol. Shared K=500 bound actions (`U=0`, variance 5). **16/16 start-matched.** Artifacts: `artifacts/hwm_faithful/l1_latent_diag/`. Tests: `tests/test_hwm_faithful_l1_latent_diag.py` (**6 passed**).

| Quantity (mean over 16) | Original | Ours | ours/orig |
| --- | --- | --- | --- |
| closed-loop xy reduction (m) | **+0.467** | **−0.097** | — |
| encoder consec visual L2 on **same orig frames** | 95.2 | 8.36 | **0.088** |
| pin-time \|\|z*−z_t\|\| visual L2 | 114.3 | 19.1 | **0.167** |
| one-step fused residual L2 | 43.6 | 9.78 | **0.224** |
| one-step **visual** residual L2 | 42.1 | 1.05 | **0.025** |
| action-spread RMS | 0.0206 | 0.00307 | **0.149** |
| MPPI cost CV | 0.107 | 0.015 | — |
| MPPI cost range (best–worst) | ~1.8 | **~0.013** | — |
| Spearman(cost, first-action xy progress) | **−0.53** | **+0.05** | — |
| frac predicted latent goal-improve | 0.21 | **0.00** | — |

Ours residuals are **not** identically zero (`frac ||δ||<1e-4 = 0`). They are small and almost action-invariant. Cost geometry is nearly flat as a consequence.

**Classification: mixed E+F.** Signal first collapses in the **encoder** (11× smaller consecutive Δz on identical moving frames). **f_L** is then under-sensitive (visual residual 40× smaller). G-style flat costs are downstream, not an independent MPPI bug.

**Next action (one):** Trace VICReg / representation scale (sim loss, std target) that collapses consecutive visual L2 vs original seed-248. Do not retrain until that term is identified. Do not start L2.

**M9 remains BLOCKED. M10 not ready.**

### M9 VICReg / representation-scale (job `13206391`)

Same-batch original `VICRegObjective(pred_attr='obs')` vs ours `vicreg_obs`. Seed-248 tensor init. Short matched train only after forward/grad parity. Artifacts: `artifacts/hwm_faithful/l1_vicreg_scale/`. Tests: `tests/test_hwm_faithful_vicreg_parity.py` (**7 passed**). **No full retrain. No MPPI change. No L2.**

**VICReg execution (original):** visual `obs_component` only (16ch, not fused 18). `sim` = MSE(`gt[1:]`, `pred[1:]`), no detach, coeff 1. `std`/`cov` on flattened **t=0** encodings, center over batch, `var(unbiased=True)+1e-4`, hinge margin 1, `adjust_cov` off-diag `/D/(D-1)`. `std_t` on `flat[1:].permute(1,0,2)` across time, coeff 2.9199. `sim_t`/`cov_t` coeff 0 (short-circuit zeros). Projector Identity (still `.cuda()`). No std/cov on predictions.

| Check | Result |
| --- | --- |
| Synthetic VICReg subterms | **bitwise equal** (sim/std/cov/std_t/total) |
| Seed-248 encoder affine | **exact 0** (9/9 Conv/GN) |
| Seed-248 `f_L` affine, direct | **mismatch** first Conv2d, max abs 0.148 |
| Seed-248 `f_L` after `torch.randn(3,98,98)` | **exact 0** |
| Copied-weight forward | visual max abs 1.07e-6 |
| Copied-weight VICReg | **exact** (orig einsum vs ours Gram) |
| VICReg-only grads | encoder cos **1.000**, max abs 3.5e-5; predictor cos **1.000** |
| Seed 246 vs 248 init consec L2 | 1.86 vs 2.23 (**not** 11×) |

Independent seed-248 short run (same batches, Adam, B=8, constant LR = YAML×B/256): original consec L2 2.07→**149** by step 1000; ours 2.07→**19** (1.6 at step 500). Copied-weight short run: **both** grow (149 vs 127 at 1000). Seed 246 is not the 11× story.

**Classification: B** — `MeNet6._build_proprio_encoder` consumes `torch.randn(input_dim)` after encoder init and before `ConvPredictor`. Ours builds `Level1Predictor` immediately, so `f_L` lands on a different RNG stream. VICReg math is not A. Encoder init is not the mismatch. Optimizer/LR is not D (copied weights grow). Dataset-before-model RNG in original `train.py` remains a residual E risk for the *released* 248 ckpt, not this isolated 248 pair.

**Next action (one):** After `Level1Encoder` construction, consume `torch.randn(3, 98, 98)` before `Level1Predictor` (match MeNet6 proprio-shape probe). Re-run this diagnostic. Do **not** full-retrain. Do **not** start L2.

**M9 remains BLOCKED. M10 not started.**

### M9 f_L RNG init fix (job `13206546`)

**Root cause (confirmed):** `MeNet6._build_proprio_encoder` (`pldm/models/encoders/encoders.py` ~236–237) runs `torch.randn(input_dim).unsqueeze(0)` with `input_dim=[3,98,98]` after conv layers and before `ConvPredictor`. That draw advances the RNG that initializes `f_L`.

**Fix:** `consume_menet6_proprio_shape_probe` in `src/hwm_faithful/models/level1_encoder.py`, called at the end of `Level1Encoder.__init__` after `VisualEncoder` and before `ProprioExpander` / `Level1Predictor`. Same CPU float32 `torch.randn([3, 98, 98]).unsqueeze(0)` plus dummy visual forward. No architecture change.

**Regression:** `tests/test_hwm_faithful_l1_init_rng.py` — seed 248 and 246, encoder and `f_L` max abs **0**. Extra randn after encoder **breaks** `f_L` (negative control). **10 passed** with VICReg table tests.

**Corrected independent seed-248 short run** (same harness as `13206391`; artifacts `artifacts/hwm_faithful/l1_vicreg_scale_rngfix/`):

| step | orig Δz | ours Δz (before fix) | ours Δz (after) | orig spread | ours spread after |
| --- | --- | --- | --- | --- | --- |
| 0 | 2.07 | 2.07 | 2.07 | 0.162 | 0.162 |
| 100 | 0.65 | 0.44 | 0.65 | 0.034 | 0.034 |
| 500 | 107 | **1.61** | **58.6** | 0.012 | 0.024 |
| 1000 | 149 | **19.3** | **127** | 0.095 | 0.101 |

`pred_L2` at independent step 0 is now **0** (was 7.41). Action-spread no longer collapses. Visual residual at 1000: 21.2 vs 17.8 (was 5.6). Copied-weight and independent curves are **identical**. Remaining orig/ours gap after step 100 is batched-encode vs original Python timestep loop (float drift), not the init collapse. Local-control on a 1000-step ckpt vs released 120k L1 is **not meaningful**; skipped.

**Full retrain is now justified** at YAML seed **246** with this init (the previous 120k run lacked the probe). Residual risk: original `train.py` still iterates DatasetFactory/normalizer **before** HJEPA, so released seed-248 weights will not match our model-first init even after this fix.

### M9 corrected full retrain (job `13207553`) + validation (`13258144`)

**Causal bug:** missing MeNet6 `torch.randn([3,98,98])` probe between encoder and `f_L` init. That was the training-reproduction failure. It is now in `Level1Encoder.__init__`.

**Train job `13207553`:** COMPLETED `0:0`, wall **20:27:17**, node `atl1-1-02-007-34-0`, Tesla V100-PCIE-16GB (PACE remapped the `gpu-l40s` request). Node-local stage `/tmp/maze2d_large_diverse_25maps` (`copy_sec=1499`, `local_copy_validate.json` ok). Seed-246 encoder/`f_L` init exact vs original before train. **No resume** from collapsed `l1/`. 4 epoch passes `n_batches=30206`. Final `epoch=3`, `global_step=120823`, `sample_step=15465472`. Checkpoint `checkpoints/hwm_faithful/l1_rngfix/latest.pt` loads (`hwm_faithful_l1`, encoder/predictor/idm/optimizer/scheduler, finite weights). IDM still equals seed-246 init (excluded from Adam). No NaN losses. Source `images.npy`/`data.p` mtimes unchanged.

**Curves (log_every=100) vs collapsed `13156658`:**

| | Corrected `13207553` | Collapsed `13156658` |
| --- | --- | --- |
| total loss init → final (min) | 76.53 → **5.92** (5.54) | 70.30 → 7.95 (7.67) |
| VICReg obs init → final | 38.88 → **1.63** | 37.10 → 4.26 |
| VICReg sim final | **0.956** | **0.014** (over-smooth) |
| IDM init → final | 6.15 → 3.93 | 7.55 → 2.83 |
| proprio init → final | 31.50 → 0.357 | 25.65 → 0.858 |
| LR | step 0 = 0, cosine max 0.008816, final 0.00266 | same schedule |

No loss discontinuities after warmup. Collapsed run drove `vicreg_sim` ≈ 0 (copy-the-last-frame). Corrected run keeps a real visual prediction residual.

**Local-control `13258144`** — same pinned protocol as `13198517` (128 trials, D∈{0.25,0.5,0.75,1.0}, T=10, K=500, variance=5, λ=0.0025, visual 16ch, h0 excluded, one refinement, re-pin, unique gym ids). Models: released original L1 vs **corrected** `l1_rngfix`. Artifacts: `artifacts/hwm_faithful/l1_local_control_rngfix/`. Failures/NaNs: **0**.

| Bucket | N | orig d0→d1 | orig red / med / impr / reach<0.25 / disp / cost↓ | ours d0→d1 | ours red / med / impr / reach<0.25 / disp / cost↓ |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 32 | 0.250→0.141 | 0.109 / 0.148 / 0.875 / 0.875 / 0.235 / 0.969 | 0.250→0.266 | **−0.016** / −0.003 / 0.469 / 0.469 / 0.278 / 0.656 |
| 0.50 | 32 | 0.500→0.110 | 0.390 / 0.406 / 1.00 / 0.938 / 0.439 / 0.938 | 0.500→0.368 | **0.132** / 0.198 / 0.719 / 0.406 / 0.378 / 0.719 |
| 0.75 | 32 | 0.750→0.246 | 0.504 / 0.550 / 0.969 / 0.812 / 0.560 / 1.00 | 0.750→0.512 | **0.238** / 0.312 / 0.781 / 0.156 / 0.442 / 0.844 |
| 1.00 | 32 | 1.000→0.397 | 0.603 / 0.640 / 1.00 / 0.00 / 0.630 / 1.00 | 1.000→0.859 | **0.141** / 0.224 / 0.656 / 0.00 / 0.387 / 0.906 |

| Aggregate n=128 | Original | Corrected ours | Old broken |
| --- | --- | --- | --- |
| mean reduction (m) | **0.401** | **0.124** | 0.002 |
| mean displacement (m) | **0.466** | **0.371** | 0.102 |
| improved fraction | 0.961 | 0.656 | 0.508 |
| reach <0.25 m | 0.656 | 0.258 | 0.125 |
| planner cost reduced | 0.977 | 0.781 | 0.641 |

**Latent diag** — same 16 trials as `13200647` (IDs 5,9,26,29,38,42,57,59,70,86,88,90,97,102,107,124). 16/16 start-matched. Artifacts: `artifacts/hwm_faithful/l1_latent_diag_rngfix/`.

| Quantity (mean over 16) | Original | Corrected | Old broken |
| --- | --- | --- | --- |
| encoder consec visual L2 (same orig frames) | 95.2 | **203** | 8.36 |
| goal separation \|\|z*−z_t\|\| | 114.3 | **224** | 19.1 |
| visual residual L2 | 42.1 | **138** | 1.05 |
| action-spread RMS | 0.0206 | **0.0240** | 0.00307 |
| MPPI cost CV | 0.107 | 0.0065 | 0.015 |
| MPPI cost range | ~1.71 | **0.305** | ~0.013 |
| Spearman(cost, xy progress) | −0.53 | **−0.28** | +0.05 |
| frac predicted latent goal-improve | 0.21 | 0.81 | 0.00 |
| closed-loop xy reduction on this hard subset | +0.467 | **+0.161** | −0.097 |

Encoder under-smooth / `f_L` under-sensitivity (**E+F**) is **gone**. Action-spread matches original. Residual scale is now *larger* than original (~3×). Cost range recovered from ~0.013 → 0.305 (still below ~1.7). Spearman has the correct negative sign. Auto-letter **G** still fires because relative cost CV is low (absolute costs are larger).

**Offline visual dynamics** (16 batches × 16 windows, same harness as M9 eval). Artifacts: `artifacts/hwm_faithful/l1_eval_rngfix/`. Finite: yes.

| h | corrected vis MSE / no-change / improve | original improve (parity) | old broken improve |
| --- | --- | --- | --- |
| 1 | 0.914 / 1.706 / **1.87×** | 1.50× | 0.97× |
| 3 | 0.946 / 1.796 / **1.90×** | 1.70× | 0.92× |
| 5 | 0.952 / 1.832 / **1.92×** | 2.12× | 0.88× |
| 10 | 0.988 / 1.842 / **1.86×** | 2.38× | 0.82× |
| 14 | 1.000 / 1.885 / **1.88×** | 2.13× | 0.78× |

Corrected `f_L` **beats no-change visually**. Old broken did not.

**M9 classification: MOSTLY RESOLVED (B).** Collapse mechanism repaired. Local control is useful at 0.5–1.0 m and still weak at 0.25 m (~31% of original mean reduction). Do **not** retrain: this is not the old failure. Hierarchical eval on this frozen L1 may inherit the remaining nearby-target gap (released L1 is seed 248; ours is seed 246 with model-first RNG). **M10 close is below.**

**Eval job `13258144`:** COMPLETED, 9:27, V100 `atl1-1-02-005-27-0`. Focused tests: RNG init + local-control + latent + trainer **20 passed**.

### M10 Level-2 training (2026-09-16)

Frozen L1: `checkpoints/hwm_faithful/l1_rngfix/latest.pt` (`hwm_faithful_l1`, seed 246, epoch 3, global_step 120823, sample_step 15465472). L1 is not retrained, not unfrozen, and is excluded from the L2 Adam optimizer (original `OptimizerFactory` still lists frozen L1 params; they do not update either way).

**Executed L2 science (original YAML + `pldm/train.py` SHA `e197375` vs ours):**

| Field | Original | Ours |
| --- | --- | --- |
| Frozen L1 | `freeze_l1=true`, `requires_grad=False`, no `eval()` | same + L1 absent from optimizer |
| Window | 61 states; subsample 0,10,…,60 → 7 L1 states / 6 transitions | same skip-10 mmap load |
| Chunks | `[0:10]…[50:60]`, flatten C-order 20D | same |
| Posterior | 20→32 ReLU→32 ReLU→16; LN(mu); softplus+0.05; `z=mu` | 2,272 params |
| Action encoder | 8→64 ReLU→8 → `[B,8,43,43]` | 1,096 params |
| `f_H` conv | 26→32 k5 p2 GN4 ReLU ×4, 32→18 k5 p2, residual | 112,402 conv; `f_H` 113,498 |
| Objectives | PredictionObs + PredictionProprio only | coeff 2.416154262252218 each |
| VICReg / IDM / KL | not in `objectives_l2.objectives` | absent |
| Seed / batch | 246 / 128 | same |
| Epochs | YAML 5; `range(epoch, epochs+1)` → 6 passes | same |
| Valid windows | 44,959 × 40 = 1,798,360 | 1,798,360 |
| Batches/epoch | 1,798,360 // 128 = 14,049 (`drop_last`) | 14,049 |
| Total steps | 6 × 14,049 = 84,294 | 84,294 |
| Optimizer | Adam wd=1e-6; base_lr 0.017632900482959527 × B/256 | peak 0.008816450241479763 |
| Warmup / cosine | `int(0.10*5*14049)=7024`; step 0 LR=0 | same |
| AMP / clip | none | none |
| `compile_model` | L2 YAML omits key (TrainConfig default True); L1 maze YAML False | False (documented dead) |
| Unused YAML LN | `predictor_ln: true` never applied in `ConvPredictor` | omitted |
| Std-head grads | std computed, unused (no KL) | mu-half grads only |

**A100 smoke `13259367`:** COMPLETED 0:0, wall 00:23:07, node `atl1-1-01-002-10-0`, **NVIDIA A100 80GB PCIe**, partition `gpu-a100`, `CUDA_VISIBLE_DEVICES=0`. No remap. Node-local stage `$TMPDIR/maze2d_large_diverse_25maps` (`/tmp`, 1.7T free, `copy_sec=1086`, shape `(4540859,98,98,3)` uint8, sample frames exact).

Smoke 400 optimizer steps + 20 resume steps in `checkpoints/hwm_faithful/l2_smoke/`. Health `SMOKE_HEALTH_OK`.

| Smoke metric | Value |
| --- | --- |
| steps | 400 + 20 resume (logged 0…419) |
| wall sec/step mean / steady | 0.388 / 0.312 |
| compute sec/step mean / steady | 0.388 / 0.162 |
| data_time mean / steady | 0.308 / 0.150 |
| GPU util (includes copy) | mean 17.6%, max 99% |
| peak VRAM | 2.54 GB allocated / nvidia-smi 3419 MiB |
| total loss | 21.609 → 4.323 |
| PredictionObs | 9.878 → 2.894 (decreased) |
| PredictionProprio | 11.731 → 1.429 (decreased) |
| z / mu | mean ≈ −0.002, std ≈ 1.011, finite |
| posterior std | mean ≈ 0.754, min 0.66 (softplus+0.05), finite |
| f_H residual abs mean | 0.235 (nonzero) |
| L1 grad / digest | 0; encoder/predictor SHA unchanged |
| mu-path grads / std-half | >0 / 0 |
| resume | epoch=0 step=399 restored, next=400, last_lr=5.008e-4 continued (not 0), losses finite |

**Full-run estimate (before launch):** 84,294 steps × 0.312 s + copy 1086 s + 30 min overhead = **8.1 h** raw, **10.1 h** with 25% margin. Requested Slurm limit **16:00:00**.

**Full A100 L2 job `13260066`:** COMPLETED `0:0`, wall **02:43:20**, node `atl1-1-01-002-14-0`, **NVIDIA A100 80GB PCIe**, partition `gpu-a100`. No remap. Node-local stage `copy_sec=999`. Empty `.err`. No traceback. `nan_inf=0`. DONE marker present.

| Train item | Value |
| --- | --- |
| passes | 6 (`epoch 0..5 done`, `n_batches=14049` each) |
| optimizer steps | 84,294 (`global_step=84293`, last index; `sample_step=10789632`) |
| final ckpt | `checkpoints/hwm_faithful/l2/latest.pt` = `epoch=5_sample_step=10789632.pt` |
| peak LR / final LR | 0.008816 / 0.001039 (warmup 7024 completed; 6th pass continues past cosine `max_steps=5×14049` so LR rises — original `range(epoch,epochs+1)` behavior) |
| total loss | 21.609 → 3.343 (min 3.223 @ step 80700) |
| PredictionObs | 9.878 → 2.424 (min 2.391) |
| PredictionProprio | 11.731 → 0.919 (min 0.807) |
| pass-boundary rel jump | <4.3% |
| L1 in Adam / L1 grad | no / `grad_norm_l1_max=0` |
| encoder / `f_L` SHA vs rngfix | **identical** `f47e5781…` / `c53b882a…` |
| tensors | all finite; posterior + action encoder + `f_H` + Adam (1 group, 30 tensors) + scheduler present |

**Eval job `13264568`:** COMPLETED `0:0`, wall **00:54:31**, node `atl1-1-02-018-33-0`, **NVIDIA A100-PCIE-40GB** (A100, but 40GB not 80GB). Artifacts `artifacts/hwm_faithful/l2_eval_m10/`.

**Offline `f_H` (held-out tail, 16×16 windows, posterior `z=mu`):** one-step fused MSE **0.886 vs no-change 1.715 (improve 1.94×)**; visual 0.977 vs 1.800 (1.84×); proprio 0.158 vs 1.038 (6.57×). Recursive 6-step fused stays **0.886→0.942** (no blow-up); no-change ~1.72–2.02. Finite.

**`z` / posterior:** 8-D mu non-degenerate overall (`norm_mean=0.71`); dim 5 nearly dead (`std=0.003`); dims 3↔5 `|corr|=0.82`. Std-head unused (no KL): collapsed to `softplus(0)+0.05=0.743` constant. `z=mu` as specified.

**`f_H` action-sensitivity:** residual `||f_H(h,z)-h||` mean 0.859 (zero-z 0.830). Spread across real `z`: fused 0.087, **visual 0.041**, proprio 0.458. Visual response to macro-actions is weak.

**`π_H` smoke:** finite z/pred/L1 actions; handoff `pred_obs[1]` visual only; L1 horizon 10. Cost mean/std/range **8.15 / 0.85 / 3.47**; sampled range **5.12** (not flat); refinement reduces cost on **100%** of 16 windows.

**Hierarchy medium (official 40 stored trials):** success **9/40 = 22.5%**. Mean final distance **3.60** (median 4.00). No NaN, no exceptions. Mean success step 105. Nearby starts work (`d0<1`: 2/2; `d0∈[1,2)`: 4/7); long-range rare (`d0≥5`: 1/18). One near-miss `d1=0.94`. 23/40 improved by >0.5 m; 9/40 worsened by >0.5 m. Protocol: stage1 350, stage2 15, replan 4, K_L1=500, K_L2=2000, success `<0.5`.

**Hierarchy hard (job `13264568` on A100 40GB):** **unevaluable** — all 40 `CUDA OOM`. Do **not** interpret as 0%. Rerun **`13325429`** on real A100 80GB is below.

**Vs released original HWM (M10 close, before pinning diagnosis):** medium **22.5% vs 82.5%**; hard then unmeasured vs 90%. See the diagnosis subsection: those percentages are **not** on the same stored starts as the original 82.5%/90%.

**Failure attribution (M10 close, superseded):** F mixed. Diagnosis **`13325430`** localizes the *reported* 22.5-vs-82.5 comparison to **E (eval start pin)** first; residual model-side **D**.

**M10 classification: MOSTLY RESOLVED (B) for training.** Full L2 training valid. Explicit `f_H` is useful at the 10-step coarse horizon. High-level planner has non-flat cost. Official hierarchy **percentages are not comparable** to released original until stored starts are re-applied after gym `reset`.

**Ready for controlled Director-vs-HWM:** **no.**

Scripts: `src/hwm_faithful/training/l2_{config,cli,checkpoint}.py`, `level2_trainer.py`, `scripts/sbatch_hwm_faithful_l2_{smoke,full}.sbatch`, `scripts/eval_hwm_faithful_l2_m10.py`, `scripts/sbatch_hwm_faithful_l2_m10_eval.sbatch`, `scripts/preflight_l2.py`, `scripts/check_l2_smoke_health.py`. Focused tests (L2 load / frozen L1 / posterior / `f_H` rollout / `π_H` handoff): **64 passed**.

### M10 hierarchy gap diagnosis (jobs `13325429`, `13325430`)

**Question:** why faithful full HWM is 22.5% medium vs 82.5% released original on the “same” official Diverse Maze trials, and what official hard is on a real A100 80GB.

**Hard `13325429`:** COMPLETED `0:0`, wall **02:30:05**, node `atl1-1-01-002-20-0`, **NVIDIA A100 80GB PCIe 81920 MiB** (abort would have fired below 80000). Protocol K_L1=1000, K_L2=4000, T2max=47, stage1=470, stage2=15, replan=4, success `<0.5`. **7/40 = 17.5%**. Mean d1 **4.52** (median 4.73). Mean success step 176. `n_nan=0`, `n_fail_exception=0`. Vs original **90%**. Artifact `artifacts/hwm_faithful/l2_eval_m10/hierarchy_hard.json`.

**Paired medium diag `13325430`:** COMPLETED `0:0`, wall **00:59:28**, node `atl1-1-02-018-27-0`, A100 40GB (OK for K_L2=2000). Selected 16 indices `[0,1,2,4,5,9,11,16,23,28,31,32,33,36,37,39]`. Artifacts `artifacts/hwm_faithful/hierarchy_diag/`. Original ckpt `load_from_l1248-seed248_epoch=5_sample_step=10789632.ckpt`. Missing keys only `level2.predictor.posterior_model.mu_ln.{weight,bias}` (unused at plan time; `z=mu`).

**Pinning (this is the 22.5-vs-82.5 comparison):** `starts_targets_matched: false`. Targets match the official file exactly. Runtime starts do **not**. Mean |start − file start|: ours diag **3.59 m**, original-in-diag **2.83 m**, M10 medium **4.15 m**; orig-vs-ours starts **4.58 m**. Cause: `Maze2DEnvsGenerator._make_env` does `reset()` then `set_state(start)` then `set_target`. Original `MazeMPCEvaluator` never calls `env.reset()` again. Our `DiverseMazeEnvAdapter.reset()` (used by M10 medium, hard 80GB, and this diag) calls gym `reset()` **after** that `set_state`, which randomizes xy while the stored target survives. File `start[:2]` ≠ post-reset `get_pos()`. Original 82.5%/90% used pinned stored starts (`n_envs=40` in one generator call). Faithful 22.5%/17.5% used official **targets** on **unpinned starts**. The percentages are not a same-start comparison.

**Selected 16 (stochastic MPPI; not the M10 9/40 vector):** orig **11/16 = 68.75%**, ours **5/16 = 31.25%**. Ours successes mean runtime d0 **2.06** vs fail **4.79**; orig succ **4.27** vs fail **5.47**. Handoff `pred_obs[1]` visual 16ch, `handoff_ok` True on all **1059** ours HL steps. L1 horizon 10.

| Quantity (mean over selected HL steps unless noted) | Original | Ours |
| --- | --- | --- |
| success (16 trials) | 11/16 | 5/16 |
| encoder t=0 visual mean | **+0.29** | **−0.72** |
| `z0` norm | 3.01 | 5.54 |
| MPPI cost range (min~max scale) | 2.85 (~22–25) | 20.44 (~24–44) |
| `f_H` residual abs mean | 0.59 | 0.88 |
| approx subgoal dist (local-render NN grid) | 0.62 m | 0.26 m |
| L1 progress to that approx subgoal | **+0.30** | **−0.09** |
| on-policy visual MSE | 0.72 | 1.02 (flat ~1.0 by HL step ≈ offline 0.98) |
| goal progress per HL step | **+0.073** | **+0.001** |
| goal progress \| success / fail | 0.214 / 0.015 | 0.090 / −0.007 |

**Subgoal buckets (approx, labeled):** ours **72.5% very_local ≤0.25 m** with L1 progress **−0.13**; orig more 0.5–1.0 m+ and L1 still progresses even on `too_far` (+0.65). Large `z` does not make large physical motion on our side.

**First-divergence heuristic:** fired `z_norm` / `cost_range` / `on_policy_visual` at **HL step 0 on all 16**. Not a useful “first step” — scales differ immediately, and starts were already different.

**Cost-geometry (12-candidate subset of K=2000, trials 0/2/32):** Spearman orig −0.29 / −0.27 / +0.37; ours −0.41 / +0.05 / +0.34. Weak for **both**. Not uniquely ours.

**On-policy `f_H`:** ours visual MSE ~1.0 at every HL step (not a late blow-up). Orig 0.72, better, still finite. Mild A, not E-handoff, not C (`z` larger than orig).

**Classification: F mixed. Earliest bottleneck for the reported 22.5% vs 82.5% is E (eval start pin).** Residual model-side **D**: even on unmatched starts, `π_H`/`f_H` proposes very-local, weakly z-conditioned visual subgoals and L1 makes negative progress at ≤0.25 m (M9 nearby-target weakness). Do not treat 22.5%/17.5% as official-start reproduction numbers.

**One next action:** stop calling gym `reset()` after generator `set_state`, or re-apply stored `start[:2]`, `qvel=0`, and `set_target` after reset. Re-run official medium 40 (eval only; hard 80GB after). Do **not** retrain L1/L2. Do **not** retune MPPI.

**Director-vs-HWM:** **not ready.** **M10 training remains MOSTLY RESOLVED.**

Scripts: `scripts/eval_hwm_hierarchy_diag.py`, `scripts/sbatch_hwm_hierarchy_diag.sbatch`, `scripts/sbatch_hwm_faithful_hard_80gb.sbatch`. Tests: `tests/test_hwm_faithful_hierarchy_diag.py` (**4 passed**).

### 25-map render validation (2026-09-11)

Official path is local render from the HF pickle (`render_data.py` + `select_transforms`), not a downloaded `images.npy`. Inode quota blocked 4.54M PNGs; adapter `scripts/render_hwm_25maps_to_npy.py` calls the same `drawer.render_state` + `select_transforms` and writes a memmap npy in pickle order.

| Item | Value |
| --- | --- |
| Render job | **13071575** (8× `gpu-l40s` array, all `COMPLETED 0:0`) |
| Validation jobs | **13100228** (full scan + cached-drawer rerender); **13108453** (one-live-drawer rerender) |
| Path | `.../maze2d_large_diverse_25maps/images.npy` |
| Shape / dtype | `(4540859, 98, 98, 3)` uint8 |
| File size | 130,831,229,636 bytes (128-byte npy header + 130,831,229,508 payload) |
| `data.p` | 44,959 episodes, every episode length **101**, actions+1=obs, total frames **4,540,859** |
| Global index | `g(e, t) = sum_{i<e} len(obs_i) + t` (original `D4RLDataset._load_images_tensor`) |

**Shards** (`START = WID * 44959 // 8`), no overlap/gap, union covers `[0, 44959)` once:

| Worker | Episodes | Maps |
| --- | --- | --- |
| 0 | `[0, 5619)` | 0–2 |
| 1 | `[5619, 11239)` | 2–5 |
| 2 | `[11239, 16859)` | 5–8 |
| 3 | `[16859, 22479)` | 8–11 |
| 4 | `[22479, 28099)` | 11–14 |
| 5 | `[28099, 33719)` | 14–17 |
| 6 | `[33719, 39339)` | 17–20 |
| 7 | `[39339, 44959)` | 20–24 |

Worker 0 resumed from legacy progress after episode **58** (V100 job left 5,959 frames). Episodes **0–58** (map 0) were independently rerendered: **12/12 exact**.

**Pixel parity (original renderer, `drawer_mode=one`, seed 0, job 13108453):**

| Set | N | Exact | max abs | mean abs |
| --- | --- | --- | --- | --- |
| Episodes 0–58 | 12 | 12 | 0 | 0 |
| Random (all 8 shards) | 100 | 100 | 0 | 0 |
| Shard boundaries | 42 | 42 | 0 | 0 |
| Alignment (begin/mid/end + shard edges) | 48 | 48 | 0 | 0 |
| Probe control | 20 | 20 | 0 | 0 |

Job **13100228** first reported random 51/100 with `drawer_mode=cache` (keep every map's drawer). First visit to each map matched; later revisits after other `gym_register` / EGL contexts were created did not. That is a **validator reuse bug**, not a corrupt npy. Sequential render (one live drawer, same as each worker writing its map block) is exact. Default `--drawer-mode` is now `one`.

**Zero / unwritten scan** (mmap, 4096-frame chunks, all 4,540,859 frames): all-zero **0**, constant **0**, max<10 **0**. Global min/max **25 / 227**.

**RGB vs hard-set `STATS["maze2d_large_diverse"]`:**

| | Corpus | Hard-set | Rel. diff |
| --- | --- | --- | --- |
| mean | [146.6108, 120.0645, 93.3641] | [146.5709, 120.0509, 93.3956] | [+0.027%, +0.011%, −0.034%] |
| std | [84.9616, 45.3472, 10.3773] | [84.9847, 45.3689, 10.3962] | [−0.027%, −0.048%, −0.182%] |

**Loader smoke:** 3,866,474 L1 windows; batch `[15, 4, 3, 98, 98]`, `[15, 4, 2]`, `[14, 4, 2]`; window pixels match npy; no cross-episode; finite. One untrained forward/loss: total **65.83** (VICReg 40.85, IDM 5.35, proprio 19.64), finite. No optimizer step.

**Verdict:** **APPROVED FOR M9 TRAINING**. Scripts: `scripts/validate_hwm_25maps_render.py`, `scripts/sbatch_hwm_25maps_validate.sbatch`. Reports: `artifacts/hwm_faithful_25maps_render_validation.json`, `artifacts/hwm_faithful_25maps_rerender_one_drawer.json`.

### Prediction / representation / planning

Implemented (`diagnostics.py`, `--mode diagnose`, `--mode plan-smoke`, `scripts/eval_hwm_faithful_l1_m9.py`). Full-run numbers are in the post-training eval subsection. No-change representation is the only baseline. Visual no-change is strong (maze pixels barely move); proprio vs no-change is the meaningful `f_L` test. Closed-loop `pi_L` used original MPPI (`K=500`, `T=10`, visual cost).

### Differences from original training implementation

- Independent modules; not a copy of `Trainer`.
- `Level1Encoder.__init__` consumes original MeNet6 `torch.randn([3,98,98])` proprio-size probe so `f_L` shares the ConvPredictor RNG stream.
- Own checkpoint format (`hwm_faithful_l1`).
- IDM head is **excluded** from Adam (matches original `OptimizerFactory`; runtime-confirmed).
- Overfit mode uses Constant LR; original always Cosine.
- `--mode train` refuses a corpus whose frame count is not 4,540,859.
- No wandb.
- No probing / planning eval during training (L1 YAML `eval_during_training: false`).
- Intra-epoch resume skips already-completed `global_step` so LR/cosine do not restart at 0. DataLoader still reshuffles that epoch (original also does not restore shuffle state). Extra crash snapshots every 2000 steps (same payload).

### Confirmation

- Level 1 was **not** retrained for M10. Corrected `l1_rngfix/latest.pt` is frozen.
- Level 2 was **not** retrained after `13260066`. No MPPI retune. Hierarchy protocol unchanged.
- `src/hwm_director/` is **untouched**.
- 25-map `images.npy` / `data.p` mtimes still **2026-09-10 17:19:10** / **2026-09-02 14:06:49**.
- No auto-commit / push.
- Full 25-map L1 job **`13156658` COMPLETED** (collapsed init). Corrected retrain **`13207553` COMPLETED**. Validation **`13258144` COMPLETED**. L2 smoke **`13259367` COMPLETED**. Full L2 **`13260066` COMPLETED**. M10 eval **`13264568` COMPLETED**. Hard 80GB **`13325429` COMPLETED** (7/40=17.5%). Hierarchy diag **`13325430` COMPLETED**. **M9 = MOSTLY RESOLVED**. **M10 = MOSTLY RESOLVED** (training; official eval starts were not pinned).


