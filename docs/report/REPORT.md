# Director and HWM as Two Instantiations of One Hierarchical World Model
## Technical report on the unified offline AntMaze implementation

*Prepared for Anqi. Implementation of `hierarchical_world_model_unified.pdf`, Steps 1–4 and Section 9.*
*Every number here comes from runs logged in the repository (`unified/`). Section 10 lists the places where I am least
sure of my choices and would most value your feedback.*

---

## 0. Summary

I built one codebase where Director and HWM are two choices of (π_H, f_H) on top of shared, frozen low-level components
(E, a latent goal space φ, a goal-conditioned value V, the worker π_L and the one-step model f_L). Both are trained offline
on the same original D4RL AntMaze datasets with the same batches, advantage weights and budget. Both use learned
high-level policies with no MPC at test time, following your Section 9 design. Everything is evaluated on all §9.5
metrics, 3 seeds × 100 episodes.

| D4RL dataset | Director | HWM | Official HIQL code, same pipeline | HIQL paper |
|---|---|---|---|---|
| antmaze-umaze-v2 | **82±4%** | **83±0%** | — | — |
| antmaze-medium-diverse-v2 | **74±6%** | **66±4%** | 80% | 86.8% |
| antmaze-large-diverse-v2 | **77±4%** | **66±5%** | 89% | 88.2% |

*(Subgoal held for K = 25 steps, Eq. 9–10. The table in §6 also gives the variant where the subgoal is re-picked every
step.)*

**Main observations.**
1. HWM's explicit f_H predicts far ahead **much better**, with roughly half of Director's implicit-rollout error
   8 high-level steps ahead.
2. This **does not translate into better control**: success is tied on UMaze and lower on Medium/Large.
3. To get HWM working at all, I had to change how its high-level actor is trained (§7.5). Your document fixes the
   policy form (Eq. 54) but not the training objective, and this is the choice I most want you to check.

---

## 1. What was asked, and what was built

| Your plan | Implementation |
|---|---|
| **Step 1.** Implement the shared low level once: E, π_L, f_L (Eq. 11) | `SharedLowLevel` in `hwm_unified/model.py`: E, φ, V, π_L, f_L. Trained once (Stage 1), then frozen. Both methods load **the same weights** |
| **Step 2.** Director: π_H = manager; f_H implicit, (f_L, π_L)^K (Sec. 5, Eq. 30) | `Director`: manager outputs the latent subgoal; Γ = identity; `high_transition` rolls out the worker in f_L for K steps |
| **Step 3.** HWM: π_H = high-level actor; explicit f_H,φ (Sec. 6, Eq. 36) | `HWM`: actor outputs a macro-action u; an independently trained f_H,φ(h, u) predicts h_{τ+1}; subgoal g = φ(G(f_H,φ(h, u))) |
| **Step 4.** Both end to end on top-view AntMaze; a plain state encoder is fine | Original D4RL AntMaze (UMaze, Medium, Large), state input |
| **Sec. 9** fair offline comparison; §9.5 metrics | Same data, encoder, K, worker, objectives, budget, test-time compute; all six §9.5 metrics |

![Architecture](fig/architecture.png)
*Figure 1. Everything in the grey box is shared and frozen. The two methods differ only in how the subgoal g is produced.*

---

## 2. Architecture (in your notation)

**State.** o_t is the D4RL observation: (x, y), 13 joint positions and 14 velocities (29-D). E is a fixed per-dimension
standardization fitted on training episodes, so s_t = E(o_t). Following §4, the representation ρ is a plain
state encoder, identical for both methods.

**Latent goal space φ.** z = φ(x, y) ∈ ℝ¹⁰, length-normalized to √10, as in HIQL. It is learned only through the value
loss. A goal is identified by its (x, y), which matches the task goal g* exactly.

**Shared low level (Step 1).**

| Component | Form | Input → output | Parameters |
|---|---|---|---|
| φ | MLP 512×3 + LayerNorm, normalized output | (x, y) → z ∈ ℝ¹⁰ | 0.54M |
| V | 2-head ensemble, MLP 512×3 + LayerNorm | (s, z) → V(s, z) | 1.10M |
| π_L (worker) | Gaussian, state-independent std, MLP 512×3 | (s, g) → a ∈ [−1, 1]⁸ | 0.55M |
| f_L | residual MLP 512×3 | (s, a) → s + Δ | 0.56M |

**Director (Step 2), Eq. 27–30.** The manager π_H(z_g | h_τ, φ(g*)) is a Gaussian over ℝ¹⁰ (0.55M parameters). Its
mean, normalized to √10, *is* the subgoal (Γ = identity). The implicit coarse transition is
f_H^Director(h, g) = (f_L, π_L)^K(h, g): K = 25 steps of s ← f_L(s, π_L(s, g)), recomputing the worker action at every
predicted state (Eq. 31). It is used for the long-horizon prediction metric. As in your Section 5, Director's control
never queries it.

**HWM (Step 3), Eq. 36–37 and 54.**

- **Macro-action (§6, "compressed action sequence"):** u = q(a_{t:t+K}) ∈ ℝ¹⁶, where q is a VAE-style encoder of the
    25 primitive actions (0.64M parameters).
- **Explicit coarse model:** f_H,φ(h, u) → ĥ_{τ+1}, a residual MLP predicting the full 29-D state K steps ahead (0.56M).
- **High-level actor:** π_H(u | h, φ(g*)), Gaussian over ℝ¹⁶ (0.55M).
- **Subgoal (Eq. 37):** g = φ(G(f_H,φ(h, π_H(h, g*)))), where G extracts (x, y) from the predicted state.
- In total, HWM's high level has 1.76M parameters, against Director's 0.55M.

**Execution (Eq. 13–16).** Every K = 25 steps the high level produces g, and the worker acts a_t ~ π_L(a | s_t, g) for
K steps.

**Near-goal handoff** (identical for both methods; not in your document): if the ant is within 2 m of g*, or
V(s, φ(g*)) indicates the goal is within K steps, the worker receives φ(g*) instead of the high-level subgoal.
See §7.4 for why it was needed, and the worker-only control showing the hierarchy still does the navigation.

---

## 3. Training objectives (exact)

Notation: β = 3 (AWR temperature, both levels), weights w = min(exp(β·A), 100), γ = 0.99 (UMaze) or 0.995 (Medium/Large),
expectile 0.7, K = 25.

**Goal relabeling (HIQL).** Value goals for a state s_t: the current state with p = 0.2; a future state of the same
trajectory with geometric offset with p = 0.5; a random dataset state with p = 0.3. Reward r = 0 if the goal is the
current state and −1 otherwise; the episode is terminal on success.

**(1) Value V (action-free IQL, as in HIQL's GCIVL).** With target network V̄ (Polyak, τ = 0.005):
q = r + γ·m·min_i V̄_i(s′, z), and A = q − mean_i V̄_i(s, z). For each head i, the loss is
L_V = Σ_i |0.7 − 𝟙(A < 0)| · (r + γ·m·V̄_i(s′, z) − V_i(s, z))². φ is trained only through this loss.

**(2) Worker π_L (AWR).** Goal g = φ(x, y) of a state j ∈ {1…K} steps ahead in the same trajectory.
A_L = V(s′, g) − V(s, g), and L_πL = −E[w(A_L) · log π_L(a | s, g)].

**(3) f_L.** L = ‖f_L(s, a) − s′‖².

**(4) Shared high-level advantage** (identical for both methods). The final goal g* is a future state of the same
trajectory, sampled **uniformly up to the trajectory's end** (this is official HIQL's sampler; §7.3). Then
A_H = V(s_{t+K}, φ(g*)) − V(s_t, φ(g*)), and w_H = min(exp(3·A_H), 100).

**(5) Director manager.** L_D = −E[w_H · log π_H(φ(x_{t+K}, y_{t+K}) | s_t, φ(g*))]. This is behavior-regularized
offline RL (§9.2), and its targets always lie in the data support.

**(6) HWM coarse model and macro-action encoder.**
With (μ, σ) = q(a_{t:t+K}) and u ~ N(μ, σ):
L_fH = ‖f_H,φ(s_t, u) − s_{t+K}‖² + 10⁻³ · KL(N(μ, σ) ‖ N(0, I)).

**(7) HWM high-level actor (outcome-space target; see §7.5 and Question 1).**
L_A = E[w_H · ‖φ(G(f̄_H(s_t, π_H(s_t, φ(g*))))) − φ(x_{t+K}, y_{t+K})‖²].
Here f̄_H is f_H,φ with **frozen weights**: gradients reach the actor's command, never f_H. So f_H is trained only by (6).
The advantage weights w_H and the goal-space target are identical to Director's (5). The only difference is that HWM's
subgoal must pass through its explicit f_H.

**Two stages and isolation.**

- **Stage 1** trains (1)–(3) for 300k steps.
- **Stage 2** loads Stage 1, freezes it, and trains (5)–(7) for 300k steps, with both methods side by side on the same
    batches.
- Tests verify that the frozen weights stay bit-for-bit identical, and that neither high-level loss sends gradient into
    the shared low level.

---

## 4. Data and evaluation protocol

- **Datasets:** original D4RL `antmaze-umaze-v2`, `antmaze-medium-diverse-v2`, `antmaze-large-diverse-v2`. That's about
    1M transitions each, the datasets of the IQL and HIQL papers. 95% of episodes are used for training and 5% held out
  for the prediction metrics, split by episode.
- **Task:** standard D4RL evaluation. Fixed start → goal, success = reaching within 0.5 m of the goal (D4RL's sparse
    reward), episode limit 700 (UMaze) or 1000 steps.
- **Protocol:** 3 Stage-2 seeds × 100 episodes. The same episode seeds are used for both methods.
    - **Primary:** subgoal held for K steps (your Eq. 9–10).
    - **Supplementary:** subgoal re-picked every step (HIQL's protocol).
    - Both methods always use the same protocol, so test-time compute is matched (§9.4).
- **Simulator:** gym 0.23 + mujoco-py + MuJoCo 2.1, the original D4RL stack. Software in Appendix B.

## 5. Hyperparameters

| | Value | | Value |
|---|---|---|---|
| K (subgoal horizon = high-level period) | 25 | Batch size | 1024 |
| Goal space dim / input | 10 / (x, y) | Learning rate (Adam) | 3·10⁻⁴ |
| γ | 0.99 UMaze; 0.995 Medium, Large | Stage 1 / Stage 2 steps | 300k / 300k |
| Expectile | 0.7 | Hidden layers | 3 × 512 |
| β (AWR), weight clip | 3, 100 | Macro-action dim, KL weight | 16, 10⁻³ |
| Value goal mix (current/trajectory/random) | 0.2 / 0.5 / 0.3 | High-level goal sampling | uniform over remaining trajectory |
| Near-goal handoff | 2 m or V-based | Evaluation | 3 seeds × 100 episodes |

---

## 6. Results

![Success](fig/success.png)
*Figure 2. Success rate (mean ± std over 3 seeds × 100 episodes). Grey: official HIQL code run through the same
pipeline (1M steps, 2 seeds).*

### 6.1 All §9.5 metrics

| Metric (held K = 25 / re-picked every step) | UMaze: Director | UMaze: HWM | Medium: Director | Medium: HWM | Large: Director | Large: HWM |
|---|---|---|---|---|---|---|
| **Success rate** | 82 / 88% | 83 / 85% | 74 / 72% | 66 / 73% | 77 / 70% | 66 / 69% |
| **Path efficiency** (median path ÷ geodesic shortest path) | 1.49 / 1.40 | 1.51 / 1.41 | 1.68 / 1.34 | 1.76 / 1.36 | 1.53 / 1.33 | 1.60 / 1.37 |
| **Subgoal validity** (within 0.5 m of a K-step data future from within 1 m, G_D(h)) | 100% | 100% | 98% | 96% | 86% | 81% |
| **Subgoal reachability:** shared worker within 0.5 m of held-out K-step targets, within K / 2K | 79 / 91% | (shared) | 73 / 88% | (shared) | 66 / 80% | (shared) |
| **Long-horizon prediction error**, median, 8 high steps (200 env steps) | 0.60 m | **0.49 m** | 1.62 m | **0.93 m** | 3.25 m | **1.68 m** |
| **OOD sensitivity:** success from low / high data-coverage starts (held K) | 89 / 89% | 89 / 100% | 64 / 47% | 58 / 56% | 46 / 56% | 40 / 57% |
| **Compute:** high-level parameters; ms per decision | 0.55M; ~0.5 | 1.76M; ~1.3 | same | same | same | same |

### 6.2 Long-horizon prediction

![Prediction error](fig/prediction_error.png)
*Figure 3. Median error of predicting h_{τ+m} on held-out episodes.*

- **Director:** the implicit (f_L, π_L)^K rollout, conditioned on the hindsight subgoal.
- **HWM:** explicit f_H,φ chained with commands encoded from the recorded actions.
- Both are *conditional* forecasts: given the right command, where does the model say the agent ends up?
- Director's UMaze curve bends down because the small maze bounds the possible error.

### 6.3 Learning curves

![Learning curves](fig/learning_curves.png)
*Figure 4. Success during Stage-2 training (training-time evaluation, subgoal held for K steps).*

- The UMaze and Medium curves (and Large up to 300k) were recorded **before** the 2 m handoff was added (§7.4). That's
    why Medium sits near 50% here versus 74% in the final evaluation.
- Large was extended to 700k because HWM was still improving at 300k. Neither method improved further, so all mazes
    are reported at 300k.

### 6.4 Validation against original code

Your earlier suggestion to check against original code is the reason the official HIQL implementation (OGBench,
commit a977253) was run unmodified through our data loader and evaluation. It reproduces its paper: 80% on Medium vs
86.8% reported, and 89% on Large vs 88.2%. This validates the pipeline. HIQL is Director-like: a learned manager outputs
latent subgoals for a goal-conditioned worker. Our Director reaches 74% / 77% with 300k rather than 1M steps.

---

## 7. Diagnostics and fixes (what went wrong, how I found it, what changed)

### 7.1 Dataset choice (Minari → original D4RL)
- **Problem:** the project started on Minari's regenerated AntMaze. There, even the **official HIQL code reached only
    54–64%** on Medium.
- **Diagnosis:** Minari's UMaze `eval_env_spec` uses a different wall layout from its data (5.8% of data positions fall
    inside its walls), and its expert hovers at the goal for about 60% of transitions.
- **Fix:** switched to original D4RL, where official HIQL reproduces its paper. The Minari results are in Appendix A.

### 7.2 Value horizon on long mazes
- **Problem:** with γ = 0.99, most failures on long routes were stuck, with V(s, g*) ≈ −98 ("unreachable").
- **Why:** a 600–1000-step route exceeds the ~100-step effective horizon, so every candidate subgoal looked equally bad
    and the high-level advantages were noise.
- **Fix:** γ = 0.995 on Medium and Large gave consistent gains for both methods, and the shared worker improved too
    (found on Minari; kept for D4RL).

### 7.3 High-level goal sampling
- **Problem:** my original high-level goals reused the value's mix (20% current state, 30% random states).
- **Fix:** official HIQL samples a future state of the same trajectory **uniformly to its end**, so the high level
    practises long-range goals. Matching it roughly doubled Director on the long mazes at that stage (found on Minari;
  kept for D4RL).

### 7.4 Near-goal handoff
- **Problem:** on D4RL Medium, 15 of 18 failures ended within 2–4 m of the goal. V there was about −39, below the
    "within K steps" threshold, so the high level kept circling.
- **Fix:** hand the worker φ(g*) within 2 m. This added about 20 points on Medium for **both** methods (single-seed check:
    52→72% Director, 50→70% HWM), and changed nothing material on Large.
- **Check:** a worker-only control (always φ(g*), no hierarchy) scores 10% on Medium and 0% on Large, so the hierarchy
    is doing the navigation. The handoff covers 5–20% of steps.

### 7.5 HWM's high-level actor (the most important fix)

![HWM fix](fig/hwm_fix.png)
*Figure 5. HWM success on D4RL Large under three actor objectives (training-time evaluation at 300k, 3 seeds, held K). Dashed: Director in the same runs.*

- **Problem:** initially the HWM actor was trained by AWR to **imitate** the dataset's macro-action codes, i.e. to
    regress u = q(a_{t:t+K}). On diverse data that fails: 3–6% on Large, 16% on Medium.
- **Why:** from a given state, the advantage-weighted codes point in many different directions, and a unimodal
    regression averages them toward zero.
- **Evidence:**
    - Actor command norm 2.3 vs 4.0 for real commands.
    - Subgoals only 1.5 m away vs Director's 3.0 m.
    - Only 63% of subgoals in the data support.
- **Attempt 1:** a mixture-of-Gaussians actor, applied to both methods, helped only modestly (4→14%).
- **Fix:** train the actor in **outcome space through the frozen f_H** (objective (7)), so that the explicit model's
    predicted outcome matches the advantage-weighted data outcome.
- **What stays the same:** f_H is still trained only on prediction, and subgoals still come only from f_H. Director's
    manager is trained toward exactly the same target with the same weights.
- **Result** (final evaluations, held K / re-picked): Large 6 / 3% → 66 / 69%, Medium 16 / 16% → 66 / 73%.

### 7.6 Tried and rejected
- **Maximizing V(f_H(h, u), g*) through each method's own f_H** as an actor objective: Director collapsed (0% on
    Minari Medium) by exploiting model errors, exactly the risk your §6 notes.
- **A strong KL on HWM's command space:** commands collapsed and HWM fell to 1%.
- **Latent-displacement commands, u = q(s_t, s_{t+K}):** no better than action-sequence commands.
- **Longer training:** Stage 1 at 1M was worse than at 300k, and the Stage-2 extension to 700k didn't help.

---

## 8. Fidelity to your document

| Document | Status | Notes |
|---|---|---|
| Steps 1–3 | Done | The shared worker is literally the same network for both methods, which is stricter than §9.4's "same architecture" |
| Step 4 | Done | State input. Top-view images not yet |
| §9.2 Director: offline RL / behavior-regularized actor-critic | Done | AWR. Not Director's original imagined actor-critic (Question 4) |
| §9.2 Eq. 53 explicit OOD regularizer | **Not added** | Your text says "one can add". AWR keeps subgoals in support implicitly (81–100% valid) |
| §9.3 HWM with learned actor, no MPC | Done | The actor objective is my choice (Question 1) |
| §9.4 all controlled variables | Done | Same data, encoder, latent size, K, worker, steps, batch, regularizer, test compute, episodes |
| Eq. 9–10 subgoal held K steps | Primary protocol | Re-picking every step reported as a supplement |
| §9.5 metrics | All six | Definitions in §6.1 |
| §9.1 random / medium / expert / mixed datasets | **Not done** | D4RL "diverse" only |
| Additions not in the document | — | Near-goal handoff (both); HIQL goal sampling (both); γ = 0.995 on long mazes (both); HWM outcome-space actor (HWM only) |

---

## 9. Interpretation

- **The two methods do comparably overall.** Director is better at holding a subgoal for K steps on long mazes. The
    methods are tied when subgoals are re-picked, and HWM is slightly better on UMaze.
- **HWM's advantage is in prediction, not control.** Its explicit f_H halves long-horizon prediction error, but success
    doesn't improve.
- **One reading:** with learned policies and a strong shared worker, the bottleneck is choosing good subgoals inside the
    data support, not predicting where commands lead. Explicit prediction helps only if the high-level policy can exploit
  it without drifting out of support. HWM's subgoals are indeed slightly less often in support on Large (81% vs 86%),
  and from low-coverage starts it is about 6 points below Director on Medium and Large, while equal or better from
  high-coverage starts. These OOD numbers are coarse (3 starts per cell).
- This matches your Table 1 entry for HWM's offline risk ("OOD macro-actions / optimistic high-level model errors").
    It also suggests the distilled or residual variants of your Section 8 (Eq. 48–49) as a natural next experiment.

---

## 10. Questions where your input would help most

1. **HWM's actor objective (§3 (7), §7.5).** Eq. 54 specifies u ~ π_high-actor(u | h, g*), g = f_H,φ(h, u), but not how
   to train it. Imitating macro-action codes failed on diverse data. I train the actor so that φ(G(f_H(h, u))) matches
   the advantage-weighted data outcome, through a frozen f_H. Is that a faithful "HWM with a learned high-level actor"?
   Or would you prefer, for example, actor-critic in f_H's imagination, or distilling f_H-based planning (Eq. 43)?
2. **Definition of the macro-action u.** u is a 16-D VAE code of the next 25 actions ("compressed action sequence",
   §6). Is that the intended HWM command? Alternatives would be a discrete skill id or a continuous direction.
3. **The near-goal handoff.** Is a shared execution rule like this acceptable, given the worker-only control scores
   0–10%? Or would you rather it be removed, with near-goal precision treated as part of what each method must learn?
4. **Director's high-level objective.** I use offline AWR (as your §9.2 allows) rather than Director's original imagined
   actor-critic with its exploration bonus, which needs online data. Is that the right "Director" for the offline
   comparison?
5. **Primary protocol.** Hold the subgoal for K steps (your Eq. 9–10) or re-pick every step (HIQL)? The conclusion about
   HWM vs Director differs slightly between them on Medium and Large.
6. **Goal space.** φ is learned on (x, y) only. Should the latent goal include the full state, or wait for the top-view
   image setting?
7. **Priorities.** Eq. 53, the §9.1 dataset variants, top-view images (which would also allow a direct comparison on HWM's
   own Diverse Maze benchmark), or the Section 8 variants?

## 11. Known limitations and possible sources of error

- **One Stage-1 seed per maze:** all three Stage-2 seeds share the same frozen low level, so the seed std reflects
    high-level variance only and probably understates the total.
- **Evaluation noise** is about ±5 points per 100 episodes.
- **The training-time curves (Figure 4)** partly predate the handoff fix (see caption).
- **Subgoal reachability within episodes** is measured with a small (x, y) decoder probe on φ. Under per-step re-picking
    it isn't comparable to the held-K value, which is why the worker test on held-out data is reported instead.
- **Path efficiency** uses a fine-grid geodesic with walls inflated by 0.4 m.
- **OOD sensitivity** uses 3 starts per open cell, grouped into coverage terciles, so it is coarse.
- **Remaining gap to official HIQL** (6–12 points on Medium/Large). Plausible causes: 300k vs 1M steps, an (x, y)-only
    goal space, and worker goals drawn from 1…K steps ahead rather than exactly K.

## 12. Reproducibility

- **Code:** `unified/` (git commit 9769a34 and later).
    - `hwm_unified/model.py`: the M_hier classes. `losses.py`: §3. `data.py` and `d4rl_support.py`: data.
    - `evaluate.py`, `metrics.py`, `full_eval.py`: §6.
    - 14 unit tests in `tests/`.
- **Compute:** Modal L40S GPUs. Each Stage-1 or Stage-2 run takes about 30–60 minutes. This project cost $172 in total,
    all experiments included. All runs, logs and checkpoints are mirrored to S3.
- **Commands:** the README covers training (`--stage low`, then `--stage high --low-checkpoint …`) and evaluation
    (`python -m hwm_unified.full_eval <ckpt> --replan-every {1|25}`).

---

## Appendix A: Earlier results on Minari (superseded)

On Minari's regenerated datasets every method scored lower, the official HIQL code included (54–64% on Medium). The
pipeline and the fixes in §7.2–7.4 were developed there first. A Minari-specific fix: its UMaze expert hovers at its goal
for 60% of transitions, which made V treat near-goal states as dead ends. Trimming each episode 25 steps after first
reaching its goal fixed that (UMaze HWM 34→64%). D4RL doesn't have this artifact: its recorded goal is a moving
waypoint, and no trimming is used. Full Minari tables: `docs/FINAL_TABLE_MINARI.md`, `docs/RESULTS_2026-10-21.md`.

## Appendix B: Software

D4RL runs: Python 3.10, gym 0.23.1, mujoco-py 2.1.2.14 with MuJoCo 2.1, D4RL (Farama master), PyTorch 2.2.2, NumPy 1.23.5.
Official HIQL: OGBench `impls` at commit a977253 (JAX 0.4.26, Flax 0.8.4), with NumPy 1.24.4 in its image.

## Appendix C: Full §9.5 tables (D4RL, 300k, 3 seeds × 100 episodes, mean ± std over seeds)

### umaze — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 88±2% | 85±2% |
| Path efficiency (median) | 1.40±0.01 | 1.41±0.02 |
| Subgoal validity (in data support) | 100±0% | 100±0% |
| Subgoal reached within K | 5±0% | 14±1% |
| Near-goal handoff share | 13±0% | 13±0% |
| ms per high-level decision | 0.33±0.06 | 0.85±0.14 |
| OOD success, low-coverage starts | 83±0% | 83±14% |
| OOD success, mid-coverage starts | 100±0% | 93±5% |
| OOD success, high-coverage starts | 100±0% | 100±0% |
| Prediction error, median, 1 high steps ahead (m) | 0.40±0.00 | 0.30±0.00 |
| Prediction error, median, 4 high steps ahead (m) | 0.75±0.02 | 0.45±0.01 |
| Prediction error, median, 8 high steps ahead (m) | 0.60±0.02 | 0.49±0.02 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 51±0% / 79±0% / 91±0% | (shared) |

### umaze — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 82±4% | 83±0% |
| Path efficiency (median) | 1.49±0.01 | 1.51±0.02 |
| Subgoal validity (in data support) | 100±0% | 100±0% |
| Subgoal reached within K | 33±3% | 41±2% |
| Near-goal handoff share | 12±1% | 13±1% |
| ms per high-level decision | 0.41±0.10 | 1.15±0.41 |
| OOD success, low-coverage starts | 89±8% | 89±8% |
| OOD success, mid-coverage starts | 93±10% | 85±10% |
| OOD success, high-coverage starts | 89±16% | 100±0% |
| Prediction error, median, 1 high steps ahead (m) | 0.40±0.00 | 0.30±0.00 |
| Prediction error, median, 4 high steps ahead (m) | 0.75±0.02 | 0.45±0.01 |
| Prediction error, median, 8 high steps ahead (m) | 0.60±0.02 | 0.49±0.02 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 51±0% / 79±0% / 91±0% | (shared) |

### medium — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 72±5% | 73±1% |
| Path efficiency (median) | 1.34±0.01 | 1.36±0.02 |
| Subgoal validity (in data support) | 99±1% | 97±0% |
| Subgoal reached within K | 14±1% | 24±2% |
| Near-goal handoff share | 21±2% | 21±1% |
| ms per high-level decision | 0.26±0.01 | 0.66±0.03 |
| OOD success, low-coverage starts | 68±10% | 58±7% |
| OOD success, mid-coverage starts | 62±3% | 67±7% |
| OOD success, high-coverage starts | 56±2% | 50±3% |
| Prediction error, median, 1 high steps ahead (m) | 0.49±0.00 | 0.35±0.03 |
| Prediction error, median, 4 high steps ahead (m) | 1.16±0.00 | 0.59±0.06 |
| Prediction error, median, 8 high steps ahead (m) | 1.71±0.00 | 0.93±0.06 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 38±0% / 73±0% / 88±0% | (shared) |

### medium — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 74±6% | 66±4% |
| Path efficiency (median) | 1.68±0.06 | 1.76±0.08 |
| Subgoal validity (in data support) | 98±1% | 96±1% |
| Subgoal reached within K | 28±1% | 35±2% |
| Near-goal handoff share | 16±2% | 18±2% |
| ms per high-level decision | 0.48±0.07 | 1.30±0.33 |
| OOD success, low-coverage starts | 64±6% | 58±6% |
| OOD success, mid-coverage starts | 64±2% | 71±3% |
| OOD success, high-coverage starts | 47±7% | 56±7% |
| Prediction error, median, 1 high steps ahead (m) | 0.49±0.00 | 0.35±0.03 |
| Prediction error, median, 4 high steps ahead (m) | 1.19±0.03 | 0.59±0.06 |
| Prediction error, median, 8 high steps ahead (m) | 1.62±0.06 | 0.93±0.06 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 38±0% / 73±0% / 87±0% | (shared) |

### large — replan every 1 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 70±3% | 69±4% |
| Path efficiency (median) | 1.33±0.01 | 1.37±0.02 |
| Subgoal validity (in data support) | 86±3% | 86±1% |
| Subgoal reached within K | 2±1% | 4±0% |
| Near-goal handoff share | 8±1% | 7±0% |
| ms per high-level decision | 0.26±0.01 | 0.68±0.02 |
| OOD success, low-coverage starts | 35±3% | 39±3% |
| OOD success, mid-coverage starts | 62±4% | 65±3% |
| OOD success, high-coverage starts | 65±5% | 52±6% |
| Prediction error, median, 1 high steps ahead (m) | 1.06±0.00 | 0.60±0.02 |
| Prediction error, median, 4 high steps ahead (m) | 2.32±0.00 | 1.17±0.02 |
| Prediction error, median, 8 high steps ahead (m) | 3.17±0.00 | 1.68±0.10 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 38±0% / 66±0% / 80±0% | (shared) |

### large — replan every 25 step(s) — 3 seeds × 25-step subgoals, layout eval
| Metric | Director | HWM |
|---|---|---|
| Success rate | 77±4% | 66±5% |
| Path efficiency (median) | 1.53±0.01 | 1.60±0.04 |
| Subgoal validity (in data support) | 86±1% | 81±4% |
| Subgoal reached within K | 10±1% | 11±1% |
| Near-goal handoff share | 5±0% | 5±1% |
| ms per high-level decision | 0.55±0.03 | 1.35±0.16 |
| OOD success, low-coverage starts | 46±1% | 40±3% |
| OOD success, mid-coverage starts | 56±9% | 65±2% |
| OOD success, high-coverage starts | 56±3% | 57±2% |
| Prediction error, median, 1 high steps ahead (m) | 1.06±0.00 | 0.60±0.02 |
| Prediction error, median, 4 high steps ahead (m) | 2.29±0.00 | 1.17±0.02 |
| Prediction error, median, 8 high steps ahead (m) | 3.25±0.00 | 1.68±0.10 |
| High-level parameters | 0.55M | 1.76M |
| Shared worker reach (held-out, exact K / any time ≤K / ≤2K) | 38±0% / 66±0% / 79±0% | (shared) |
