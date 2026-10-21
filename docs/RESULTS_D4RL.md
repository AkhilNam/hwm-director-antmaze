# Unified Director vs HWM on offline D4RL AntMaze

Implementation of the four-step plan in `hierarchical_world_model_unified.pdf`: one codebase where Director and HWM
are two instantiations of M_hier = (π_H, f_H, π_L, f_L), compared under the Section 9 fair-offline design.
Full per-metric tables: `runs/FINAL_TABLE_D4RL.md`.

## Setup

- **Data:** original D4RL `antmaze-umaze-v2`, `antmaze-medium-diverse-v2`, `antmaze-large-diverse-v2` (the datasets
  of the IQL/HIQL papers). State input: 29-D (x, y, joint positions, velocities). Standard D4RL evaluation: fixed
  start → goal, success within 0.5 m, 700 / 1000 / 1000 steps.
- **Shared (Step 1, trained once, then frozen and bit-for-bit identical for both methods):** state normalizer E,
  learned latent goal space φ(x, y), goal-conditioned value V, worker π_L, one-step model f_L.
- **Director (Step 2):** π_H = manager that outputs the latent subgoal; Γ = identity; implicit f_H = (f_L, π_L)^K (Eq. 27–30).
- **HWM (Step 3):** π_H = high-level actor that outputs a macro-action u; subgoal g = φ(G(f_H,φ(h, u))) from an explicit,
  independently trained coarse model (Eq. 36–37, 54).
- **Training:** offline, advantage-weighted (behavior-regularized) objectives on hindsight-relabeled goals (HIQL-style),
  K = 25, 300k steps per stage, same batches and advantage weights for both high levels. No MPC at test time.
- **Evaluation:** 3 seeds × 100 episodes per maze, mean ± std over seeds. Primary protocol: the subgoal is held for
  K steps (Eq. 9–10). Supplementary: the subgoal is re-picked every step, as HIQL does. Both methods always use the
  same protocol.

## Results

**Success rate.** Subgoal held K = 25 steps (primary) / re-picked every step.

| D4RL dataset | Director | HWM | Official HIQL code, same pipeline (1M steps, 2 seeds) | HIQL paper |
|---|---|---|---|---|
| antmaze-umaze-v2 | 82±4% / 88±2% | 83±0% / 85±2% | — | — |
| antmaze-medium-diverse-v2 | 74±6% / 72±5% | 66±4% / 73±1% | 80% (82, 78) | 86.8% |
| antmaze-large-diverse-v2 | 77±4% / 70±3% | 66±5% / 69±4% | 89% (88, 90) | 88.2% |

**Other Section 9.5 metrics** (held-K protocol; re-pick values are in the full table):

| Metric | UMaze: Director / HWM | Medium: Director / HWM | Large: Director / HWM |
|---|---|---|---|
| Path efficiency (median path ÷ geodesic shortest path) | 1.49 / 1.51 | 1.68 / 1.76 | 1.53 / 1.60 |
| Subgoal validity (subgoal inside data support G_D(h), Eq. 53) | 100% / 100% | 98% / 96% | 86% / 81% |
| Long-horizon prediction error, median, 8 high-level steps ahead | 0.60 / **0.49 m** | 1.62 / **0.93 m** | 3.25 / **1.68 m** |
| OOD sensitivity: success from low-coverage starts | 89% / 89% | 64% / 58% | 46% / 40% |
| Shared worker reaches subgoal within 2K steps (held-out states) | 91% (same worker) | 88% (same worker) | 80% (same worker) |
| High-level parameters | 0.55M / 1.76M | same | same |
| ms per high-level decision | ≈0.5 / ≈1.3 | same | same |

## Findings

1. **The Director instantiation is close to the original method.** Through the same pipeline, the official HIQL code
   reproduces its paper (80% Medium, 89% Large). Our Director reaches 74% and 77% with half the training steps
   (300k vs 1M) and a goal space built only from (x, y).
2. **HWM's explicit f_H is a much better long-horizon predictor**, with about half of Director's implicit-rollout error
   8 high-level steps ahead on Medium and Large. **Success is similar.** It is tied on UMaze and on Medium when
   subgoals are re-picked, and 8–11 points behind when subgoals are held for K steps on Medium/Large. Better
   prediction does not translate into better control here.
3. **HWM's subgoals leave the data support slightly more often** on the largest maze (81% vs 86% valid). This is the
   offline risk Table 1 of the document predicts for HWM ("OOD macro-actions / optimistic high-level model errors").
4. **HWM costs more at test time:** about 3× the high-level parameters and about 2.5× the time per decision, though
   both remain policy-only.
5. **Training longer did not help.** Extending both methods on Large from 300k to 700k steps left Director at
   ~68–75% and HWM at ~66–71%.

## What was fixed along the way (all identical for both methods unless noted)

| Issue | Evidence | Fix | Effect |
|---|---|---|---|
| **HWM actor averaged multi-modal commands** (HWM only) | Imitating macro-action codes collapses them toward zero: subgoals 1.5 m vs Director's 3.0 m, 63% inside the data support, 3–6% success on Large | Train HWM's actor in outcome space: choose u so that φ(G(f_H(h, u))) matches the advantage-weighted data outcome. f_H is still trained only by its own prediction loss, and subgoals still come from f_H | Large 3–6% → 66–69%, Medium 16% → 66–73% |
| Value function poorly resolved right next to the goal | Medium failures ended within 2–4 m of the goal, with V ≈ −39 there, below the handoff threshold | Near-goal handoff: the worker gets the final goal within 2 m (or when V says it is within K steps). A worker-only control scores 10% (Medium) / 0% (Large), so the hierarchy still navigates | Medium +~20 points for both methods |
| High-level goals rarely long-range | Our value-goal mix differed from the official HIQL sampler | Sample high-level goals uniformly over the rest of the trajectory, as in official HIQL | Large/Medium Director roughly doubled at the time |
| Value horizon short on long mazes | Failures stuck with V ≈ −98 | γ = 0.995 for Medium/Large (0.99 UMaze) | Consistent small gains |
| Minari regenerated data | Even official HIQL reached only 54–64% on Minari Medium | Switched to original D4RL (user decision) | Official HIQL reproduces its paper |

Rejected after testing: planning through f_H as an actor objective; a strong KL on HWM's command space; latent-displacement
commands; longer Stage 1 training.

## Fidelity to the document

| Document | Status |
|---|---|
| Steps 1–3: shared E/π_L/f_L once; Director = manager + implicit f_H; HWM = high actor + explicit f_H,φ | Done, as specified |
| Step 4: both end to end on top-view AntMaze, state encoder | Done (D4RL UMaze/Medium/Large) |
| §9.2/9.3: learned high-level policies, behavior-regularized offline RL, no MPC | Done |
| §9.4: same data, observations, encoder, latent size, K, worker, training budget, regularization, test-time compute, evaluation episodes | Done; the worker is literally shared |
| Eq. 9–10: subgoal held for K steps | Primary protocol |
| §9.5: success, path efficiency, subgoal validity, subgoal reachability, long-horizon prediction error, OOD sensitivity, compute | All reported |
| Eq. 53: explicit OOD-subgoal regularizer ("one can add") | Not added; AWR keeps subgoals in support implicitly (81–100% valid) |
| §9.1: datasets of varying quality (random/medium/expert/mixed) | Not done; D4RL "diverse" only |
| Additions not in the document | Near-goal handoff; HIQL-style goal sampling; γ = 0.995 on long mazes; HWM actor trained in outcome space through its frozen f_H. All documented and, except the last, applied to both methods |

## Caveats

State input (not images); φ learned on (x, y); 3 seeds; ±5 points of evaluation noise. HWM's actor objective is our
choice: the document fixes the policy form (Eq. 54) but not its training loss. Earlier Minari-based results are kept in
`docs/RESULTS_2026-10-21.md` for reference.

## Compute

Modal app `hwm-unified`: $172 actual this month, all experiments included. AWS: ~$1. All runs, checkpoints and code
are mirrored to `s3://hwm-unified-038323432951`.
