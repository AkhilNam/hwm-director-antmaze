#!/usr/bin/env python3
"""Paired original-vs-ours L1 local-control eval. Does not train."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/storage/scratch1/2/anampally3/hwm-director-antmaze")
ORIG = Path("/storage/scratch1/2/anampally3/hwm-original-repro")
OURS_CKPT = REPO / "checkpoints/hwm_faithful/l1/latest.pt"
ART = REPO / "artifacts/hwm_faithful/l1_local_control"

N_PER_BUCKET = 32
CLOSED_LOOP_STEPS = 10
PLANNING_HORIZON = 10
NUM_SAMPLES = 500
SEED = 0
REACH_M = 0.25
START_MATCH_TOL = 1e-4


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def make_planner(predictor, device: torch.device):
    from hwm_faithful.data.normalizer import ACTION_MEAN, ACTION_STD
    from hwm_faithful.planning.config import Level1MPPIConfig
    from hwm_faithful.planning.level1_planner import Level1MPPIPlanner

    return Level1MPPIPlanner(
        predictor,
        Level1MPPIConfig(
            num_samples=NUM_SAMPLES,
            noise_sigma=5.0,
            lambda_=0.0025,
            sum_all_diffs=True,
        ),
        action_mean=ACTION_MEAN.to(device),
        action_std=ACTION_STD.to(device),
    )


@torch.no_grad()
def closed_loop(
    model,
    planner,
    adapter,
    obs,
    *,
    device: torch.device,
    seed: int,
) -> dict:
    from hwm_faithful.data.env import encode_goal

    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    planner.reset()
    start_xy = obs.xy.copy()
    goal_xy = obs.goal_xy.copy()
    d0 = float(np.linalg.norm(start_xy - goal_xy))
    traj = [start_xy.tolist()]
    init_cost = last_cost = None
    finite = True
    for _ in range(CLOSED_LOOP_STEPS):
        img = obs.image.unsqueeze(0).to(device)
        pr = obs.proprio.unsqueeze(0).to(device)
        enc = model.encoder(img, pr)
        goal_v = encode_goal(model.encoder, obs.goal_image.unsqueeze(0).to(device))
        plan = planner.plan(enc.fused, goal_v, planning_horizon=PLANNING_HORIZON)
        c0 = float(plan.diagnostics["initial_exec_cost"].reshape(-1)[0].item())
        c1 = float(plan.cost.reshape(-1)[0].item())
        if init_cost is None:
            init_cost = c0
        last_cost = c1
        if not (
            math.isfinite(c0)
            and math.isfinite(c1)
            and torch.isfinite(plan.action_sequence).all()
        ):
            finite = False
            break
        obs = adapter.step_raw(plan.action_sequence[0, 0])
        traj.append(obs.xy.tolist())
    d1 = float(np.linalg.norm(obs.xy - goal_xy))
    xy = np.asarray(traj, dtype=np.float64)
    return {
        "start_xy": start_xy.tolist(),
        "target_xy": goal_xy.tolist(),
        "xy_traj": traj,
        "initial_distance": d0,
        "final_distance": d1,
        "distance_reduction": d0 - d1,
        "improved": bool(d1 < d0 - 1e-6),
        "success_0_25": bool(d1 < REACH_M),
        "displacement": float(np.linalg.norm(xy[-1] - xy[0])),
        "planner_initial_cost": init_cost,
        "planner_final_cost": last_cost,
        "planner_cost_reduced": bool(
            init_cost is not None and last_cost is not None and last_cost < init_cost
        ),
        "finite": finite,
        "env_ok": True,
    }


def classify(paired: dict) -> dict:
    """Decision rule from the M9 blocker follow-up."""
    orig_b = paired["original_by_bucket"]
    ours_b = paired["ours_by_bucket"]
    local_keys = ["0.25", "0.50"]

    def ok_local(by_b: dict) -> bool:
        rows = [by_b[k] for k in local_keys if k in by_b]
        if len(rows) < 2:
            return False
        return all(
            r["n"] >= 25
            and r["mean_distance_reduction"] > 0.08
            and r["improved_fraction"] >= 0.6
            for r in rows
        )

    def fail_local(by_b: dict) -> bool:
        rows = [by_b[k] for k in local_keys if k in by_b]
        if len(rows) < 2:
            return True
        return all(r["mean_distance_reduction"] < 0.05 for r in rows)

    orig_ok = ok_local(orig_b)
    ours_ok = ok_local(ours_b)
    orig_fail = fail_local(orig_b)
    ours_fail = fail_local(ours_b)
    if orig_ok and not ours_ok:
        letter = "A/D"
        text = (
            "TRAINING/COST-GEOMETRY: original succeeds on nearby visual targets; "
            "ours does not. Do not start L2. Trace temporally over-smooth visual dynamics."
        )
        m9 = "BLOCKED"
        m10 = "NOT STARTED"
    elif orig_ok and ours_ok:
        letter = "C-resolved"
        text = (
            "Prior M9 final-goal test was invalid for hierarchical pi_L. "
            "Both produce locally useful motion. M9 blocker resolved in principle."
        )
        m9 = "RESOLVED_IN_PRINCIPLE"
        m10 = "CANDIDATE"
    elif orig_fail and ours_fail:
        letter = "C-or-B"
        text = (
            "BOTH fail locally. Keep M9 blocked. Investigate original hierarchical "
            "L2-subgoal target behavior more directly."
        )
        m9 = "BLOCKED"
        m10 = "NOT STARTED"
    else:
        letter = "E"
        text = (
            "Mixed local-control result; inspect per-bucket paired deltas before L2."
        )
        m9 = "BLOCKED"
        m10 = "NOT STARTED"
    return {
        "letter": letter,
        "text": text,
        "m9": m9,
        "m10": m10,
        "original_local_ok": orig_ok,
        "ours_local_ok": ours_ok,
    }


def save_plots(orig_rows, ours_rows, out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    by_b: dict[float, list[tuple[dict, dict]]] = {}
    ours_by_id = {r["trial_id"]: r for r in ours_rows if r.get("env_ok")}
    for r in orig_rows:
        if not r.get("env_ok") or r["trial_id"] not in ours_by_id:
            continue
        by_b.setdefault(float(r["bucket"]), []).append((r, ours_by_id[r["trial_id"]]))
    paths = []
    for bucket in sorted(by_b):
        for r_o, r_u in by_b[bucket][:2]:
            xo = np.asarray(r_o["xy_traj"])
            xu = np.asarray(r_u["xy_traj"])
            fig, ax = plt.subplots(figsize=(4.4, 4.4))
            ax.plot(xo[:, 0], xo[:, 1], "-o", ms=3, lw=1.3, color="#1d4ed8", label="original")
            ax.plot(xu[:, 0], xu[:, 1], "-o", ms=3, lw=1.3, color="#ea580c", label="ours")
            ax.scatter([r_o["start_xy"][0]], [r_o["start_xy"][1]], c="#16a34a", s=46, zorder=3, label="start")
            ax.scatter(
                [r_o["target_xy"][0]],
                [r_o["target_xy"][1]],
                c="#dc2626",
                s=70,
                zorder=3,
                marker="*",
                label="target",
            )
            ax.set_title(
                f"bucket {bucket:.2f}m trial {r_o['trial_id']}  "
                f"orig {r_o['initial_distance']:.2f}→{r_o['final_distance']:.2f}  "
                f"ours {r_u['initial_distance']:.2f}→{r_u['final_distance']:.2f}"
            )
            ax.set_aspect("equal", adjustable="box")
            ax.legend(loc="best", fontsize=8)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            p = out_dir / f"paired_bucket_{bucket:.2f}_trial_{r_o['trial_id']:03d}.png"
            fig.savefig(p, dpi=120)
            plt.close(fig)
            paths.append(str(p))
    return paths


def paired_delta(orig_rows, ours_rows) -> dict:
    ours_by = {r["trial_id"]: r for r in ours_rows}
    pairs = []
    start_mismatches = 0
    for r in orig_rows:
        u = ours_by.get(r["trial_id"])
        if not r.get("env_ok") or not u or not u.get("env_ok"):
            continue
        ds = float(
            np.linalg.norm(
                np.asarray(r["start_xy"]) - np.asarray(u["start_xy"])
            )
        )
        dt = float(
            np.linalg.norm(
                np.asarray(r["target_xy"]) - np.asarray(u["target_xy"])
            )
        )
        if ds > START_MATCH_TOL or dt > START_MATCH_TOL:
            start_mismatches += 1
            continue
        pairs.append(
            {
                "trial_id": r["trial_id"],
                "bucket": r["bucket"],
                "d0": r["initial_distance"],
                "orig_reduction": r["distance_reduction"],
                "ours_reduction": u["distance_reduction"],
                "delta_reduction": r["distance_reduction"] - u["distance_reduction"],
                "orig_disp": r["displacement"],
                "ours_disp": u["displacement"],
                "delta_disp": r["displacement"] - u["displacement"],
                "orig_reach": r["success_0_25"],
                "ours_reach": u["success_0_25"],
            }
        )
    if not pairs:
        return {"n_paired": 0, "start_mismatches": start_mismatches}
    by: dict[str, list] = {}
    for p in pairs:
        by.setdefault(f"{float(p['bucket']):.2f}", []).append(p)

    def agg(items):
        return {
            "n": len(items),
            "mean_delta_reduction_orig_minus_ours": float(
                np.mean([x["delta_reduction"] for x in items])
            ),
            "mean_delta_displacement_orig_minus_ours": float(
                np.mean([x["delta_disp"] for x in items])
            ),
            "frac_orig_better_reduction": float(
                np.mean([x["orig_reduction"] > x["ours_reduction"] + 1e-6 for x in items])
            ),
            "mean_orig_reduction": float(np.mean([x["orig_reduction"] for x in items])),
            "mean_ours_reduction": float(np.mean([x["ours_reduction"] for x in items])),
            "mean_orig_disp": float(np.mean([x["orig_disp"] for x in items])),
            "mean_ours_disp": float(np.mean([x["ours_disp"] for x in items])),
            "orig_reach_frac": float(np.mean([x["orig_reach"] for x in items])),
            "ours_reach_frac": float(np.mean([x["ours_reach"] for x in items])),
        }

    return {
        "n_paired": len(pairs),
        "start_mismatches": start_mismatches,
        "overall": agg(pairs),
        "by_bucket": {k: agg(v) for k, v in sorted(by.items())},
    }


if __name__ == "__main__":
    import argparse

    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours-ckpt", default=str(OURS_CKPT))
    parser.add_argument("--art", default=str(ART))
    args = parser.parse_args()
    OURS_CKPT = Path(args.ours_ckpt)
    ART = Path(args.art)

    from hwm_faithful.data.env import original_env_importable, original_env_import_error
    from hwm_faithful.eval.local_control import (
        adapter_from_env,
        by_bucket,
        close_cached_envs,
        construct_local_trials,
        get_cached_env,
        read_pinned,
        summarize_rows,
    )
    from hwm_faithful.eval.original_l1_adapter import load_original_l1_into_ours
    from hwm_faithful.losses.level1_objective import Level1Objective
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.training.checkpoint import apply_checkpoint, load_checkpoint

    ART.mkdir(parents=True, exist_ok=True)
    if not original_env_importable():
        print("env import failed", original_env_import_error(), flush=True)
        sys.exit(2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)

    specs = construct_local_trials(n_per_bucket=N_PER_BUCKET, seed=SEED)
    spec_payload = {
        "n_per_bucket": N_PER_BUCKET,
        "distances_m": [0.25, 0.5, 0.75, 1.0],
        "seed": SEED,
        "construction": (
            "Official medium stored starts (starts_targets_9_12.pt). "
            "Target = start + D * unit vector, D in {0.25,0.5,0.75,1.0}, "
            "open O-cell, 4-connected reachable within 3 blocks. "
            "Rendered via NormEvalWrapper.get_target_obs (official path). "
            "Unique gym ids; pin set_state/set_target before each model."
        ),
        "trials": [s.as_dict() for s in specs],
    }
    _json(ART / "trial_specs.json", spec_payload)
    print("n specs", len(specs), "buckets", {d: sum(1 for s in specs if s.bucket == d) for d in (0.25, 0.5, 0.75, 1.0)}, flush=True)

    bundle = load_original_l1_into_ours(device=device)
    orig_model = bundle.ours
    ours_model = Level1WorldModel().to(device).eval()
    obj = Level1Objective().to(device)
    blob = load_checkpoint(OURS_CKPT, map_location=device)
    apply_checkpoint(
        blob, encoder=ours_model.encoder, predictor=ours_model.predictor, idm=obj.idm
    )
    orig_planner = make_planner(orig_model.predictor, device)
    ours_planner = make_planner(ours_model.predictor, device)

    orig_rows = []
    ours_rows = []
    for spec in specs:
        print(f"trial {spec.trial_id} bucket {spec.bucket:.2f}", flush=True)
        env = get_cached_env(spec.map_layout)
        adapter = adapter_from_env(env)
        base = {
            "trial_id": spec.trial_id,
            "bucket": spec.bucket,
            "source_index": spec.source_index,
            "designed_distance": spec.designed_distance,
            "map_layout": spec.map_layout,
        }
        try:
            obs = read_pinned(adapter, spec.start_xy, spec.target_xy)
            r_o = closed_loop(
                orig_model,
                orig_planner,
                adapter,
                obs,
                device=device,
                seed=SEED + spec.trial_id,
            )
            r_o.update(base)
            orig_rows.append(r_o)

            obs = read_pinned(adapter, spec.start_xy, spec.target_xy)
            start_err = float(
                np.linalg.norm(np.asarray(obs.xy) - np.asarray(r_o["start_xy"]))
            )
            r_u = closed_loop(
                ours_model,
                ours_planner,
                adapter,
                obs,
                device=device,
                seed=SEED + spec.trial_id,
            )
            r_u.update(base)
            r_u["start_match_vs_original"] = start_err
            r_u["start_matched"] = bool(start_err <= START_MATCH_TOL)
            orig_rows[-1]["start_match_vs_ours"] = start_err
            ours_rows.append(r_u)
        except Exception as exc:
            err = {
                **base,
                "error": f"{type(exc).__name__}: {exc}",
                "env_ok": False,
                "finite": False,
                "improved": False,
            }
            orig_rows.append(dict(err))
            ours_rows.append(dict(err))

    orig_out = {
        "ok": all(r.get("env_ok") and r.get("finite") for r in orig_rows),
        "n_trials": len(orig_rows),
        "closed_loop_steps": CLOSED_LOOP_STEPS,
        "planning_horizon": PLANNING_HORIZON,
        "num_samples": NUM_SAMPLES,
        "seed": SEED,
        "aggregate": summarize_rows(orig_rows),
        "by_bucket": by_bucket(orig_rows),
        "trials": orig_rows,
    }
    ours_out = {
        "ok": all(r.get("env_ok") and r.get("finite") for r in ours_rows),
        "n_trials": len(ours_rows),
        "closed_loop_steps": CLOSED_LOOP_STEPS,
        "planning_horizon": PLANNING_HORIZON,
        "num_samples": NUM_SAMPLES,
        "seed": SEED,
        "aggregate": summarize_rows(ours_rows),
        "by_bucket": by_bucket(ours_rows),
        "trials": ours_rows,
    }
    _json(ART / "original_results.json", orig_out)
    _json(ART / "ours_results.json", ours_out)

    paired = paired_delta(orig_rows, ours_rows)
    plots = save_plots(orig_rows, ours_rows, ART)
    decision = classify(
        {
            "original_by_bucket": orig_out["by_bucket"],
            "ours_by_bucket": ours_out["by_bucket"],
        }
    )
    summary = {
        "trial_construction": spec_payload["construction"],
        "n_per_bucket": N_PER_BUCKET,
        "original_aggregate": orig_out["aggregate"],
        "ours_aggregate": ours_out["aggregate"],
        "original_by_bucket": orig_out["by_bucket"],
        "ours_by_bucket": ours_out["by_bucket"],
        "paired": {k: v for k, v in paired.items() if k != "pairs"},
        "decision": decision,
        "plots": plots,
        "mppi": {
            "T": PLANNING_HORIZON,
            "K": NUM_SAMPLES,
            "noise_sigma_variance": 5.0,
            "lambda_": 0.0025,
            "refinement": 1,
            "cost": "visual 16ch, h0 excluded, sum_all_diffs",
        },
    }
    _json(ART / "paired_summary.json", {**summary, "paired": paired})
    close_cached_envs()
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print("DONE local-control", decision["letter"], decision["m9"], flush=True)
