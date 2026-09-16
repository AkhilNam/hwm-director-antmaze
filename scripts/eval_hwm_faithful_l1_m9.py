#!/usr/bin/env python3
"""Post-training M9 evaluation for faithful L1. Does not train or write checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/storage/scratch1/2/anampally3/hwm-director-antmaze")
ORIG = Path("/storage/scratch1/2/anampally3/hwm-original-repro")
DATA = ORIG / "pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps"
CKPT_DIR = REPO / "checkpoints/hwm_faithful/l1"
ART = REPO / "artifacts/hwm_faithful/l1_eval"


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def inspect_checkpoint(ckpt: Path) -> dict:
    from hwm_faithful.training.checkpoint import load_checkpoint, CHECKPOINT_FORMAT
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.losses.level1_objective import Level1Objective
    from hwm_faithful.training.level1_trainer import seed_everything

    blob = load_checkpoint(ckpt, map_location="cpu")
    keys = sorted(blob.keys())
    opt = blob.get("optimizer") or {}
    sched = blob.get("scheduler") or {}
    seed_everything(246, deterministic=False)
    fresh_model = Level1WorldModel()
    seed_everything(246, deterministic=False)
    fresh_model2 = Level1WorldModel()
    fresh_obj = Level1Objective()
    # Recreate trainer construction order for IDM freeze check.
    seed_everything(246, deterministic=True)
    m = Level1WorldModel()
    obj = Level1Objective()
    idm_init = {k: v.clone() for k, v in obj.idm.state_dict().items()}
    m.encoder.load_state_dict(blob["encoder"])
    m.predictor.load_state_dict(blob["predictor"])
    obj.idm.load_state_dict(blob["idm"])
    idm_equal = all(
        torch.equal(idm_init[k], obj.idm.state_dict()[k]) for k in idm_init
    )
    n_enc = sum(p.numel() for p in m.encoder.parameters())
    n_pred = sum(p.numel() for p in m.predictor.parameters())
    n_idm = sum(p.numel() for p in obj.idm.parameters())
    return {
        "path": str(ckpt),
        "format": blob.get("format"),
        "format_ok": blob.get("format") == CHECKPOINT_FORMAT,
        "keys": keys,
        "has_encoder": "encoder" in blob,
        "has_predictor": "predictor" in blob,
        "has_idm": "idm" in blob,
        "has_optimizer": isinstance(opt, dict) and bool(opt),
        "has_scheduler": isinstance(sched, dict) and bool(sched),
        "epoch": blob.get("epoch"),
        "global_step": blob.get("global_step"),
        "sample_step": blob.get("sample_step"),
        "seed": blob.get("seed"),
        "optimizer_n_groups": len(opt.get("param_groups", [])) if isinstance(opt, dict) else 0,
        "scheduler_keys": sorted(sched.keys()) if isinstance(sched, dict) else [],
        "scheduler": {k: sched[k] for k in ("schedule", "base_lr", "batch_size", "epochs", "batch_steps", "last_lr") if k in sched} if isinstance(sched, dict) else {},
        "n_params_encoder": n_enc,
        "n_params_predictor": n_pred,
        "n_params_idm": n_idm,
        "idm_matches_seed246_init": idm_equal,
        "loaded_ok": True,
        "config_subset": {
            k: blob.get("config", {}).get(k)
            for k in (
                "batch_size",
                "seed",
                "mixed_precision",
                "compile_model",
                "include_idm_in_optimizer",
                "optimizer_schedule",
                "epochs",
                "epoch_end_inclusive",
            )
        },
    }


@torch.no_grad()
def run_offline_diagnostics(ckpt: Path, device: torch.device, n_batches: int = 16, batch_size: int = 16) -> dict:
    from hwm_faithful.training.checkpoint import apply_checkpoint, load_checkpoint
    from hwm_faithful.training.config import Level1TrainConfig
    from hwm_faithful.training.dataset import make_level1_loader
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.losses.level1_objective import Level1Objective
    from hwm_faithful.losses.vicreg_obs import flatten_spatial, prediction_mse
    from hwm_faithful.training.diagnostics import prediction_diagnostics, representation_diagnostics

    blob = load_checkpoint(ckpt, map_location=device)
    model = Level1WorldModel().to(device).eval()
    obj = Level1Objective().to(device).eval()
    apply_checkpoint(blob, encoder=model.encoder, predictor=model.predictor, idm=obj.idm)
    cfg = Level1TrainConfig(
        data_path=str(DATA / "data.p"),
        images_path=str(DATA / "images.npy"),
        batch_size=batch_size,
        num_workers=2,
        prefetch_factor=2,
        shuffle=True,
        drop_last=True,
        pin_memory=device.type == "cuda",
        l1_only=True,
        seed=0,
        require_25maps=True,
    )
    loader = make_level1_loader(cfg)
    pred_acc = []
    stds = []
    channel_mean = []
    channel_std = []
    norms = []
    idm_vals = []
    idm_act = []
    n = 0
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        images = batch["images"].to(device, non_blocking=True).transpose(0, 1)
        proprio = batch["proprio"].to(device, non_blocking=True).transpose(0, 1)
        actions = batch["actions"].to(device, non_blocking=True).transpose(0, 1)
        pred = prediction_diagnostics(model, images, proprio, actions)
        # extra horizon 3
        encoded, rolled = model.encode_and_rollout(images, proprio, actions)
        vis_h3 = float(prediction_mse(encoded.visual[3:4], rolled.obs_component[3:4]).item())
        vis_h3_nc = float(prediction_mse(encoded.visual[3:4], encoded.visual[0:1]).item())
        pr_h3 = float(prediction_mse(encoded.proprio_map[3:4], rolled.proprio_component[3:4]).item())
        pr_h3_nc = float(prediction_mse(encoded.proprio_map[3:4], encoded.proprio_map[0:1]).item())
        pred["multi_step"]["3"] = {
            "visual_mse": vis_h3,
            "visual_mse_no_change": vis_h3_nc,
            "proprio_mse": pr_h3,
            "proprio_mse_no_change": pr_h3_nc,
        }
        pred_acc.append(pred)
        out = obj(
            obs_gt=encoded.visual,
            obs_pred=rolled.obs_component,
            proprio_gt=encoded.proprio_map,
            proprio_pred=rolled.proprio_component,
            fused_gt=encoded.fused,
            actions=actions,
        )
        idm_vals.append(float(out.idm.item()))
        idm_act.append(float(out.idm_action.item()))
        obs = encoded.visual
        flat = flatten_spatial(obs)[0]  # [B, D] at t=0
        std = flat.std(dim=0, unbiased=False)
        stds.append(std.detach().cpu())
        ch = obs[0].mean(dim=(0, 2, 3))
        chs = obs[0].std(dim=(0, 2, 3), unbiased=False)
        channel_mean.append(ch.detach().cpu())
        channel_std.append(chs.detach().cpu())
        norms.append(flat.norm(dim=-1).detach().cpu())
        n += images.shape[1]
    std_cat = torch.stack(stds).mean(dim=0)
    ch_m = torch.stack(channel_mean).mean(dim=0)
    ch_s = torch.stack(channel_std).mean(dim=0)
    all_norms = torch.cat(norms)
    def mean_key(path):
        vals = []
        for p in pred_acc:
            cur = p
            for k in path.split("."):
                cur = cur[k]
            vals.append(float(cur))
        return sum(vals) / len(vals)

    horizons = {}
    for h in ("1", "3", "5", "10", "14"):
        horizons[h] = {
            "visual_mse": mean_key(f"multi_step.{h}.visual_mse"),
            "visual_mse_no_change": mean_key(f"multi_step.{h}.visual_mse_no_change"),
            "proprio_mse": mean_key(f"multi_step.{h}.proprio_mse"),
            "proprio_mse_no_change": mean_key(f"multi_step.{h}.proprio_mse_no_change"),
        }
        horizons[h]["visual_improve"] = horizons[h]["visual_mse_no_change"] / max(horizons[h]["visual_mse"], 1e-12)
        horizons[h]["proprio_improve"] = horizons[h]["proprio_mse_no_change"] / max(horizons[h]["proprio_mse"], 1e-12)

    vis = mean_key("one_step_visual_mse")
    vis_nc = mean_key("one_step_visual_mse_no_change")
    pr = mean_key("one_step_proprio_mse")
    pr_nc = mean_key("one_step_proprio_mse_no_change")
    return {
        "n_windows": n,
        "n_batches": len(pred_acc),
        "batch_size": batch_size,
        "finite_pred": all(p["finite"] for p in pred_acc),
        "one_step": {
            "visual_mse": vis,
            "visual_mse_no_change": vis_nc,
            "visual_improve": vis_nc / max(vis, 1e-12),
            "proprio_mse": pr,
            "proprio_mse_no_change": pr_nc,
            "proprio_improve": pr_nc / max(pr, 1e-12),
        },
        "multi_step": horizons,
        "representation": {
            "feature_dim": int(std_cat.numel()),
            "feature_std_mean": float(std_cat.mean()),
            "feature_std_median": float(std_cat.median()),
            "feature_std_min": float(std_cat.min()),
            "feature_std_max": float(std_cat.max()),
            "frac_dims_std_lt_1e-3": float((std_cat < 1e-3).float().mean()),
            "frac_dims_std_lt_1e-4": float((std_cat < 1e-4).float().mean()),
            "channel_mean": ch_m.tolist(),
            "channel_std": ch_s.tolist(),
            "feature_norm_mean": float(all_norms.mean()),
            "feature_norm_std": float(all_norms.std(unbiased=False)),
            "finite": bool(torch.isfinite(std_cat).all()),
        },
        "idm": {
            "idm_coeff_loss_mean": float(sum(idm_vals) / len(idm_vals)),
            "idm_action_mse_mean": float(sum(idm_act) / len(idm_act)),
        },
    }


@torch.no_grad()
def run_planner_eval(ckpt: Path, device: torch.device, n_trials: int = 32, closed_loop_steps: int = 10) -> dict:
    from hwm_faithful.training.checkpoint import apply_checkpoint, load_checkpoint
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.losses.level1_objective import Level1Objective
    from hwm_faithful.data.env import (
        DiverseMazeEnvAdapter,
        encode_goal,
        load_starts_targets,
        original_env_importable,
        original_env_import_error,
    )
    from hwm_faithful.data.normalizer import ACTION_MEAN, ACTION_STD
    from hwm_faithful.planning.config import Level1MPPIConfig
    from hwm_faithful.planning.level1_planner import Level1MPPIPlanner

    if not original_env_importable():
        return {"ok": False, "error": original_env_import_error()}

    blob = load_checkpoint(ckpt, map_location=device)
    model = Level1WorldModel().to(device).eval()
    obj = Level1Objective().to(device)
    apply_checkpoint(blob, encoder=model.encoder, predictor=model.predictor, idm=obj.idm)
    trials = load_starts_targets(difficulty="medium")
    n_maps = len(set(str(m) for m in trials.map_layouts))
    n = min(n_trials, len(trials))
    # spread across the stored medium set
    idxs = np.linspace(0, len(trials) - 1, n, dtype=int).tolist()
    planner = Level1MPPIPlanner(
        model.predictor,
        Level1MPPIConfig(num_samples=500),
        action_mean=ACTION_MEAN.to(device),
        action_std=ACTION_STD.to(device),
    )
    rows = []
    failures = 0
    for ti in idxs:
        try:
            adapter = DiverseMazeEnvAdapter.from_stored_trial(
                difficulty="medium", trial_index=int(ti)
            )
            obs = adapter.reset()
            start_xy = obs.xy.copy()
            goal_xy = obs.goal_xy.copy()
            d0 = float(np.linalg.norm(start_xy - goal_xy))
            traj = [start_xy.tolist()]
            last_cost = None
            init_cost = None
            finite = True
            for s in range(closed_loop_steps):
                img = obs.image.unsqueeze(0).to(device)
                pr = obs.proprio.unsqueeze(0).to(device)
                enc = model.encoder(img, pr)
                goal_v = encode_goal(model.encoder, obs.goal_image.unsqueeze(0).to(device))
                plan = planner.plan(enc.fused, goal_v, planning_horizon=10)
                c0 = float(plan.diagnostics["initial_exec_cost"].reshape(-1)[0].item())
                c1 = float(plan.cost.reshape(-1)[0].item())
                if init_cost is None:
                    init_cost = c0
                last_cost = c1
                if not (math.isfinite(c0) and math.isfinite(c1) and torch.isfinite(plan.action_sequence).all()):
                    finite = False
                    break
                a = plan.action_sequence[0, 0]
                obs = adapter.step_raw(a)
                traj.append(obs.xy.tolist())
            d1 = float(np.linalg.norm(obs.xy - goal_xy))
            row = {
                "trial_index": int(ti),
                "map_layout": str(trials.map_layouts[ti]),
                "start_xy": start_xy.tolist(),
                "target_xy": goal_xy.tolist(),
                "xy_traj": traj,
                "initial_distance": d0,
                "final_distance": d1,
                "distance_reduction": d0 - d1,
                "improved": bool(d1 < d0 - 1e-6),
                "success_0_5": bool(d1 < 0.5),
                "planner_initial_cost": init_cost,
                "planner_final_cost": last_cost,
                "planner_cost_reduced": bool(
                    init_cost is not None
                    and last_cost is not None
                    and last_cost < init_cost
                ),
                "finite": finite,
                "env_ok": True,
            }
        except Exception as exc:
            failures += 1
            row = {
                "trial_index": int(ti),
                "error": f"{type(exc).__name__}: {exc}",
                "improved": False,
                "finite": False,
                "env_ok": False,
            }
        rows.append(row)

    ok_rows = [r for r in rows if r.get("env_ok")]
    improved = [r for r in ok_rows if r.get("improved")]
    return {
        "ok": failures == 0 and all(r.get("finite") for r in ok_rows),
        "n_trials": n,
        "n_stored_medium": len(trials),
        "n_unique_maps_in_file": n_maps,
        "closed_loop_steps": closed_loop_steps,
        "planning_horizon": 10,
        "num_samples": 500,
        "failures": failures,
        "nan_or_nonfinite": sum(1 for r in rows if not r.get("finite", False)),
        "n_ok": len(ok_rows),
        "mean_initial_distance": float(np.mean([r["initial_distance"] for r in ok_rows])) if ok_rows else None,
        "mean_final_distance": float(np.mean([r["final_distance"] for r in ok_rows])) if ok_rows else None,
        "mean_distance_reduction": float(np.mean([r["distance_reduction"] for r in ok_rows])) if ok_rows else None,
        "improvement_fraction": (len(improved) / len(ok_rows)) if ok_rows else 0.0,
        "success_fraction_0_5": (sum(1 for r in ok_rows if r.get("success_0_5")) / len(ok_rows)) if ok_rows else 0.0,
        "planner_cost_reduced_fraction": (
            sum(1 for r in ok_rows if r.get("planner_cost_reduced")) / len(ok_rows)
        ) if ok_rows else 0.0,
        "trials": rows,
    }


def save_traj_plots(plan_report: dict, out_dir: Path, n: int = 8) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    ok = [r for r in plan_report.get("trials", []) if r.get("env_ok") and r.get("xy_traj")]
    paths = []
    for i, r in enumerate(ok[:n]):
        xy = np.asarray(r["xy_traj"])
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.plot(xy[:, 0], xy[:, 1], "-o", ms=3, lw=1.2, color="#1d4ed8")
        ax.scatter([r["start_xy"][0]], [r["start_xy"][1]], c="#16a34a", s=40, zorder=3, label="start")
        ax.scatter([r["target_xy"][0]], [r["target_xy"][1]], c="#dc2626", s=40, zorder=3, marker="*", label="target")
        ax.set_title(
            f"trial {r['trial_index']}  d {r['initial_distance']:.2f}→{r['final_distance']:.2f}"
            + ("  improved" if r.get("improved") else "")
        )
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p = out_dir / f"traj_trial_{r['trial_index']:03d}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(str(p))
    return paths


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(CKPT_DIR / "latest.pt"))
    p.add_argument("--art", default=str(REPO / "artifacts/hwm_faithful/l1_eval"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-planner", action="store_true")
    p.add_argument("--n-trials", type=int, default=32)
    args = p.parse_args()
    out_dir = Path(args.art)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt = Path(args.checkpoint)
    print("inspect", ckpt, "device", device, flush=True)
    inspect = inspect_checkpoint(ckpt)
    _json(out_dir / "checkpoint_integrity.json", inspect)
    print(json.dumps({k: inspect[k] for k in inspect if k != "keys"}, indent=2), flush=True)
    print("offline diagnostics", flush=True)
    offline = run_offline_diagnostics(ckpt, device)
    _json(out_dir / "offline_diagnostics.json", offline)
    print(json.dumps(offline, indent=2), flush=True)
    plan = {"skipped": True}
    plots = []
    if not args.skip_planner:
        print("planner eval", flush=True)
        plan = run_planner_eval(ckpt, device, n_trials=args.n_trials)
        slim = {k: v for k, v in plan.items() if k != "trials"}
        print(json.dumps(slim, indent=2), flush=True)
        _json(out_dir / "planner_eval.json", plan)
        plots = save_traj_plots(plan, out_dir, n=8)
        _json(out_dir / "qualitative_paths.json", {"plots": plots})
    summary = {
        "checkpoint": inspect,
        "offline": offline,
        "planner": {k: v for k, v in plan.items() if k != "trials"} if "trials" in plan else plan,
        "plots": plots,
    }
    _json(out_dir / "m9_eval_summary.json", summary)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.exit(main())
