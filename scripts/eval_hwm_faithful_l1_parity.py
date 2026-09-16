#!/usr/bin/env python3
"""Original-vs-ours L1 parity diagnosis. Evaluation only. Does not train."""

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
DATA = ORIG / "pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps"
OURS_CKPT = REPO / "checkpoints/hwm_faithful/l1/latest.pt"
ART = REPO / "artifacts/hwm_faithful/l1_parity"


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr, pearsonr

    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    r = spearmanr(x, y)
    return float(r.correlation)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import pearsonr

    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(pearsonr(x, y).statistic)


def planner_metrics(plan_report: dict) -> dict:
    rows = [r for r in plan_report.get("trials", []) if r.get("env_ok")]
    if not rows:
        slim = {k: v for k, v in plan_report.items() if k != "trials"}
        slim["mean_displacement"] = None
        slim["max_displacement"] = None
        return slim
    disp = []
    for r in rows:
        xy = np.asarray(r["xy_traj"])
        disp.append(float(np.linalg.norm(xy[-1] - xy[0])))
    slim = {k: v for k, v in plan_report.items() if k != "trials"}
    slim["mean_displacement"] = float(np.mean(disp))
    slim["max_displacement"] = float(np.max(disp))
    slim["median_displacement"] = float(np.median(disp))
    return slim


@torch.no_grad()
def run_planner_on_model(
    model,
    device: torch.device,
    n_trials: int = 32,
    closed_loop_steps: int = 10,
    seed: int = 0,
) -> dict:
    """Same loop as M9 eval (no planner.reset between trials)."""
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

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device).eval()
    trials = load_starts_targets(difficulty="medium")
    n_maps = len(set(str(m) for m in trials.map_layouts))
    n = min(n_trials, len(trials))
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
            init_cost = last_cost = None
            finite = True
            for _s in range(closed_loop_steps):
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
                if not (
                    math.isfinite(c0)
                    and math.isfinite(c1)
                    and torch.isfinite(plan.action_sequence).all()
                ):
                    finite = False
                    break
                a = plan.action_sequence[0, 0]
                obs = adapter.step_raw(a)
                traj.append(obs.xy.tolist())
            d1 = float(np.linalg.norm(obs.xy - goal_xy))
            rows.append(
                {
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
            )
            adapter.close()
        except Exception as exc:
            failures += 1
            rows.append(
                {
                    "trial_index": int(ti),
                    "error": f"{type(exc).__name__}: {exc}",
                    "improved": False,
                    "finite": False,
                    "env_ok": False,
                }
            )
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
        "seed": seed,
        "failures": failures,
        "nan_or_nonfinite": sum(1 for r in rows if not r.get("finite", False)),
        "n_ok": len(ok_rows),
        "mean_initial_distance": float(np.mean([r["initial_distance"] for r in ok_rows]))
        if ok_rows
        else None,
        "mean_final_distance": float(np.mean([r["final_distance"] for r in ok_rows]))
        if ok_rows
        else None,
        "mean_distance_reduction": float(
            np.mean([r["distance_reduction"] for r in ok_rows])
        )
        if ok_rows
        else None,
        "improvement_fraction": (len(improved) / len(ok_rows)) if ok_rows else 0.0,
        "success_fraction_0_5": (
            sum(1 for r in ok_rows if r.get("success_0_5")) / len(ok_rows)
        )
        if ok_rows
        else 0.0,
        "planner_cost_reduced_fraction": (
            sum(1 for r in ok_rows if r.get("planner_cost_reduced")) / len(ok_rows)
        )
        if ok_rows
        else 0.0,
        "trials": rows,
    }


def save_traj_plots(plan_report: dict, out_dir: Path, prefix: str, n: int = 6) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    ok = [r for r in plan_report.get("trials", []) if r.get("env_ok") and r.get("xy_traj")]
    paths = []
    for r in ok[:n]:
        xy = np.asarray(r["xy_traj"])
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.plot(xy[:, 0], xy[:, 1], "-o", ms=3, lw=1.2, color="#1d4ed8")
        ax.scatter([r["start_xy"][0]], [r["start_xy"][1]], c="#16a34a", s=40, zorder=3, label="start")
        ax.scatter([r["target_xy"][0]], [r["target_xy"][1]], c="#dc2626", s=40, zorder=3, marker="*", label="target")
        ax.set_title(
            f"{prefix} trial {r['trial_index']}  d {r['initial_distance']:.2f}→{r['final_distance']:.2f}"
        )
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p = out_dir / f"{prefix}_trial_{r['trial_index']:03d}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(str(p))
    return paths


@torch.no_grad()
def offline_for_model(model, device: torch.device, n_batches: int = 16, batch_size: int = 16) -> dict:
    from hwm_faithful.training.config import Level1TrainConfig
    from hwm_faithful.training.dataset import make_level1_loader
    from hwm_faithful.training.diagnostics import prediction_diagnostics
    from hwm_faithful.losses.vicreg_obs import flatten_spatial, prediction_mse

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
    n = 0
    model.eval()
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        images = batch["images"].to(device, non_blocking=True).transpose(0, 1)
        proprio = batch["proprio"].to(device, non_blocking=True).transpose(0, 1)
        actions = batch["actions"].to(device, non_blocking=True).transpose(0, 1)
        pred = prediction_diagnostics(model, images, proprio, actions)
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
        flat = flatten_spatial(encoded.visual)[0]
        stds.append(flat.std(dim=0, unbiased=False).detach().cpu())
        n += images.shape[1]

    def mean_key(path: str) -> float:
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
        horizons[h]["visual_improve"] = horizons[h]["visual_mse_no_change"] / max(
            horizons[h]["visual_mse"], 1e-12
        )
        horizons[h]["proprio_improve"] = horizons[h]["proprio_mse_no_change"] / max(
            horizons[h]["proprio_mse"], 1e-12
        )
    std_cat = torch.stack(stds).mean(dim=0)
    return {
        "n_windows": n,
        "n_batches": len(pred_acc),
        "finite_pred": all(p["finite"] for p in pred_acc),
        "one_step_mean_t1_14": {
            "visual_mse": mean_key("one_step_visual_mse"),
            "visual_mse_no_change": mean_key("one_step_visual_mse_no_change"),
            "proprio_mse": mean_key("one_step_proprio_mse"),
            "proprio_mse_no_change": mean_key("one_step_proprio_mse_no_change"),
        },
        "multi_step": horizons,
        "representation": {
            "feature_std_mean": float(std_cat.mean()),
            "frac_dims_std_lt_1e-3": float((std_cat < 1e-3).float().mean()),
        },
    }


@torch.no_grad()
def cost_geometry(
    model,
    device: torch.device,
    n_states: int = 10,
    n_candidates: int = 256,
    horizon: int = 10,
    seed: int = 0,
) -> dict:
    from hwm_faithful.data.env import DiverseMazeEnvAdapter, encode_goal, load_starts_targets
    from hwm_faithful.data.normalizer import ACTION_MEAN, ACTION_STD
    from hwm_faithful.planning.actions import unnormalize_action
    from hwm_faithful.planning.config import Level1MPPIConfig
    from hwm_faithful.planning.costs import RepresentationCost
    from hwm_faithful.planning.level1_planner import rollout_action_candidates
    from hwm_faithful.models.conv_predictor import split_fused
    from hwm_faithful.planning.mppi import bound_plan

    torch.manual_seed(seed)
    np.random.seed(seed)
    model.eval()
    trials = load_starts_targets(difficulty="medium")
    idxs = np.linspace(0, len(trials) - 1, n_states, dtype=int).tolist()
    cfg = Level1MPPIConfig()
    cost_fn = RepresentationCost(sum_all_diffs=True)
    mean = ACTION_MEAN.to(device)
    std = ACTION_STD.to(device)
    per_state = []
    all_cost = []
    all_prog = []
    all_top_improve = []
    for ti in idxs:
        adapter = DiverseMazeEnvAdapter.from_stored_trial(
            difficulty="medium", trial_index=int(ti)
        )
        obs = adapter.reset()
        start_xy = obs.xy.copy()
        goal_xy = obs.goal_xy.copy()
        d0 = float(np.linalg.norm(start_xy - goal_xy))
        img = obs.image.unsqueeze(0).to(device)
        pr = obs.proprio.unsqueeze(0).to(device)
        h0 = model.encoder(img, pr).fused
        goal_v = encode_goal(model.encoder, obs.goal_image.unsqueeze(0).to(device))
        noise_std = float(cfg.noise_sigma) ** 0.5
        cand = torch.randn(n_candidates, horizon, 2, device=device) * noise_std
        cand = bound_plan(cand, cfg.min_step, cfg.max_step, clamp_components=False)
        fused = rollout_action_candidates(model.predictor, h0, cand.unsqueeze(2))[:, :, 0]
        obs_v, _ = split_fused(fused)
        costs = cost_fn(obs_v, goal_v[0]).detach().cpu().numpy()
        progress = []
        first = unnormalize_action(cand[:, 0, :], mean=mean, std=std)
        for k in range(n_candidates):
            o2 = adapter.reset()
            o2 = adapter.step_raw(first[k])
            d1 = float(np.linalg.norm(o2.xy - goal_xy))
            progress.append(d0 - d1)
        progress = np.asarray(progress)
        order = np.argsort(costs)
        top = progress[order[: max(1, n_candidates // 10)]]
        bot = progress[order[-max(1, n_candidates // 10) :]]
        top_frac = float((top > 0).mean())
        row = {
            "trial_index": int(ti),
            "d0": d0,
            "spearman_cost_vs_progress": _spearman(costs, progress),
            "pearson_cost_vs_progress": _pearson(costs, progress),
            "mean_progress_best10pct": float(top.mean()),
            "mean_progress_worst10pct": float(bot.mean()),
            "frac_top10_improve": top_frac,
            "mean_progress_all": float(progress.mean()),
        }
        per_state.append(row)
        all_cost.append(costs)
        all_prog.append(progress)
        all_top_improve.append(top_frac)
        adapter.close()
    costs_cat = np.concatenate(all_cost)
    prog_cat = np.concatenate(all_prog)
    return {
        "n_states": n_states,
        "n_candidates": n_candidates,
        "horizon": horizon,
        "spearman_pooled": _spearman(costs_cat, prog_cat),
        "pearson_pooled": _pearson(costs_cat, prog_cat),
        "mean_frac_top10_improve": float(np.mean(all_top_improve)),
        "mean_best10_progress": float(np.mean([r["mean_progress_best10pct"] for r in per_state])),
        "mean_worst10_progress": float(np.mean([r["mean_progress_worst10pct"] for r in per_state])),
        "per_state": per_state,
        "note": "progress = xy-distance reduction after FIRST unnormalized action; lower predicted cost should correlate with higher progress",
    }


@torch.no_grad()
def latent_vs_xy(model, device: torch.device, n_batches: int = 8, batch_size: int = 16) -> dict:
    from hwm_faithful.training.config import Level1TrainConfig
    from hwm_faithful.training.dataset import make_level1_loader
    from hwm_faithful.losses.vicreg_obs import flatten_spatial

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
        seed=1,
        require_25maps=True,
    )
    loader = make_level1_loader(cfg)
    xy_d = []
    lat_d = []
    model.eval()
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        images = batch["images"].to(device).transpose(0, 1)
        proprio = batch["proprio"].to(device).transpose(0, 1)
        loc = batch["locations"].transpose(0, 1).cpu().numpy()  # [T,B,2]
        enc = model.encode_sequence(images, proprio)
        flat = flatten_spatial(enc.visual)  # [T,B,D]
        t0 = flat[0]
        t5 = flat[min(5, flat.shape[0] - 1)]
        t14 = flat[min(14, flat.shape[0] - 1)]
        for ta, tb, ia, ib in (
            (t0, t5, 0, min(5, loc.shape[0] - 1)),
            (t0, t14, 0, min(14, loc.shape[0] - 1)),
        ):
            mse = ((ta - tb) ** 2).mean(dim=-1).detach().cpu().numpy()
            l2 = (ta - tb).norm(dim=-1).detach().cpu().numpy()
            dxy = np.linalg.norm(loc[ib] - loc[ia], axis=-1)
            xy_d.append(dxy)
            lat_d.append(np.stack([mse, l2], axis=1))
    xy = np.concatenate(xy_d)
    lat = np.concatenate(lat_d, axis=0)
    mse = lat[:, 0]
    l2 = lat[:, 1]
    buckets = []
    for lo, hi, name in ((0.0, 0.15, "small"), (0.15, 0.6, "medium"), (0.6, 99.0, "large")):
        m = (xy >= lo) & (xy < hi)
        buckets.append(
            {
                "name": name,
                "xy_lo": lo,
                "xy_hi": hi,
                "n": int(m.sum()),
                "mean_xy": float(xy[m].mean()) if m.any() else None,
                "mean_latent_mse": float(mse[m].mean()) if m.any() else None,
                "mean_latent_l2": float(l2[m].mean()) if m.any() else None,
            }
        )
    return {
        "n_pairs": int(xy.size),
        "spearman_xy_vs_latent_mse": _spearman(xy, mse),
        "spearman_xy_vs_latent_l2": _spearman(xy, l2),
        "pearson_xy_vs_latent_mse": _pearson(xy, mse),
        "buckets": buckets,
    }


@torch.no_grad()
def native_original_planner(
    device: torch.device, n_trials: int = 8, closed_loop_steps: int = 10, seed: int = 0
) -> dict:
    """Original MPPIPlanner + released L1 JEPA, same starts as M9 subset."""
    from hwm_faithful.eval.original_l1_adapter import (
        ORIGINAL_L1_CKPT,
        load_original_state_dict,
    )
    from hwm_faithful.data.env import DiverseMazeEnvAdapter, load_starts_targets
    from hwm_faithful.data.weight_copy import ensure_original_path

    ensure_original_path()
    from pldm.models.jepa import JEPA, JEPAConfig
    from pldm.models.encoders.enums import BackboneConfig, ProprioConfig
    from pldm.models.predictors.enums import PredictorConfig
    from pldm.planning.planners.mppi_planner import MPPIPlanner
    from pldm.planning.planners.enums import MPPIConfig
    from pldm.planning.objectives_v2 import ReprTargetMPCObjective
    from pldm.planning.utils import normalize_actions
    from pldm_envs.utils.normalizer import STATS, Normalizer

    torch.manual_seed(seed)
    jcfg = JEPAConfig(
        backbone=BackboneConfig(
            arch="menet6",
            backbone_subclass="d4rl_a",
            channels=3,
            late_proprio_cfg=ProprioConfig(
                ignore=False, encoder_arch="id_expand", fuse=True
            ),
        ),
        predictor=PredictorConfig(
            predictor_arch="conv2",
            predictor_subclass="d4rl_b_p",
            residual=True,
            action_encoder_arch="id",
            z_dim=0,
            z_stochastic=False,
        ),
        action_dim=2,
    )
    model = JEPA(
        jcfg,
        input_dim=[3, 98, 98],
        input_proprio_dim=2,
        pvel_dim=2,
    )
    sd = load_original_state_dict(ORIGINAL_L1_CKPT)
    mapped = {k[len("level1.") :]: v for k, v in sd.items() if k.startswith("level1.")}
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    loaded = [k for k in mapped if k not in missing]
    model.to(device).eval()
    stats = STATS["maze2d_large_diverse"]
    normalizer = Normalizer(
        state_mean=stats["state_mean"],
        state_std=stats["state_std"],
        action_mean=stats["action_mean"],
        action_std=stats["action_std"],
        location_mean=stats["location_mean"],
        location_std=stats["location_std"],
        proprio_pos_mean=stats["proprio_pos_mean"],
        proprio_pos_std=stats["proprio_pos_std"],
        proprio_vel_mean=stats["proprio_vel_mean"],
        proprio_vel_std=stats["proprio_vel_std"],
        min_max_state=False,
        image_based=True,
    )
    mppi_cfg = MPPIConfig(noise_sigma=5, num_samples=500, lambda_=0.0025, z_reg_coeff=0)
    objective = ReprTargetMPCObjective(model=model, sum_all_diffs=True)
    action_normalizer = lambda x: normalize_actions(
        x, min_norm=0.0, max_norm=1.0, clamp_actions=False, env_name="maze2d_large_diverse"
    )
    planner = MPPIPlanner(
        mppi_cfg,
        model=model,
        normalizer=normalizer,
        objective=objective,
        action_normalizer=action_normalizer,
        n_envs=1,
        l2=False,
        cost_entity="obs_component",
    )
    trials = load_starts_targets(difficulty="medium")
    idxs = np.linspace(0, len(trials) - 1, n_trials, dtype=int).tolist()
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
            goal_img = obs.goal_image.unsqueeze(0).to(device)
            zeros = torch.zeros(1, 2, device=device, dtype=goal_img.dtype)
            tgt = model.backbone(goal_img, proprio=zeros).obs_component.detach()
            planner.reset_targets(tgt, repr_input=True)
            for _s in range(closed_loop_steps):
                img = obs.image.unsqueeze(0).to(device)
                pr = obs.proprio.unsqueeze(0).to(device)
                result = planner.plan(
                    img,
                    plan_size=10,
                    repr_input=False,
                    curr_proprio_vel=pr.cpu(),
                )
                a = result.actions[0, 0]
                obs = adapter.step_raw(a)
                traj.append(obs.xy.tolist())
            d1 = float(np.linalg.norm(obs.xy - goal_xy))
            xy = np.asarray(traj)
            rows.append(
                {
                    "trial_index": int(ti),
                    "initial_distance": d0,
                    "final_distance": d1,
                    "distance_reduction": d0 - d1,
                    "improved": bool(d1 < d0 - 1e-6),
                    "success_0_5": bool(d1 < 0.5),
                    "displacement": float(np.linalg.norm(xy[-1] - xy[0])),
                    "env_ok": True,
                    "finite": True,
                }
            )
            adapter.close()
        except Exception as exc:
            failures += 1
            rows.append(
                {
                    "trial_index": int(ti),
                    "error": f"{type(exc).__name__}: {exc}",
                    "env_ok": False,
                    "finite": False,
                }
            )
    ok = [r for r in rows if r.get("env_ok")]
    return {
        "ok": failures == 0,
        "n_trials": n_trials,
        "failures": failures,
        "loaded_tensors": len(loaded),
        "missing_keys_sample": list(missing)[:12],
        "unexpected_keys_sample": list(unexpected)[:12],
        "mean_initial_distance": float(np.mean([r["initial_distance"] for r in ok])) if ok else None,
        "mean_final_distance": float(np.mean([r["final_distance"] for r in ok])) if ok else None,
        "mean_distance_reduction": float(np.mean([r["distance_reduction"] for r in ok])) if ok else None,
        "improvement_fraction": float(np.mean([r["improved"] for r in ok])) if ok else 0.0,
        "success_fraction_0_5": float(np.mean([r["success_0_5"] for r in ok])) if ok else 0.0,
        "mean_displacement": float(np.mean([r["displacement"] for r in ok])) if ok else None,
        "max_displacement": float(np.max([r["displacement"] for r in ok])) if ok else None,
        "trials": rows,
    }


def target_cost_audit() -> dict:
    return {
        "original_hierarchical_L1_target": (
            "TwoLvlPlanner.reset_targets(l2_result.pred_obs[1], repr_input=True): "
            "first L2-predicted visual map, one macro-step (10 primitives) ahead. "
            "NOT the maze goal."
        ),
        "original_flat_L1_target": (
            "mpc._encode_targets(bilevel=False): render goal image via get_target_obs, "
            "get_target_proprio=zeros, L1 backbone, cost_entity=obs_component (16 ch)."
        ),
        "original_cost": (
            "RunningCost: mean_D (flatten(obs_t)-flatten(target))^2; "
            "sum t=0..T-1 of post-dynamics steps (h0 excluded); sum_all_diffs=true."
        ),
        "our_m9_harness": (
            "encode_goal(encoder, goal_image, proprio=zeros) → obs_component; "
            "RepresentationCost sum_all_diffs over predicted t=1..T; T=10; "
            "final maze goal, not an L2 subgoal."
        ),
        "match_vs_flat_L1": True,
        "match_vs_hierarchical_L1": False,
        "mismatch_blocks_interpretation_as_hierarchical_eval": True,
        "mismatch_blocks_interpretation_as_flat_L1_target_bug": False,
        "fields": [
            {
                "item": "target image",
                "original_flat": "rendered goal, already normalized",
                "ours": "env.get_target_obs / goal_image, already normalized",
                "match": True,
            },
            {
                "item": "target proprio",
                "original_flat": "zeros (get_target_proprio)",
                "ours": "zeros in encode_goal",
                "match": True,
            },
            {
                "item": "encoder",
                "original_flat": "same L1 backbone, eval/no_grad",
                "ours": "same encoder used for h0",
                "match": True,
            },
            {
                "item": "cost channels",
                "original_flat": "obs_component 16ch, not fused 18",
                "ours": "visual 16ch",
                "match": True,
            },
            {
                "item": "cost timesteps",
                "original_flat": "sum all predicted steps, exclude h0",
                "ours": "sum_all_diffs on obs_traj[1:]",
                "match": True,
            },
            {
                "item": "horizon in THIS M9 test",
                "original_flat_yaml_medium": "max_plan_length=200, n_steps=500",
                "ours": "T=10, 10 env steps",
                "match": False,
            },
            {
                "item": "hierarchical L1 target",
                "original": "L2 pred_obs[1] subgoal",
                "ours_m9": "final goal",
                "match": False,
            },
        ],
    }


def mppi_audit() -> dict:
    return {
        "fields": [
            {"item": "T (this test)", "original_hier": "l2_step_skip=10", "ours": "10", "match": True},
            {"item": "K", "original_yaml_l1": 500, "ours": 500, "match": True},
            {
                "item": "noise_sigma",
                "original": "diag([5,5]) = variance 5, std=sqrt(5)",
                "ours": "variance 5",
                "match": True,
            },
            {"item": "lambda_", "original_yaml": 0.0025, "ours": 0.0025, "match": True},
            {
                "item": "bounds",
                "original": "normalize_actions min_norm=0 max_norm=1 Euclidean rescale",
                "ours": "rescale_action_norm min=0 max=1",
                "match": True,
            },
            {"item": "refinement", "original": "num_refinement_steps stored, loop count=1", "ours": "one command()", "match": True},
            {"item": "warm start", "original_plan": "shift_nominal_trajectory=False", "ours": False, "match": True},
            {"item": "unnormalize", "original": "a*std+mean after bound", "ours": "same", "match": True},
            {"item": "h0 in cost", "original": "excluded (cost after first dynamics step)", "ours": "obs_traj[1:]", "match": True},
        ]
    }


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    from hwm_faithful.eval.original_l1_adapter import (
        ORIGINAL_EVAL_L2_CKPT,
        ORIGINAL_L1_CKPT,
        ORIGINAL_L2_YAML,
        l1_tensors_equal,
        load_original_l1_into_ours,
        structural_forward_check,
    )
    from hwm_faithful.losses.level1_objective import Level1Objective
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.training.checkpoint import apply_checkpoint, load_checkpoint

    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)

    equal = l1_tensors_equal(ORIGINAL_L1_CKPT, ORIGINAL_EVAL_L2_CKPT)
    _json(ART / "checkpoint_identity.json", equal)
    print("l1 tensors equal across ckpts", equal["all_equal"], flush=True)

    bundle = load_original_l1_into_ours(device=device)
    torch.manual_seed(0)
    struct = structural_forward_check(
        bundle,
        torch.randn(2, 3, 98, 98, device=device),
        torch.randn(2, 2, device=device),
        torch.randn(4, 2, 2, device=device),
    )
    _json(ART / "structural.json", struct)
    print("structural copy_match", struct["copy_match"], "shapes_ok", struct["shapes_ok"], flush=True)
    if not struct["shapes_ok"]:
        print("STOP: structural mismatch", flush=True)
        sys.exit(2)

    _json(
        ART / "audit.json",
        {
            "original_l1_ckpt": str(ORIGINAL_L1_CKPT),
            "original_eval_l2_ckpt": str(ORIGINAL_EVAL_L2_CKPT),
            "original_eval_config": str(ORIGINAL_L2_YAML),
            "l1_equals_l1_inside_eval_ckpt": equal["all_equal"],
            "target": target_cost_audit(),
            "mppi": mppi_audit(),
            "adapter_copy_match": struct["copy_match"],
        },
    )

    print("offline original-in-adapter", flush=True)
    off_orig = offline_for_model(bundle.ours, device)
    _json(ART / "original_offline.json", off_orig)

    ours_model = Level1WorldModel().to(device).eval()
    obj = Level1Objective().to(device)
    blob = load_checkpoint(OURS_CKPT, map_location=device)
    apply_checkpoint(
        blob, encoder=ours_model.encoder, predictor=ours_model.predictor, idm=obj.idm
    )
    print("offline ours", flush=True)
    off_ours = offline_for_model(ours_model, device)
    _json(ART / "ours_offline.json", off_ours)

    print("planner original through our harness", flush=True)
    plan_orig = run_planner_on_model(bundle.ours, device, n_trials=32, seed=0)
    _json(ART / "original_planner_eval.json", plan_orig)
    orig_slim = planner_metrics(plan_orig)
    print(json.dumps(orig_slim, indent=2), flush=True)
    plots_o = save_traj_plots(plan_orig, ART, "original", n=6)

    print("planner ours re-run", flush=True)
    plan_ours = run_planner_on_model(ours_model, device, n_trials=32, seed=0)
    _json(ART / "ours_planner_eval.json", plan_ours)
    ours_slim = planner_metrics(plan_ours)
    print(json.dumps(ours_slim, indent=2), flush=True)
    plots_u = save_traj_plots(plan_ours, ART, "ours", n=6)

    print("cost geometry original", flush=True)
    cg_orig = cost_geometry(bundle.ours, device)
    print("cost geometry ours", flush=True)
    cg_ours = cost_geometry(ours_model, device)
    _json(ART / "cost_geometry.json", {"original": cg_orig, "ours": cg_ours})
    print("cg orig spearman", cg_orig["spearman_pooled"], "ours", cg_ours["spearman_pooled"], flush=True)

    print("latent vs xy", flush=True)
    lat_orig = latent_vs_xy(bundle.ours, device)
    lat_ours = latent_vs_xy(ours_model, device)
    _json(ART / "latent_vs_xy.json", {"original": lat_orig, "ours": lat_ours})

    print("native original planner", flush=True)
    try:
        native = native_original_planner(device, n_trials=8, seed=0)
    except Exception as exc:
        native = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    _json(ART / "native_original_planner.json", native)
    print(json.dumps({k: native[k] for k in native if k != "trials"}, indent=2, default=str), flush=True)

    summary = {
        "original_planner": orig_slim,
        "ours_planner": ours_slim,
        "native_original": {k: native[k] for k in native if k != "trials"},
        "offline_original": off_orig,
        "offline_ours": off_ours,
        "cost_geometry_original": {k: cg_orig[k] for k in cg_orig if k != "per_state"},
        "cost_geometry_ours": {k: cg_ours[k] for k in cg_ours if k != "per_state"},
        "latent_original": lat_orig,
        "latent_ours": lat_ours,
        "structural": struct,
        "plots": plots_o + plots_u,
    }
    _json(ART / "parity_summary.json", summary)
    print("DONE parity", flush=True)
    sys.exit(0)
