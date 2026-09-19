#!/usr/bin/env python3
"""Post-training M10 evaluation. Does not train, retune MPPI, or write L2 weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path("/storage/scratch1/2/anampally3/hwm-director-antmaze")
ORIG = Path("/storage/scratch1/2/anampally3/hwm-original-repro")
DATA = ORIG / "pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps"
L2_DIR = REPO / "checkpoints/hwm_faithful/l2"
L1_SRC = REPO / "checkpoints/hwm_faithful/l1_rngfix/latest.pt"
ART = REPO / "artifacts/hwm_faithful/l2_eval_m10"

WARMUP_STEPS = 7024
PEAK_LR = 0.017632900482959527 * 128 / 256
EXPECTED_STEPS = 84294
N_BATCHES = 14049


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_default) + "\n")


def _default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _digest_sd(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k]
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _finite_sd(sd: dict) -> bool:
    return all(torch.isfinite(v).all().item() for v in sd.values() if torch.is_tensor(v))


def parse_curves(metrics_path: Path) -> dict:
    rows = []
    with metrics_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"empty metrics {metrics_path}")

    def series(key: str) -> list[float]:
        return [float(r[key]) for r in rows]

    def extrema(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "initial": float(arr[0]),
            "final": float(arr[-1]),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "argmin_step": int(rows[int(arr.argmin())]["step"]),
            "finite": bool(np.isfinite(arr).all()),
        }

    loss = series("loss")
    obs = series("prediction_obs")
    prop = series("prediction_proprio")
    lr = series("lr")
    gn = series("grad_norm")
    l1gn = series("grad_norm_l1")
    nan_inf = any(not math.isfinite(x) for x in loss + obs + prop + gn)
    per_pass = []
    for ep in range(6):
        chunk = [r for r in rows if int(r["epoch"]) == ep]
        if not chunk:
            continue
        per_pass.append(
            {
                "epoch": ep,
                "n": len(chunk),
                "first_step": chunk[0]["step"],
                "last_step": chunk[-1]["step"],
                "loss_mean": float(np.mean([r["loss"] for r in chunk])),
                "loss_final": float(chunk[-1]["loss"]),
                "obs_mean": float(np.mean([r["prediction_obs"] for r in chunk])),
                "obs_final": float(chunk[-1]["prediction_obs"]),
                "prop_mean": float(np.mean([r["prediction_proprio"] for r in chunk])),
                "prop_final": float(chunk[-1]["prediction_proprio"]),
                "lr_first": float(chunk[0]["lr"]),
                "lr_last": float(chunk[-1]["lr"]),
            }
        )
    # Boundary jumps: last of epoch e vs first of e+1
    boundaries = []
    for e in range(5):
        a = [r for r in rows if int(r["epoch"]) == e]
        b = [r for r in rows if int(r["epoch"]) == e + 1]
        if a and b:
            boundaries.append(
                {
                    "from_epoch": e,
                    "loss_end": a[-1]["loss"],
                    "loss_next": b[0]["loss"],
                    "rel_jump": abs(b[0]["loss"] - a[-1]["loss"]) / max(abs(a[-1]["loss"]), 1e-8),
                    "lr_end": a[-1]["lr"],
                    "lr_next": b[0]["lr"],
                }
            )
    warmup_row = next((r for r in rows if int(r["step"]) >= WARMUP_STEPS), None)
    peak_logged = max(lr)
    z_first, z_last = rows[0], rows[-1]
    return {
        "n_logged": len(rows),
        "first_step": rows[0]["step"],
        "last_step": rows[-1]["step"],
        "last_epoch": rows[-1]["epoch"],
        "last_sample_step": rows[-1]["sample_step"],
        "nan_inf": nan_inf,
        "loss": extrema(loss),
        "prediction_obs": extrema(obs),
        "prediction_proprio": extrema(prop),
        "lr_initial": lr[0],
        "lr_peak_logged": peak_logged,
        "lr_final": lr[-1],
        "expected_peak_lr": PEAK_LR,
        "warmup_steps": WARMUP_STEPS,
        "warmup_completed": warmup_row is not None,
        "lr_at_or_after_warmup": None if warmup_row is None else warmup_row["lr"],
        "grad_norm_max": float(max(gn)),
        "grad_norm_l1_max": float(max(l1gn)),
        "posterior_std_grad_max": float(max(r.get("posterior_std_grad_abs_sum", 0.0) for r in rows)),
        "posterior_mu_grad_min": float(min(r.get("posterior_mu_grad_abs_sum", 0.0) for r in rows)),
        "per_pass": per_pass,
        "pass_boundaries": boundaries,
        "z_first": {k: z_first[k] for k in z_first if k.startswith("z_") or k.startswith("mu_") or k.startswith("std_")},
        "z_last": {k: z_last[k] for k in z_last if k.startswith("z_") or k.startswith("mu_") or k.startswith("std_")},
        "residual_first": rows[0].get("residual_abs_mean"),
        "residual_last": rows[-1].get("residual_abs_mean"),
    }


def inspect_checkpoint(l2_path: Path, l1_path: Path) -> dict:
    from hwm_faithful.training.checkpoint import load_checkpoint
    from hwm_faithful.training.l2_checkpoint import load_l2_checkpoint
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.level2.world_model import Level2WorldModel
    from hwm_faithful.level2.freeze import freeze_module
    from hwm_faithful.models.visual_encoder import count_trainable_parameters

    l1_blob = load_checkpoint(l1_path, map_location="cpu")
    l2_blob = load_l2_checkpoint(l2_path, map_location="cpu")
    src_e = _digest_sd(l1_blob["encoder"])
    src_p = _digest_sd(l1_blob["predictor"])
    ck_e = _digest_sd(l2_blob["l1_encoder"])
    ck_p = _digest_sd(l2_blob["l1_predictor"])
    extra = l2_blob.get("extra") or {}
    l1 = Level1WorldModel()
    l2 = Level2WorldModel()
    l1.encoder.load_state_dict(l2_blob["l1_encoder"], strict=True)
    l1.predictor.load_state_dict(l2_blob["l1_predictor"], strict=True)
    l2.posterior.load_state_dict(l2_blob["l2_posterior"], strict=True)
    l2.predictor.load_state_dict(l2_blob["l2_predictor"], strict=True)
    freeze_module(l1)
    opt = l2_blob.get("optimizer") or {}
    n_groups = len(opt.get("param_groups", [])) if isinstance(opt, dict) else 0
    n_opt_params = 0
    if isinstance(opt, dict):
        for g in opt.get("param_groups", []):
            n_opt_params += len(g.get("params", []))
    sched = l2_blob.get("scheduler") or {}
    return {
        "l2_path": str(l2_path),
        "format": l2_blob.get("format"),
        "epoch": l2_blob.get("epoch"),
        "global_step": l2_blob.get("global_step"),
        "sample_step": l2_blob.get("sample_step"),
        "seed": l2_blob.get("seed"),
        "has_posterior": "l2_posterior" in l2_blob,
        "has_predictor": "l2_predictor" in l2_blob,
        "has_action_encoder": any(
            k.startswith("action_encoder") for k in l2_blob["l2_predictor"]
        ),
        "has_optimizer": bool(opt),
        "optimizer_n_groups": n_groups,
        "optimizer_n_params": n_opt_params,
        "has_scheduler": bool(sched),
        "scheduler": {
            k: sched.get(k)
            for k in ("schedule", "base_lr", "batch_size", "epochs", "batch_steps", "last_lr")
        },
        "l1_source_meta": extra.get("l1_source"),
        "l1_encoder_sha_src": src_e,
        "l1_predictor_sha_src": src_p,
        "l1_encoder_sha_l2ckpt": ck_e,
        "l1_predictor_sha_l2ckpt": ck_p,
        "l1_encoder_match": src_e == ck_e,
        "l1_predictor_match": src_p == ck_p,
        "extra_encoder_sha": extra.get("l1_encoder_sha256"),
        "extra_predictor_sha": extra.get("l1_predictor_sha256"),
        "all_l1_finite": _finite_sd(l2_blob["l1_encoder"]) and _finite_sd(l2_blob["l1_predictor"]),
        "all_l2_finite": _finite_sd(l2_blob["l2_posterior"]) and _finite_sd(l2_blob["l2_predictor"]),
        "l1_trainable": count_trainable_parameters(l1),
        "l2_trainable": count_trainable_parameters(l2),
        "expected_passes_done": int(l2_blob.get("epoch", -1)) == 5
        and int(l2_blob.get("sample_step", -1)) == 10789632,
    }


def load_models(l2_path: Path, device: torch.device):
    from hwm_faithful.training.l2_checkpoint import load_l2_checkpoint
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.level2.world_model import Level2WorldModel
    from hwm_faithful.level2.freeze import freeze_module

    blob = load_l2_checkpoint(l2_path, map_location=device)
    l1 = Level1WorldModel().to(device)
    l2 = Level2WorldModel().to(device)
    l1.encoder.load_state_dict(blob["l1_encoder"])
    l1.predictor.load_state_dict(blob["l1_predictor"])
    l2.posterior.load_state_dict(blob["l2_posterior"])
    l2.predictor.load_state_dict(blob["l2_predictor"])
    freeze_module(l1)
    l1.eval()
    l2.eval()
    return l1, l2, blob


def _mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).pow(2).mean().item())


@torch.no_grad()
def run_offline(l1, l2, device: torch.device, n_batches: int = 16, batch_size: int = 16) -> dict:
    from hwm_faithful.training.dataset import make_level2_loader
    from hwm_faithful.training.l2_config import Level2TrainConfig
    from hwm_faithful.models.conv_predictor import split_fused
    from hwm_faithful.shapes import VISUAL_CHANNELS, Z_DIM

    cfg = Level2TrainConfig(
        data_path=str(DATA / "data.p"),
        images_path=str(DATA / "images.npy"),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        require_25maps=True,
    )
    # Held-out tail of the 25-map corpus (train used the full shuffled set;
    # this is a deterministic later-window diagnostic, not a leaked val split).
    from hwm_faithful.training.dataset import build_l2_offline_dataset, Level2WindowDataset

    ds = Level2WindowDataset(build_l2_offline_dataset(cfg))
    n = len(ds)
    need = n_batches * batch_size
    start = max(0, n - need)
    idxs = list(range(start, start + need))

    vis_pred = [[] for _ in range(6)]
    vis_nc = [[] for _ in range(6)]
    pr_pred = [[] for _ in range(6)]
    pr_nc = [[] for _ in range(6)]
    fused_pred = [[] for _ in range(6)]
    fused_nc = [[] for _ in range(6)]
    zs = []
    stds = []
    resid = []
    spread_vis = []
    spread_pr = []
    spread_fused = []
    zero_resid = []
    finite_ok = True

    for b in range(n_batches):
        sl = idxs[b * batch_size : (b + 1) * batch_size]
        items = [ds[i] for i in sl]
        images = torch.stack([x["images"] for x in items], 0).to(device).transpose(0, 1)
        proprio = torch.stack([x["proprio"] for x in items], 0).to(device).transpose(0, 1)
        chunks = torch.stack([x["action_chunks"] for x in items], 0).to(device).transpose(0, 1)
        enc = l1.encode_sequence(images, proprio)
        h_gt = enc.fused
        post = l2.posterior.encode_sequence(chunks)
        rolled = l2.predictor.rollout(h_gt[0], post.z)
        if not (
            torch.isfinite(rolled.fused).all()
            and torch.isfinite(post.z).all()
            and torch.isfinite(post.std).all()
        ):
            finite_ok = False
        obs_gt, pr_gt = split_fused(h_gt)
        obs_pr, pr_pr = split_fused(rolled.fused)
        for h in range(1, 7):
            vis_pred[h - 1].append(_mse(obs_pr[h], obs_gt[h]))
            vis_nc[h - 1].append(_mse(obs_gt[0], obs_gt[h]))
            pr_pred[h - 1].append(_mse(pr_pr[h], pr_gt[h]))
            pr_nc[h - 1].append(_mse(pr_gt[0], pr_gt[h]))
            fused_pred[h - 1].append(_mse(rolled.fused[h], h_gt[h]))
            fused_nc[h - 1].append(_mse(h_gt[0], h_gt[h]))
        zs.append(post.z.reshape(-1, Z_DIM).cpu())
        stds.append(post.std.reshape(-1, Z_DIM).cpu())
        one = l2.predictor(h_gt[0], post.z[0])
        resid.append(float((one.fused - h_gt[0]).abs().mean().item()))
        # Action sensitivity: same h0, different z from the 6 chunks + a zero z
        hs = []
        for t in range(6):
            hs.append(l2.predictor(h_gt[0], post.z[t]).fused)
        hs.append(l2.predictor(h_gt[0], torch.zeros_like(post.z[0])).fused)
        stack = torch.stack(hs, 0)  # [7, B, 18, 43, 43]
        spread_fused.append(float(stack.std(dim=0, unbiased=False).mean().item()))
        spread_vis.append(float(stack[:, :, :VISUAL_CHANNELS].std(0, unbiased=False).mean().item()))
        spread_pr.append(float(stack[:, :, VISUAL_CHANNELS:].std(0, unbiased=False).mean().item()))
        zero_resid.append(float((hs[-1] - h_gt[0]).abs().mean().item()))

    z_all = torch.cat(zs, 0)
    std_all = torch.cat(stds, 0)
    dim_std = z_all.std(0, unbiased=False)
    horizons = {}
    for h in range(6):
        vp = float(np.mean(vis_pred[h]))
        vn = float(np.mean(vis_nc[h]))
        pp = float(np.mean(pr_pred[h]))
        pn = float(np.mean(pr_nc[h]))
        fp = float(np.mean(fused_pred[h]))
        fn = float(np.mean(fused_nc[h]))
        horizons[str(h + 1)] = {
            "coarse_h": h + 1,
            "primitive_h": 10 * (h + 1),
            "visual_mse": vp,
            "visual_mse_no_change": vn,
            "visual_improve": vn / max(vp, 1e-12),
            "proprio_mse": pp,
            "proprio_mse_no_change": pn,
            "proprio_improve": pn / max(pp, 1e-12),
            "fused_mse": fp,
            "fused_mse_no_change": fn,
            "fused_improve": fn / max(fp, 1e-12),
        }
    return {
        "n_batches": n_batches,
        "batch_size": batch_size,
        "held_out_start_index": start,
        "finite": finite_ok,
        "one_step": horizons["1"],
        "multi_step": horizons,
        "residual_abs_mean": float(np.mean(resid)),
        "zero_z_residual_abs_mean": float(np.mean(zero_resid)),
        "spread_fused": float(np.mean(spread_fused)),
        "spread_visual": float(np.mean(spread_vis)),
        "spread_proprio": float(np.mean(spread_pr)),
        "z": {
            "n": int(z_all.shape[0]),
            "mean": z_all.mean(0).tolist(),
            "std": dim_std.tolist(),
            "norm_mean": float(z_all.norm(dim=-1).mean().item()),
            "frac_dims_std_lt_1e-3": float((dim_std < 1e-3).float().mean().item()),
            "frac_near_zero_values": float((z_all.abs() < 1e-3).float().mean().item()),
            "finite": bool(torch.isfinite(z_all).all()),
            "corr": torch.corrcoef(z_all.T).tolist() if z_all.shape[0] > 8 else None,
        },
        "posterior_std": {
            "mean": std_all.mean(0).tolist(),
            "std": std_all.std(0, unbiased=False).tolist(),
            "overall_mean": float(std_all.mean().item()),
            "finite": bool(torch.isfinite(std_all).all()),
        },
    }


@torch.no_grad()
def run_pih_smoke(l1, l2, device: torch.device, n: int = 16) -> dict:
    from hwm_faithful.planning.config import Level1MPPIConfig, Level2MPPIConfig
    from hwm_faithful.planning.hierarchical_planner import HierarchicalPlanner
    from hwm_faithful.training.dataset import make_level2_loader
    from hwm_faithful.training.l2_config import Level2TrainConfig
    from hwm_faithful.data.normalizer import ACTION_MEAN, ACTION_STD
    from hwm_faithful.models.conv_predictor import split_fused

    cfg = Level2TrainConfig(
        data_path=str(DATA / "data.p"),
        images_path=str(DATA / "images.npy"),
        batch_size=n,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=False,
        require_25maps=True,
        max_windows=n + 8,
    )
    batch = next(iter(make_level2_loader(cfg)))
    images = batch["images"].to(device).transpose(0, 1)
    proprio = batch["proprio"].to(device).transpose(0, 1)
    enc = l1.encode_sequence(images, proprio)
    h0 = enc.fused[0]
    goal = enc.visual[-1]
    l1_cfg = Level1MPPIConfig(num_samples=64, noise_sigma=5.0, lambda_=0.0025)
    l2_cfg = Level2MPPIConfig(num_samples=128, noise_sigma=10.0, lambda_=0.0025)
    planner = HierarchicalPlanner(
        l1.predictor,
        l2.predictor,
        l1_cfg,
        l2_cfg,
        action_mean=ACTION_MEAN.to(device),
        action_std=ACTION_STD.to(device),
    )
    out = planner.plan(h0, goal, l2_horizon=8, l1_horizon=10)
    init_c = out.level2.diagnostics["initial_exec_cost"].detach().cpu()
    opt_c = out.level2.diagnostics["optimized_exec_cost"].detach().cpu()
    costs = out.level2.cost.detach().cpu()
    sampled = []
    for d in out.level2.diagnostics["per_env"]:
        sc = d["sampled_costs"].detach().float().cpu()
        sampled.append({"mean": float(sc.mean()), "std": float(sc.std(unbiased=False)), "range": float(sc.max() - sc.min())})
    z = out.level2.z_sequence
    return {
        "n": n,
        "l1_horizon": int(out.diagnostics["l1_horizon"]),
        "handoff": out.diagnostics["handoff"],
        "l1_target_excludes_proprio": out.diagnostics["l1_target_excludes_proprio"],
        "l1_target_is_pred_obs_1": bool(
            torch.allclose(out.l1_target, out.level2.predicted_visual[1])
        ),
        "posterior_used": out.diagnostics["posterior_used"],
        "finite_z": bool(torch.isfinite(z).all()),
        "finite_pred": bool(torch.isfinite(out.level2.predicted_H).all()),
        "finite_l1_actions": bool(torch.isfinite(out.level1.action_sequence).all()),
        "cost_mean": float(costs.mean()),
        "cost_std": float(costs.std(unbiased=False)),
        "cost_range": float(costs.max() - costs.min()),
        "frac_refinement_reduces": float((opt_c < init_c).float().mean()),
        "z_norm_mean": float(z.norm(dim=-1).mean()),
        "sampled_cost_stats": sampled[:4],
        "mean_sampled_range": float(np.mean([s["range"] for s in sampled])),
        "flat_costs": bool(np.mean([s["range"] for s in sampled]) < 1e-6),
    }


DIFFICULTY = {
    "medium": {
        "l1_k": 500,
        "l2_k": 2000,
        "max_plan_length_l2": 35,
        "l1_max_plan_length": 50,
        "n_steps": 500,
        "final_trans_steps": 15,
    },
    "hard": {
        "l1_k": 1000,
        "l2_k": 4000,
        "max_plan_length_l2": 47,
        "l1_max_plan_length": 50,
        "n_steps": 500,
        "final_trans_steps": 15,
    },
}


@torch.no_grad()
def run_hierarchy(
    l1,
    l2,
    device: torch.device,
    *,
    difficulty: str,
    n_envs: int,
    start_index: int = 0,
) -> dict:
    from hwm_faithful.data.env import (
        DiverseMazeEnvAdapter,
        encode_goal,
        load_starts_targets,
        success_from_distance,
    )
    from hwm_faithful.data.normalizer import ACTION_MEAN, ACTION_STD
    from hwm_faithful.planning.config import Level1MPPIConfig, Level2MPPIConfig
    from hwm_faithful.planning.hierarchical_planner import HierarchicalPlanner
    from hwm_faithful.planning.level2_planner import l2_env_plan_size

    spec = DIFFICULTY[difficulty]
    trials = load_starts_targets(difficulty=difficulty)
    n_envs = min(n_envs, len(trials) - start_index)
    replan = 4
    stage1 = min(
        spec["n_steps"] - spec["final_trans_steps"],
        spec["max_plan_length_l2"] * 10,
    )
    records = []
    t0 = time.time()
    n_fail = 0
    n_nan = 0
    pin_start_errs = []
    pin_target_errs = []
    for i in range(n_envs):
        idx = start_index + i
        adapter = DiverseMazeEnvAdapter.from_stored_trial(
            difficulty=difficulty, trial_index=idx
        )
        obs = adapter.reset()
        stored = trials.trial(idx)
        stored_start = np.asarray(stored["start"], dtype=np.float64).reshape(-1)[:2]
        stored_target = np.asarray(stored["target"], dtype=np.float64).reshape(-1)[:2]
        start_err = float(np.linalg.norm(obs.xy - stored_start))
        target_err = float(np.linalg.norm(obs.goal_xy - stored_target))
        pin_start_errs.append(start_err)
        pin_target_errs.append(target_err)
        if start_err > 1e-5 or target_err > 1e-5:
            adapter.close()
            raise RuntimeError(
                f"unpinned official {difficulty} trial {idx}: "
                f"start_err={start_err:.6g} target_err={target_err:.6g} "
                f"runtime_start={obs.xy.tolist()} stored_start={stored_start.tolist()} "
                f"runtime_target={obs.goal_xy.tolist()} stored_target={stored_target.tolist()}"
            )
        l1_cfg = Level1MPPIConfig(
            num_samples=spec["l1_k"], noise_sigma=5.0, lambda_=0.0025
        )
        l2_cfg = Level2MPPIConfig(
            num_samples=spec["l2_k"],
            noise_sigma=10.0,
            lambda_=0.0025,
            min_plan_length=3,
            max_plan_length=spec["max_plan_length_l2"],
        )
        planner = HierarchicalPlanner(
            l1.predictor,
            l2.predictor,
            l1_cfg,
            l2_cfg,
            action_mean=ACTION_MEAN.to(device),
            action_std=ACTION_STD.to(device),
        )
        goal_v = encode_goal(
            l1.encoder, obs.goal_image.unsqueeze(0).to(device)
        )
        start_xy = obs.xy.copy()
        goal_xy = obs.goal_xy.copy()
        d0 = float(np.linalg.norm(start_xy - goal_xy))
        finite = True
        success_step = None
        last_h_plan = None
        last_l1_plan = None
        n_plans = 0
        xy_traj = [start_xy.tolist()]
        try:
            for step in range(stage1):
                if step % replan == 0:
                    img = obs.image.unsqueeze(0).to(device)
                    pr = obs.proprio.unsqueeze(0).to(device)
                    h0 = l1.encoder(img, pr).fused
                    t2 = l2_env_plan_size(
                        step,
                        max_plan_length=spec["max_plan_length_l2"],
                        min_plan_length=3,
                        step_skip=10,
                    )
                    last_h_plan = planner.plan(h0, goal_v, l2_horizon=t2, l1_horizon=10)
                    n_plans += 1
                    if not (
                        torch.isfinite(last_h_plan.level1.action_sequence).all()
                        and torch.isfinite(last_h_plan.level2.z_sequence).all()
                    ):
                        finite = False
                        n_nan += 1
                        break
                a = last_h_plan.level1.action_sequence[0, step % replan]
                obs = adapter.step_raw(a)
                xy_traj.append(obs.xy.tolist())
                if success_from_distance(obs.xy, goal_xy) and success_step is None:
                    success_step = step + 1
                    break
            if finite and success_step is None:
                planner.l1_planner.reset()
                for step in range(spec["final_trans_steps"]):
                    if step % replan == 0:
                        img = obs.image.unsqueeze(0).to(device)
                        pr = obs.proprio.unsqueeze(0).to(device)
                        h0 = l1.encoder(img, pr).fused
                        horizon = min(spec["n_steps"] - step, spec["l1_max_plan_length"])
                        last_l1_plan = planner.plan_final_transition(
                            h0, goal_v, horizon=horizon
                        )
                        n_plans += 1
                        if not torch.isfinite(last_l1_plan.action_sequence).all():
                            finite = False
                            n_nan += 1
                            break
                    a = last_l1_plan.action_sequence[0, step % replan]
                    obs = adapter.step_raw(a)
                    xy_traj.append(obs.xy.tolist())
                    if success_from_distance(obs.xy, goal_xy) and success_step is None:
                        success_step = stage1 + step + 1
                        break
        except Exception as exc:
            finite = False
            n_fail += 1
            records.append(
                {
                    "index": idx,
                    "error": f"{type(exc).__name__}: {exc}",
                    "success": False,
                    "finite": False,
                }
            )
            adapter.close()
            print(f"{difficulty} {idx} FAIL {exc}", flush=True)
            continue
        d1 = float(np.linalg.norm(obs.xy - goal_xy))
        rec = {
            "index": idx,
            "start_xy": start_xy.tolist(),
            "target_xy": goal_xy.tolist(),
            "initial_distance": d0,
            "final_distance": d1,
            "success": success_step is not None,
            "success_step": success_step,
            "n_env_steps": len(xy_traj) - 1,
            "n_plans": n_plans,
            "finite": finite,
            "turns": trials.trial(idx).get("turns"),
            "block_dist": trials.trial(idx).get("block_dist"),
            "stored_start_xy": stored_start.tolist(),
            "stored_target_xy": stored_target.tolist(),
            "start_mismatch": start_err,
            "target_mismatch": target_err,
        }
        records.append(rec)
        adapter.close()
        print(
            f"{difficulty} {idx}/{start_index+n_envs-1} succ={rec['success']} "
            f"d0={d0:.3f} d1={d1:.3f} steps={rec['n_env_steps']} finite={finite}",
            flush=True,
        )

    succ = [r for r in records if r.get("success")]
    dists = [r["final_distance"] for r in records if "final_distance" in r]
    payload = {
        "difficulty": difficulty,
        "n_envs": n_envs,
        "start_index": start_index,
        "protocol": {
            "stage1_steps": stage1,
            "stage2_steps": spec["final_trans_steps"],
            "replan_every": replan,
            "action_repeat": 4,
            "l1_k": spec["l1_k"],
            "l2_k": spec["l2_k"],
            "max_plan_length_l2": spec["max_plan_length_l2"],
            "success_distance": 0.5,
            "l1_stage1_horizon": 10,
            "l1_stage2_horizon": spec["l1_max_plan_length"],
        },
        "success_rate": len(succ) / max(len(records), 1),
        "n_success": len(succ),
        "n_fail_exception": n_fail,
        "n_nan": n_nan,
        "mean_final_distance": float(np.mean(dists)) if dists else None,
        "median_final_distance": float(np.median(dists)) if dists else None,
        "mean_success_step": float(np.mean([r["success_step"] for r in succ])) if succ else None,
        "elapsed_s": time.time() - t0,
        "starts_targets_matched": bool(
            pin_start_errs
            and max(pin_start_errs) <= 1e-5
            and max(pin_target_errs) <= 1e-5
        ),
        "start_mismatch_max": float(max(pin_start_errs)) if pin_start_errs else None,
        "start_mismatch_mean": float(np.mean(pin_start_errs)) if pin_start_errs else None,
        "target_mismatch_max": float(max(pin_target_errs)) if pin_target_errs else None,
        "target_mismatch_mean": float(np.mean(pin_target_errs)) if pin_target_errs else None,
        "records": records,
    }
    return payload


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=("curves", "integrity", "offline", "pih-smoke", "hierarchy", "all"))
    p.add_argument("--l2-checkpoint", default=str(L2_DIR / "latest.pt"))
    p.add_argument("--l1-checkpoint", default=str(L1_SRC))
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", default=str(ART))
    p.add_argument("--difficulty", default="medium")
    p.add_argument("--n-envs", type=int, default=40)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--n-batches", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode in ("curves", "all"):
        curves = parse_curves(L2_DIR / "metrics.jsonl")
        _json(out / "curves.json", curves)
        print(json.dumps({"curves": {k: curves[k] for k in curves if k not in ("z_first", "z_last", "per_pass", "pass_boundaries")}}, indent=2), flush=True)

    if args.mode in ("integrity", "all"):
        integ = inspect_checkpoint(Path(args.l2_checkpoint), Path(args.l1_checkpoint))
        _json(out / "integrity.json", integ)
        print(json.dumps(integ, indent=2, default=str), flush=True)

    if args.mode in ("offline", "pih-smoke", "hierarchy", "all"):
        device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
        if args.device == "cuda" and device.type != "cuda":
            print("BLOCKER: cuda requested but unavailable", file=sys.stderr)
            return 2
        l1, l2, blob = load_models(Path(args.l2_checkpoint), device)
        print(f"loaded L2 epoch={blob['epoch']} step={blob['global_step']} sample={blob['sample_step']} device={device}", flush=True)

        if args.mode in ("offline", "all"):
            off = run_offline(l1, l2, device, n_batches=args.n_batches, batch_size=args.batch_size)
            _json(out / "offline_fh.json", off)
            print(json.dumps({k: off[k] for k in off if k not in ("z", "posterior_std", "multi_step")}, indent=2), flush=True)
            print("multi_step", json.dumps(off["multi_step"], indent=2), flush=True)

        if args.mode in ("pih-smoke", "all"):
            smoke = run_pih_smoke(l1, l2, device)
            _json(out / "pih_smoke.json", smoke)
            print(json.dumps(smoke, indent=2, default=str), flush=True)

        if args.mode in ("hierarchy", "all"):
            hier = run_hierarchy(
                l1, l2, device,
                difficulty=args.difficulty,
                n_envs=args.n_envs,
                start_index=args.start_index,
            )
            _json(out / f"hierarchy_{args.difficulty}.json", hier)
            brief = {k: hier[k] for k in hier if k != "records"}
            print(json.dumps(brief, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
