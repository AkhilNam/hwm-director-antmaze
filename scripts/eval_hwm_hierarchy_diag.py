#!/usr/bin/env python3
"""Paired original-vs-faithful hierarchy diagnosis on pinned medium trials.

Does not retrain, retune MPPI, or touch src/hwm_director/.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path("/storage/scratch1/2/anampally3/hwm-director-antmaze")
ORIG = Path("/storage/scratch1/2/anampally3/hwm-original-repro")
L2_CKPT = REPO / "checkpoints/hwm_faithful/l2/latest.pt"
ORIG_CKPT = ORIG / "pldm/pretrained/load_from_l1248-seed248_epoch=5_sample_step=10789632.ckpt"
YAML = ORIG / "pldm/configs/diverse_maze/icml/large_diverse_25maps_l2.yaml"
ART_DEFAULT = REPO / "artifacts/hwm_faithful/hierarchy_diag"

# Official original medium success from planning_l2_mpc_report (40 trials).
ORIGINAL_MEDIUM_SUCCESS = [
    1, 1, 1, 1, 1, 1, 0, 1, 0, 1,
    1, 1, 1, 1, 0, 1, 1, 0, 1, 1,
    0, 0, 1, 1, 1, 1, 0, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
]
# Faithful hierarchy job 13264568.
OURS_MEDIUM_SUCCESS = [
    1, 0, 0, 0, 1, 0, 1, 1, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 0, 0, 1, 0, 0, 0,
    1, 1, 0, 0, 0, 0, 0, 0, 0, 1,
]
# Mix: both-succeed, orig-only long-range, orig-only nearby, near-miss (2).
SELECTED_TRIALS = [0, 1, 2, 4, 5, 9, 11, 16, 23, 28, 31, 32, 33, 36, 37, 39]
COST_GEO_TRIALS = {0, 2, 32}
REPLAN = 4
L1_HORIZON = 10
STAGE2 = 15
N_STEPS = 500
T2MAX_MED = 35
SUCCESS_D = 0.5


def _json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_default))


def _default(obj: Any):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    raise TypeError(type(obj))


def _finite(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def _mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).pow(2).mean().item())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def bucket_dist(d: float | None) -> str:
    if d is None or not math.isfinite(d):
        return "unknown"
    if d <= 0.25:
        return "very_local"
    if d <= 0.5:
        return "local"
    if d <= 0.75:
        return "medium_local"
    if d <= 1.0:
        return "edge_l1"
    return "too_far"


def select_trial_specs() -> dict:
    from hwm_faithful.data.env import load_starts_targets

    trials = load_starts_targets(difficulty="medium")
    rows = []
    for i in SELECTED_TRIALS:
        t = trials.trial(i)
        start = np.asarray(t["start"], dtype=np.float64).reshape(-1)
        target = np.asarray(t["target"], dtype=np.float64).reshape(-1)
        d0 = float(np.linalg.norm(start[:2] - target[:2]))
        os_ = int(ORIGINAL_MEDIUM_SUCCESS[i])
        us = int(OURS_MEDIUM_SUCCESS[i])
        if os_ and us:
            tag = "both_succeed"
        elif os_ and not us:
            tag = "orig_succ_ours_fail"
        elif (not os_) and us:
            tag = "ours_succ_orig_fail"
        else:
            tag = "both_fail"
        rows.append(
            {
                "index": i,
                "start_xy": start[:2].tolist(),
                "target_xy": target[:2].tolist(),
                "d0": d0,
                "turns": t.get("turns"),
                "block_dist": t.get("block_dist"),
                "map_layout": t.get("map_layout"),
                "original_success": os_,
                "ours_success_m10": us,
                "tag": tag,
                "near_miss_m10": bool(i == 2),
                "long_range": bool(d0 >= 5.0),
            }
        )
    return {
        "difficulty": "medium",
        "starts_targets": str(trials.path),
        "n_selected": len(rows),
        "selected": rows,
        "original_success_vector": ORIGINAL_MEDIUM_SUCCESS,
        "ours_m10_success_vector": OURS_MEDIUM_SUCCESS,
        "note": "Starts/targets are official stored medium trials; both models re-pin the same index.",
    }


def _mujoco_sim(env):
    x = env
    for _ in range(10):
        if x is None:
            return None
        if hasattr(x, "sim") and hasattr(x.sim, "get_state"):
            return x.sim
        x = getattr(x, "env", None) or getattr(x, "unwrapped", None)
    return None


def snapshot_env(env) -> Any:
    sim = _mujoco_sim(env)
    if sim is None:
        return None
    return sim.get_state()


def restore_env(env, state) -> bool:
    if state is None:
        return False
    sim = _mujoco_sim(env)
    if sim is None:
        return False
    sim.set_state(state)
    sim.forward()
    return True


def _set_xy(env, xy: np.ndarray) -> bool:
    sim = _mujoco_sim(env)
    if sim is None:
        return False
    st = sim.get_state()
    qpos = np.array(st.qpos, copy=True)
    qpos[0] = float(xy[0])
    qpos[1] = float(xy[1])
    st.qpos[:] = qpos
    sim.set_state(st)
    sim.forward()
    return True


@torch.no_grad()
def approx_subgoal_xy(
    adapter,
    encode_visual_fn,
    target_visual: torch.Tensor,
    current_xy: np.ndarray,
    device: torch.device,
) -> dict:
    """Nearest rendered local candidate. Approximation, not exact inversion."""
    radii = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    snap = snapshot_env(adapter.env)
    if snap is None:
        return {
            "approx": True,
            "method": "unavailable_no_mujoco_state",
            "subgoal_xy": None,
            "subgoal_dist": None,
            "nn_visual_mse": None,
            "bucket": "unknown",
        }
    best = None
    tgt = target_visual.detach()
    if tgt.ndim == 3:
        tgt = tgt.unsqueeze(0)
    try:
        for r in radii:
            offs = [(0.0, 0.0)] if r == 0.0 else [
                (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
                for a in angles
            ]
            for dx, dy in offs:
                xy = np.array([current_xy[0] + dx, current_xy[1] + dy], dtype=np.float64)
                if not _set_xy(adapter.env, xy):
                    continue
                vis = encode_visual_fn(device)
                err = _mse(vis, tgt)
                if best is None or err < best[0]:
                    best = (err, xy.copy(), float(np.linalg.norm(xy - current_xy)))
    finally:
        restore_env(adapter.env, snap)
    if best is None:
        return {
            "approx": True,
            "method": "local_render_nn_failed",
            "subgoal_xy": None,
            "subgoal_dist": None,
            "nn_visual_mse": None,
            "bucket": "unknown",
        }
    dist = best[2]
    return {
        "approx": True,
        "method": "local_render_nn_grid",
        "subgoal_xy": best[1].tolist(),
        "subgoal_dist": dist,
        "nn_visual_mse": best[0],
        "bucket": bucket_dist(dist),
        "on_grid_boundary": bool(dist >= 1.99),
    }


def load_ours(device: torch.device):
    from hwm_faithful.training.l2_checkpoint import load_l2_checkpoint
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.level2.world_model import Level2WorldModel
    from hwm_faithful.level2.freeze import freeze_module

    blob = load_l2_checkpoint(L2_CKPT, map_location=device)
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


def load_original_train_cfg():
    sys.path.insert(0, str(ORIG))
    os.chdir(str(ORIG / "pldm"))
    from pldm.configs import omegaconf_parse_files_vals
    from pldm.train import TrainConfig

    probe = ORIG / "pldm_envs/diverse_maze/datasets/maze2d_large_diverse_probe"
    values = [
        "eval_only=true",
        "load_l1_only=false",
        "wandb=false",
        f"root_path={ORIG}",
        f"load_checkpoint_path={ORIG_CKPT}",
        f"data.d4rl_config.path={probe}/data.p",
        f"data.d4rl_config.images_path={probe}/images.npy",
        "compile_model=false",
        "data.num_workers=0",
        "data.d4rl_config.num_workers=0",
    ]
    return omegaconf_parse_files_vals(TrainConfig, [str(YAML)], values)


def load_original_model(device: torch.device):
    from pldm.models.hjepa import HJEPA
    from hwm_faithful.data.env import make_original_normalizer

    cfg = load_original_train_cfg()
    normalizer = make_original_normalizer()
    model = HJEPA(
        cfg.hjepa,
        input_dim=(3, 98, 98),
        normalizer=normalizer,
        ppos_dim=0,
        pvel_dim=2,
        loc_dim=0,
    )
    ckpt = torch.load(ORIG_CKPT, map_location="cpu")
    sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    res = model.load_state_dict(sd, strict=False)
    if res.unexpected_keys:
        raise RuntimeError(f"unexpected original keys: {res.unexpected_keys[:20]}")
    model.to(device)
    model.eval()
    return model, normalizer, cfg, list(res.missing_keys)


def medium_h_config(train_cfg):
    from pldm.evaluation.evaluator import Evaluator

    h = train_cfg.eval_cfg.h_d4rl_planning
    med = h.medium
    l1 = Evaluator._merge_dataclass_overrides(h.level1, med.level1)
    l2 = Evaluator._merge_dataclass_overrides(h.level2, med.level2)
    l2 = dataclasses.replace(l2, max_plan_length=int(med.max_plan_length_l2))
    l1 = dataclasses.replace(l1, max_plan_length=int(med.max_plan_length))
    return dataclasses.replace(
        h,
        n_envs=1,
        n_steps=int(med.n_steps),
        level1=l1,
        level2=l2,
        set_start_target_path=med.set_start_target_path,
        plot_every=med.plot_every,
        visualize_planning=False,
        env_name="maze2d_large_diverse",
    )


def build_original_h_planner(model, normalizer, mpc_config):
    from pldm.planning.mpc import MPCEvaluator

    class Factory(MPCEvaluator):
        def __init__(self):
            self.config = mpc_config
            self.model = model
            self.normalizer = normalizer
            self.prober = None
            self.prober_l2 = None
            self.quick_debug = False
            self.prefix = "diag"
            self.pixel_mapper = None
            self.device = next(model.parameters()).device
            self.image_based = True
            self.hierarchical = True
            self.l2_use_latent_mean_std = False

    fac = Factory()
    planner = fac._construct_h_planner(n_envs=1)
    return fac, planner


def cost_stats(costs: torch.Tensor) -> dict:
    c = costs.detach().float().reshape(-1).cpu()
    return {
        "mean": float(c.mean()),
        "std": float(c.std(unbiased=False)) if c.numel() > 1 else 0.0,
        "min": float(c.min()),
        "max": float(c.max()),
        "range": float(c.max() - c.min()),
        "median": float(c.median()),
        "best_vs_median": float(c.median() - c.min()),
        "n": int(c.numel()),
        "finite": bool(torch.isfinite(c).all()),
    }


def l2_horizon(env_step: int) -> int:
    from hwm_faithful.planning.level2_planner import l2_env_plan_size

    return l2_env_plan_size(
        env_step, max_plan_length=T2MAX_MED, min_plan_length=3, step_skip=10
    )


def run_ours_trial(l1, l2, device, trial_index: int, do_cost_geo: bool) -> dict:
    from hwm_faithful.data.env import DiverseMazeEnvAdapter, encode_goal, success_from_distance
    from hwm_faithful.data.normalizer import ACTION_MEAN, ACTION_STD
    from hwm_faithful.planning.config import Level1MPPIConfig, Level2MPPIConfig
    from hwm_faithful.planning.hierarchical_planner import HierarchicalPlanner
    from hwm_faithful.models.conv_predictor import split_fused

    adapter = DiverseMazeEnvAdapter.from_stored_trial(difficulty="medium", trial_index=trial_index)
    obs = adapter.reset()
    start_xy = obs.xy.copy()
    goal_xy = obs.goal_xy.copy()
    start_xy_chk = np.asarray(start_xy)
    goal_xy_chk = np.asarray(goal_xy)
    planner = HierarchicalPlanner(
        l1.predictor,
        l2.predictor,
        Level1MPPIConfig(num_samples=500, noise_sigma=5.0, lambda_=0.0025),
        Level2MPPIConfig(num_samples=2000, noise_sigma=10.0, lambda_=0.0025, max_plan_length=T2MAX_MED),
        action_mean=ACTION_MEAN.to(device),
        action_std=ACTION_STD.to(device),
    )
    goal_v = encode_goal(l1.encoder, obs.goal_image.unsqueeze(0).to(device))
    stage1 = min(N_STEPS - STAGE2, T2MAX_MED * 10)
    steps_log: list[dict] = []
    cost_geo = None
    success_step = None
    last = None
    h0_first = None

    def encode_now(o):
        return l1.encoder(o.image.unsqueeze(0).to(device), o.proprio.unsqueeze(0).to(device))

    def encode_visual_fn(_dev):
        o = adapter._read(adapter.env.get_obs(), info=adapter.env.get_info())
        return encode_now(o).visual

    try:
        for step in range(stage1):
            if step % REPLAN == 0:
                enc = encode_now(obs)
                h0 = enc.fused
                if h0_first is None:
                    h0_first = {
                        "visual_mean": float(enc.visual.mean()),
                        "visual_std": float(enc.visual.std()),
                        "fused_mean": float(h0.mean()),
                    }
                t2 = l2_horizon(step)
                plan = planner.plan(h0, goal_v, l2_horizon=t2, l1_horizon=L1_HORIZON)
                last = plan
                l2d = plan.level2.diagnostics
                per = l2d["per_env"][0]
                sampled = per["sampled_costs"].detach().float().cpu()
                z0 = plan.level2.z_sequence[0, 0]
                pred_h1 = plan.level2.predicted_H[1]
                vis_tgt = plan.l1_target
                handoff_ok = vis_tgt.shape[1] == 16 and torch.allclose(
                    vis_tgt, plan.level2.predicted_visual[1]
                )
                sub = approx_subgoal_xy(adapter, encode_visual_fn, vis_tgt, obs.xy, device)
                d_goal_before = float(np.linalg.norm(obs.xy - goal_xy))
                xy_before = obs.xy.copy()
                enc_before = enc
                init_c = float(l2d["initial_exec_cost"][0])
                opt_c = float(l2d["optimized_exec_cost"][0])
                rec = {
                    "env_step": step,
                    "l2_horizon": t2,
                    "xy": obs.xy.tolist(),
                    "goal_xy": goal_xy.tolist(),
                    "d_goal": d_goal_before,
                    "z0": z0.detach().cpu().tolist(),
                    "z0_norm": float(z0.norm()),
                    "z_seq_norm_mean": float(plan.level2.z_sequence[0].norm(dim=-1).mean()),
                    "cost": cost_stats(sampled),
                    "exec_cost_init": init_c,
                    "exec_cost_opt": opt_c,
                    "refinement_lowers_cost": bool(opt_c < init_c - 1e-8),
                    "residual_abs_mean": float((pred_h1 - h0).abs().mean()),
                    "l1_target_mean": float(vis_tgt.mean()),
                    "l1_target_std": float(vis_tgt.std()),
                    "handoff": "pred_obs[1]",
                    "handoff_ok": bool(handoff_ok),
                    "l1_horizon": L1_HORIZON,
                    "subgoal": sub,
                    "finite": _finite(plan.level2.z_sequence) and _finite(plan.level1.action_sequence),
                }
                if do_cost_geo and step == 0:
                    cost_geo = run_cost_geo_ours(
                        adapter, l1, l2, planner, h0, goal_v, t2, sampled, per["candidate_z"],
                        obs, goal_xy, device, encode_now,
                    )
                    # env restored inside
                    obs = adapter._read(adapter.env.get_obs(), info=adapter.env.get_info())
                steps_log.append(rec)
            a = last.level1.action_sequence[0, step % REPLAN]
            obs = adapter.step_raw(a)
            if (step + 1) % REPLAN == 0 or success_from_distance(obs.xy, goal_xy):
                hl = steps_log[-1]
                enc_after = encode_now(obs)
                pred_h = last.level2.predicted_H[1]
                pred_v, pred_p = split_fused(pred_h)
                act_v, act_p = split_fused(enc_after.fused)
                d_sub_start = hl["subgoal"].get("subgoal_dist")
                d_sub_end = None
                if hl["subgoal"].get("subgoal_xy") is not None:
                    d_sub_end = float(np.linalg.norm(obs.xy - np.asarray(hl["subgoal"]["subgoal_xy"])))
                hl["after"] = {
                    "xy": obs.xy.tolist(),
                    "d_goal": float(np.linalg.norm(obs.xy - goal_xy)),
                    "xy_delta": float(np.linalg.norm(obs.xy - np.asarray(hl["xy"]))),
                    "d_goal_delta": float(np.asarray(hl["d_goal"]) - np.linalg.norm(obs.xy - goal_xy)),
                    "d_subgoal_start": d_sub_start,
                    "d_subgoal_end": d_sub_end,
                    "l1_progress_to_subgoal": (
                        None if d_sub_start is None or d_sub_end is None
                        else float(d_sub_start - d_sub_end)
                    ),
                    "on_policy_visual_mse": _mse(pred_v, act_v),
                    "on_policy_proprio_mse": _mse(pred_p, act_p),
                    "on_policy_fused_mse": _mse(pred_h, enc_after.fused),
                    "finite_actual": _finite(enc_after.fused),
                }
            if success_from_distance(obs.xy, goal_xy) and success_step is None:
                success_step = step + 1
                break
        if success_step is None:
            planner.l1_planner.reset()
            last_l1 = None
            for step in range(STAGE2):
                if step % REPLAN == 0:
                    enc = encode_now(obs)
                    last_l1 = planner.plan_final_transition(
                        enc.fused, goal_v, horizon=min(N_STEPS - step, 50)
                    )
                a = last_l1.action_sequence[0, step % REPLAN]
                obs = adapter.step_raw(a)
                if success_from_distance(obs.xy, goal_xy) and success_step is None:
                    success_step = stage1 + step + 1
                    break
    finally:
        adapter.close()

    d1 = float(np.linalg.norm(obs.xy - goal_xy))
    return {
        "side": "ours",
        "index": trial_index,
        "start_xy": start_xy.tolist(),
        "target_xy": goal_xy.tolist(),
        "d0": float(np.linalg.norm(start_xy - goal_xy)),
        "d1": d1,
        "success": success_step is not None,
        "success_step": success_step,
        "n_hl_steps": len(steps_log),
        "start_encoding": h0_first,
        "steps": steps_log,
        "cost_geometry": cost_geo,
        "start_xy_pin": start_xy_chk.tolist(),
        "target_xy_pin": goal_xy_chk.tolist(),
    }


def run_cost_geo_ours(
    adapter, l1, l2, planner, h0, goal_v, t2, sampled, candidate_z, obs, goal_xy, device, encode_now,
):
    from hwm_faithful.models.conv_predictor import split_fused

    snap = snapshot_env(adapter.env)
    costs = sampled.numpy().reshape(-1)
    k = costs.size
    order = np.argsort(costs)
    picks = np.unique(np.concatenate([
        order[:4], order[-4:], order[k // 2 - 2: k // 2 + 2],
    ]))
    rows = []
    xy0 = obs.xy.copy()
    d0 = float(np.linalg.norm(xy0 - goal_xy))
    z_cand = candidate_z.detach()
    if z_cand.ndim == 3:
        # [K, T, 8]
        pass
    else:
        z_cand = z_cand.reshape(k, -1, 8)
    for idx in picks:
        if snap is not None:
            restore_env(adapter.env, snap)
        z = z_cand[int(idx), :t2]
        rolled = l2.predictor.rollout(h0, z.unsqueeze(1).to(device))
        vis1 = split_fused(rolled.fused)[0][1]
        l1_plan = planner.l1_planner.plan(h0, vis1, planning_horizon=L1_HORIZON)
        o = adapter._read(adapter.env.get_obs(), info=adapter.env.get_info())
        for t in range(L1_HORIZON):
            o = adapter.step_raw(l1_plan.action_sequence[0, t])
        d1 = float(np.linalg.norm(o.xy - goal_xy))
        rows.append({
            "k": int(idx),
            "cost": float(costs[int(idx)]),
            "real_progress": float(d0 - d1),
            "xy_delta": float(np.linalg.norm(o.xy - xy0)),
        })
    if snap is not None:
        restore_env(adapter.env, snap)
    prog = np.array([r["real_progress"] for r in rows], dtype=np.float64)
    cst = np.array([r["cost"] for r in rows], dtype=np.float64)
    n = max(1, len(rows) // 5)
    best = cst.argsort()[:n]
    worst = cst.argsort()[-n:]
    return {
        "spearman_cost_vs_progress": spearman(cst, prog),
        "best10_mean_progress": float(prog[best].mean()) if len(rows) else None,
        "worst10_mean_progress": float(prog[worst].mean()) if len(rows) else None,
        "n_executed": len(rows),
        "rows": rows,
        "note": "Subset of MPPI candidates (best/mid/worst), not all K=2000.",
    }


def run_original_trial(model, factory, planner, device, trial_index: int, do_cost_geo: bool) -> dict:
    from hwm_faithful.data.env import DiverseMazeEnvAdapter, success_from_distance
    from pldm.models.utils import flatten_conv_output

    adapter = DiverseMazeEnvAdapter.from_stored_trial(difficulty="medium", trial_index=trial_index)
    obs = adapter.reset()
    start_xy = obs.xy.copy()
    goal_xy = obs.goal_xy.copy()
    for ctrl in getattr(planner.l1_planner, "ctrls", []):
        ctrl.reset()
    for ctrl in getattr(planner.l2_planner, "ctrls", []):
        ctrl.reset()
    planner.l1_planner.last_plan_size = None
    planner.l2_planner.last_plan_size = None

    goal_t = factory._encode_targets([adapter.env], bilevel_planning=True, squeeze_target=False)
    planner.reset_targets(goal_t, repr_input=True)
    stage1 = min(N_STEPS - STAGE2, T2MAX_MED * 10)
    steps_log: list[dict] = []
    cost_geo = None
    success_step = None
    last = None
    h0_first = None

    def proprio_vel():
        return torch.from_numpy(
            np.stack([adapter.env.get_proprio_vel(normalized=True)])
        ).float()

    def encode_visual_fn(_dev):
        img = adapter._read(adapter.env.get_obs(), info=adapter.env.get_info()).image.unsqueeze(0).to(device)
        pr = proprio_vel().to(device)
        bb = model.level1.backbone(img, proprio=pr)
        return bb.obs_component

    try:
        for step in range(stage1):
            if step % REPLAN == 0:
                img = obs.image.unsqueeze(0).to(device)
                pr = proprio_vel().to(device)
                bb = model.level1.backbone(img, proprio=pr)
                if h0_first is None:
                    h0_first = {
                        "visual_mean": float(bb.obs_component.mean()),
                        "visual_std": float(bb.obs_component.std()),
                        "fused_mean": float(bb.encodings.mean()),
                    }
                t2 = l2_horizon(step)
                last = planner.plan(
                    img,
                    curr_proprio_pos=None,
                    curr_proprio_vel=pr.cpu(),
                    curr_locations=None,
                    plan_size=t2,
                    repr_input=False,
                )
                l2r = last.level2
                l1r = last.level1
                ctrl = planner.l2_planner.ctrls[0]
                sampled = ctrl.cost_total.detach().float().cpu()
                z = l2r.actions[0]
                z0 = z[0]
                vis_tgt = l2r.pred_obs[1]
                if vis_tgt.ndim == 3:
                    vis_tgt = vis_tgt.unsqueeze(0)
                pred_p = l2r.pred_proprio[1] if l2r.pred_proprio is not None else None
                sub = approx_subgoal_xy(adapter, encode_visual_fn, vis_tgt, obs.xy, device)
                init_like = float("nan")
                rec = {
                    "env_step": step,
                    "l2_horizon": t2,
                    "xy": obs.xy.tolist(),
                    "goal_xy": goal_xy.tolist(),
                    "d_goal": float(np.linalg.norm(obs.xy - goal_xy)),
                    "z0": z0.detach().cpu().tolist(),
                    "z0_norm": float(z0.norm()),
                    "z_seq_norm_mean": float(z.norm(dim=-1).mean()),
                    "cost": cost_stats(sampled),
                    "exec_cost_init": init_like,
                    "exec_cost_opt": float(sampled.min()) if sampled.numel() else None,
                    "refinement_lowers_cost": None,
                    "residual_abs_mean": float((l2r.pred_obs[1] - bb.obs_component).abs().mean()),
                    "l1_target_mean": float(vis_tgt.mean()),
                    "l1_target_std": float(vis_tgt.std()),
                    "handoff": "pred_obs[1]",
                    "l1_horizon": L1_HORIZON,
                    "subgoal": sub,
                    "finite": _finite(z) and _finite(l1r.actions),
                }
                if do_cost_geo and step == 0:
                    noise = getattr(ctrl, "noise", None)
                    u = ctrl.U.detach()
                    cand = None
                    if noise is not None:
                        cand = (u.unsqueeze(0) + noise.detach())[:, :t2]
                    cost_geo = run_cost_geo_original(
                        adapter, model, planner, img, pr, t2, sampled, cand,
                        obs, goal_xy, device, bb,
                    )
                    obs = adapter._read(adapter.env.get_obs(), info=adapter.env.get_info())
                steps_log.append(rec)
            a = last.level1.actions[0, step % REPLAN]
            obs = adapter.step_raw(a)
            if (step + 1) % REPLAN == 0 or success_from_distance(obs.xy, goal_xy):
                hl = steps_log[-1]
                img_a = obs.image.unsqueeze(0).to(device)
                pr_a = proprio_vel().to(device)
                bb_a = model.level1.backbone(img_a, proprio=pr_a)
                pred_v = last.level2.pred_obs[1]
                if pred_v.ndim == 3:
                    pred_v = pred_v.unsqueeze(0)
                pred_p = last.level2.pred_proprio[1] if last.level2.pred_proprio is not None else None
                d_sub_start = hl["subgoal"].get("subgoal_dist")
                d_sub_end = None
                if hl["subgoal"].get("subgoal_xy") is not None:
                    d_sub_end = float(np.linalg.norm(obs.xy - np.asarray(hl["subgoal"]["subgoal_xy"])))
                vis_mse = _mse(pred_v, bb_a.obs_component)
                pr_mse = _mse(pred_p, bb_a.proprio_component) if pred_p is not None and bb_a.proprio_component is not None else None
                fused_mse = vis_mse if pr_mse is None else (16 * vis_mse + 2 * pr_mse) / 18.0
                hl["after"] = {
                    "xy": obs.xy.tolist(),
                    "d_goal": float(np.linalg.norm(obs.xy - goal_xy)),
                    "xy_delta": float(np.linalg.norm(obs.xy - np.asarray(hl["xy"]))),
                    "d_goal_delta": float(np.asarray(hl["d_goal"]) - np.linalg.norm(obs.xy - goal_xy)),
                    "d_subgoal_start": d_sub_start,
                    "d_subgoal_end": d_sub_end,
                    "l1_progress_to_subgoal": (
                        None if d_sub_start is None or d_sub_end is None
                        else float(d_sub_start - d_sub_end)
                    ),
                    "on_policy_visual_mse": vis_mse,
                    "on_policy_proprio_mse": pr_mse,
                    "on_policy_fused_mse": fused_mse,
                    "finite_actual": _finite(bb_a.encodings),
                }
            if success_from_distance(obs.xy, goal_xy) and success_step is None:
                success_step = step + 1
                break
        if success_step is None:
            l1_only = factory._construct_planner(n_envs=1, l2=False, l1_to_l2=False)
            goal_l1 = factory._encode_targets([adapter.env], bilevel_planning=False, squeeze_target=False)
            l1_only.reset_targets(goal_l1, repr_input=True)
            last_l1 = None
            for step in range(STAGE2):
                if step % REPLAN == 0:
                    img = obs.image.unsqueeze(0).to(device)
                    pr = proprio_vel()
                    last_l1 = l1_only.plan(
                        img,
                        curr_proprio_pos=None,
                        curr_proprio_vel=pr,
                        plan_size=min(N_STEPS - step, 50),
                        repr_input=False,
                    )
                a = last_l1.actions[0, step % REPLAN]
                obs = adapter.step_raw(a)
                if success_from_distance(obs.xy, goal_xy) and success_step is None:
                    success_step = stage1 + step + 1
                    break
    finally:
        adapter.close()
    return {
        "side": "original",
        "index": trial_index,
        "start_xy": start_xy.tolist(),
        "target_xy": goal_xy.tolist(),
        "d0": float(np.linalg.norm(start_xy - goal_xy)),
        "d1": float(np.linalg.norm(obs.xy - goal_xy)),
        "success": success_step is not None,
        "success_step": success_step,
        "n_hl_steps": len(steps_log),
        "start_encoding": h0_first,
        "steps": steps_log,
        "cost_geometry": cost_geo,
    }


def run_cost_geo_original(adapter, model, planner, img, pr, t2, sampled, cand, obs, goal_xy, device, bb):
    snap = snapshot_env(adapter.env)
    costs = sampled.numpy().reshape(-1)
    k = costs.size
    order = np.argsort(costs)
    picks = np.unique(np.concatenate([
        order[:4], order[-4:], order[k // 2 - 2: k // 2 + 2],
    ]))
    rows = []
    xy0 = obs.xy.copy()
    d0 = float(np.linalg.norm(xy0 - goal_xy))
    if cand is None:
        if snap is not None:
            restore_env(adapter.env, snap)
        return {"spearman_cost_vs_progress": None, "n_executed": 0, "rows": [], "note": "no candidate z dump"}
    for idx in picks:
        if snap is not None:
            restore_env(adapter.env, snap)
        z = cand[int(idx), :t2]
        if z.ndim == 2:
            z_in = z.unsqueeze(1).to(device)
        else:
            z_in = z.to(device)
        # Use original L2 predictor rollout via planner dynamics if possible.
        try:
            dyn = planner.l2_planner.dynamics
            ens_s = planner.l2_planner.dynamics.model.predictor._prepare_ensemble_input(bb.encodings)
            ens_p = planner.l2_planner.dynamics.model.predictor._prepare_ensemble_input(bb.proprio_component)
            out = dyn(
                state=ens_s, proprio=ens_p, location=None, raw_location=None,
                action=z.unsqueeze(1).to(device) if z.ndim == 2 else z.permute(1, 0).unsqueeze(-1),
                only_return_last=False, flatten_output=False,
            )
            vis1 = out.obs_component[1]
        except Exception:
            vis1 = bb.obs_component
        planner.l1_planner.reset_targets(vis1.detach(), repr_input=True)
        l1r = planner.l1_planner.plan(
            img, curr_proprio_pos=None, curr_proprio_vel=pr.cpu(),
            plan_size=L1_HORIZON, repr_input=False,
        )
        o = adapter._read(adapter.env.get_obs(), info=adapter.env.get_info())
        for t in range(min(L1_HORIZON, l1r.actions.shape[1])):
            o = adapter.step_raw(l1r.actions[0, t])
        d1 = float(np.linalg.norm(o.xy - goal_xy))
        rows.append({
            "k": int(idx),
            "cost": float(costs[int(idx)]),
            "real_progress": float(d0 - d1),
            "xy_delta": float(np.linalg.norm(o.xy - xy0)),
        })
    if snap is not None:
        restore_env(adapter.env, snap)
    if not rows:
        return {"spearman_cost_vs_progress": None, "n_executed": 0, "rows": []}
    prog = np.array([r["real_progress"] for r in rows], dtype=np.float64)
    cst = np.array([r["cost"] for r in rows], dtype=np.float64)
    n = max(1, len(rows) // 5)
    best = cst.argsort()[:n]
    worst = cst.argsort()[-n:]
    return {
        "spearman_cost_vs_progress": spearman(cst, prog),
        "best10_mean_progress": float(prog[best].mean()),
        "worst10_mean_progress": float(prog[worst].mean()),
        "n_executed": len(rows),
        "rows": rows,
        "note": "Subset of MPPI candidates (best/mid/worst), not all K=2000.",
    }


def flatten_steps(side_blob: dict) -> list[dict]:
    out = []
    for tr in side_blob["trials"]:
        for s in tr["steps"]:
            row = {"index": tr["index"], "success": tr["success"], **s}
            out.append(row)
    return out


def summarize(orig: dict, ours: dict, specs: dict) -> dict:
    def collect(blob, key):
        vals = []
        for tr in blob["trials"]:
            for s in tr["steps"]:
                after = s.get("after") or {}
                if key == "d_goal_delta":
                    v = after.get("d_goal_delta")
                elif key == "l1_progress":
                    v = after.get("l1_progress_to_subgoal")
                elif key == "on_policy_visual":
                    v = after.get("on_policy_visual_mse")
                elif key == "on_policy_fused":
                    v = after.get("on_policy_fused_mse")
                elif key == "subgoal_dist":
                    v = (s.get("subgoal") or {}).get("subgoal_dist")
                elif key == "z0_norm":
                    v = s.get("z0_norm")
                elif key == "cost_range":
                    v = (s.get("cost") or {}).get("range")
                elif key == "residual":
                    v = s.get("residual_abs_mean")
                else:
                    v = None
                if v is not None and math.isfinite(float(v)):
                    vals.append(float(v))
        return vals

    def mean(xs):
        return float(np.mean(xs)) if xs else None

    buckets = ["very_local", "local", "medium_local", "edge_l1", "too_far", "unknown"]

    def bucket_table(blob):
        tab = {b: {"n": 0, "l1_progress": []} for b in buckets}
        for tr in blob["trials"]:
            for s in tr["steps"]:
                b = (s.get("subgoal") or {}).get("bucket", "unknown")
                tab.setdefault(b, {"n": 0, "l1_progress": []})
                tab[b]["n"] += 1
                p = (s.get("after") or {}).get("l1_progress_to_subgoal")
                if p is not None:
                    tab[b]["l1_progress"].append(float(p))
        return {
            k: {"n": v["n"], "frac": v["n"] / max(1, sum(x["n"] for x in tab.values())),
                "mean_l1_progress": mean(v["l1_progress"])}
            for k, v in tab.items()
        }

    paired = []
    orig_by = {t["index"]: t for t in orig["trials"]}
    ours_by = {t["index"]: t for t in ours["trials"]}
    for row in specs["selected"]:
        i = row["index"]
        o, u = orig_by.get(i), ours_by.get(i)
        if not o or not u:
            continue
        n = min(len(o["steps"]), len(u["steps"]))
        first_div = None
        for k in range(n):
            os_ = o["steps"][k]
            us = u["steps"][k]
            oa = os_.get("after") or {}
            ua = us.get("after") or {}
            reasons = []
            if abs(os_["z0_norm"] - us["z0_norm"]) > 0.5:
                reasons.append("z_norm")
            if abs((os_.get("cost") or {}).get("range", 0) - (us.get("cost") or {}).get("range", 0)) > 1.0:
                reasons.append("cost_range")
            if oa and ua:
                if abs((oa.get("on_policy_visual_mse") or 0) - (ua.get("on_policy_visual_mse") or 0)) > 0.3:
                    reasons.append("on_policy_visual")
                if abs((oa.get("d_goal_delta") or 0) - (ua.get("d_goal_delta") or 0)) > 0.3:
                    reasons.append("goal_progress")
                op = oa.get("l1_progress_to_subgoal")
                up = ua.get("l1_progress_to_subgoal")
                if op is not None and up is not None and abs(op - up) > 0.25:
                    reasons.append("l1_subgoal_progress")
            if reasons and first_div is None:
                first_div = {"hl_step": k, "env_step": os_["env_step"], "reasons": reasons}
        paired.append({
            "index": i,
            "tag": row["tag"],
            "d0": row["d0"],
            "orig_success": o["success"],
            "ours_success": u["success"],
            "orig_d1": o["d1"],
            "ours_d1": u["d1"],
            "first_divergence": first_div,
            "orig_mean_goal_progress": mean([
                (s.get("after") or {}).get("d_goal_delta") for s in o["steps"]
                if (s.get("after") or {}).get("d_goal_delta") is not None
            ]),
            "ours_mean_goal_progress": mean([
                (s.get("after") or {}).get("d_goal_delta") for s in u["steps"]
                if (s.get("after") or {}).get("d_goal_delta") is not None
            ]),
        })

    return {
        "n_trials": len(specs["selected"]),
        "orig_success_selected": mean([1.0 if t["success"] else 0.0 for t in orig["trials"]]),
        "ours_success_selected": mean([1.0 if t["success"] else 0.0 for t in ours["trials"]]),
        "z0_norm": {"orig": mean(collect(orig, "z0_norm")), "ours": mean(collect(ours, "z0_norm"))},
        "cost_range": {"orig": mean(collect(orig, "cost_range")), "ours": mean(collect(ours, "cost_range"))},
        "residual": {"orig": mean(collect(orig, "residual")), "ours": mean(collect(ours, "residual"))},
        "subgoal_dist": {"orig": mean(collect(orig, "subgoal_dist")), "ours": mean(collect(ours, "subgoal_dist"))},
        "l1_progress": {"orig": mean(collect(orig, "l1_progress")), "ours": mean(collect(ours, "l1_progress"))},
        "on_policy_visual": {"orig": mean(collect(orig, "on_policy_visual")), "ours": mean(collect(ours, "on_policy_visual"))},
        "on_policy_fused": {"orig": mean(collect(orig, "on_policy_fused")), "ours": mean(collect(ours, "on_policy_fused"))},
        "goal_progress": {"orig": mean(collect(orig, "d_goal_delta")), "ours": mean(collect(ours, "d_goal_delta"))},
        "subgoal_buckets_orig": bucket_table(orig),
        "subgoal_buckets_ours": bucket_table(ours),
        "paired": paired,
        "cost_geometry": {
            "orig": [t.get("cost_geometry") for t in orig["trials"] if t.get("cost_geometry")],
            "ours": [t.get("cost_geometry") for t in ours["trials"] if t.get("cost_geometry")],
        },
        "starts_targets_matched": all(
            np.allclose(orig_by[i]["start_xy"], ours_by[i]["start_xy"], atol=1e-5)
            and np.allclose(orig_by[i]["target_xy"], ours_by[i]["target_xy"], atol=1e-5)
            for i in orig_by if i in ours_by
        ),
    }


def make_plots(orig, ours, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)

    def trial_curve(blob, idx):
        tr = next(t for t in blob["trials"] if t["index"] == idx)
        xs = [0.0]
        ys = [tr["d0"]]
        for s in tr["steps"]:
            a = s.get("after")
            if a:
                xs.append(float(s["env_step"] + REPLAN))
                ys.append(float(a["d_goal"]))
        xs.append(xs[-1] + 1)
        ys.append(tr["d1"])
        return xs, ys

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for i in SELECTED_TRIALS[:6]:
        try:
            xo, yo = trial_curve(orig, i)
            xu, yu = trial_curve(ours, i)
            ax.plot(xo, yo, color="C0", alpha=0.7)
            ax.plot(xu, yu, color="C1", alpha=0.7, linestyle="--")
        except StopIteration:
            continue
    ax.set_xlabel("env step")
    ax.set_ylabel("final-goal distance")
    ax.set_title("solid=original dashed=ours")
    fig.tight_layout()
    fig.savefig(out / "goal_distance_vs_step.png", dpi=120)
    plt.close(fig)

    def grab(blob, key):
        xs = []
        for tr in blob["trials"]:
            for s in tr["steps"]:
                a = s.get("after") or {}
                sg = s.get("subgoal") or {}
                if key == "subgoal":
                    v = sg.get("subgoal_dist")
                elif key == "l1":
                    v = a.get("l1_progress_to_subgoal")
                elif key == "fh":
                    v = a.get("on_policy_visual_mse")
                elif key == "prog":
                    v = a.get("d_goal_delta")
                else:
                    v = None
                if v is not None:
                    xs.append(float(v))
        return xs

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, key, title in zip(
        axes,
        ["subgoal", "l1", "fh"],
        ["subgoal dist", "L1 subgoal progress", "on-policy visual MSE"],
    ):
        ax.hist(grab(orig, key), bins=20, alpha=0.5, label="orig")
        ax.hist(grab(ours, key), bins=20, alpha=0.5, label="ours")
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "subgoal_l1_fh_hists.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 3.5))
    op = grab(orig, "prog")
    up = grab(ours, "prog")
    ax.scatter(np.arange(len(op)), op, s=8, alpha=0.5, label="orig")
    ax.scatter(np.arange(len(up)), up, s=8, alpha=0.5, label="ours")
    ax.set_ylabel("goal progress per HL step")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "goal_progress_per_hl.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 3.5))
    of = grab(orig, "fh")
    uf = grab(ours, "fh")
    ax.plot(of, label="orig")
    ax.plot(uf, label="ours")
    ax.set_ylabel("on-policy visual MSE")
    ax.set_xlabel("HL step (concat trials)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "on_policy_fh_vs_step.png", dpi=120)
    plt.close(fig)


def on_policy_table(blob: dict) -> dict:
    rows = []
    for tr in blob["trials"]:
        for j, s in enumerate(tr["steps"]):
            a = s.get("after") or {}
            if "on_policy_visual_mse" not in a:
                continue
            rows.append({
                "index": tr["index"],
                "success": tr["success"],
                "hl": j,
                "d_goal": s["d_goal"],
                "visual": a["on_policy_visual_mse"],
                "proprio": a.get("on_policy_proprio_mse"),
                "fused": a.get("on_policy_fused_mse"),
            })
    def mean_where(pred):
        xs = [r["visual"] for r in rows if pred(r)]
        return float(np.mean(xs)) if xs else None
    return {
        "n": len(rows),
        "visual_mean": mean_where(lambda r: True),
        "visual_success": mean_where(lambda r: r["success"]),
        "visual_fail": mean_where(lambda r: not r["success"]),
        "visual_dgoal_ge5": mean_where(lambda r: r["d_goal"] >= 5),
        "visual_dgoal_lt2": mean_where(lambda r: r["d_goal"] < 2),
        "by_hl": {
            str(h): float(np.mean([r["visual"] for r in rows if r["hl"] == h]))
            for h in sorted({r["hl"] for r in rows})[:12]
        },
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", default=str(ART_DEFAULT))
    p.add_argument("--trials", default=",".join(str(i) for i in SELECTED_TRIALS))
    p.add_argument("--skip-original", action="store_true")
    p.add_argument("--skip-ours", action="store_true")
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    trial_ids = [int(x) for x in args.trials.split(",") if x.strip() != ""]

    specs = select_trial_specs()
    specs["run_trials"] = trial_ids
    _json(out / "trial_specs.json", specs)
    print("wrote trial_specs", flush=True)

    orig_blob = {"side": "original", "trials": []}
    ours_blob = {"side": "ours", "trials": []}

    if not args.skip_ours:
        l1, l2, blob = load_ours(device)
        print(f"loaded ours L2 epoch={blob['epoch']} sample={blob['sample_step']}", flush=True)
        for i in trial_ids:
            print(f"ours trial {i}", flush=True)
            rec = run_ours_trial(l1, l2, device, i, do_cost_geo=i in COST_GEO_TRIALS)
            ours_blob["trials"].append(rec)
            torch.cuda.empty_cache()
        _json(out / "per_step_ours.json", ours_blob)

    if not args.skip_original:
        model, normalizer, train_cfg, missing = load_original_model(device)
        print(f"loaded original missing={len(missing)}", flush=True)
        mpc = medium_h_config(train_cfg)
        factory, planner = build_original_h_planner(model, normalizer, mpc)
        orig_blob["missing_keys"] = missing[:30]
        for i in trial_ids:
            print(f"original trial {i}", flush=True)
            rec = run_original_trial(model, factory, planner, device, i, do_cost_geo=i in COST_GEO_TRIALS)
            orig_blob["trials"].append(rec)
            torch.cuda.empty_cache()
        _json(out / "per_step_original.json", orig_blob)

    if orig_blob["trials"] and ours_blob["trials"]:
        summary = summarize(orig_blob, ours_blob, specs)
        _json(out / "paired_summary.json", summary)
        _json(out / "on_policy_fh.json", {
            "original": on_policy_table(orig_blob),
            "ours": on_policy_table(ours_blob),
        })
        _json(out / "subgoal_reachability.json", {
            "original": summary["subgoal_buckets_orig"],
            "ours": summary["subgoal_buckets_ours"],
            "mean_subgoal_dist": summary["subgoal_dist"],
            "mean_l1_progress": summary["l1_progress"],
            "approximation": "local_render_nn_grid around current xy; not exact latent inversion",
        })
        _json(out / "high_level_cost_geometry.json", summary["cost_geometry"])
        make_plots(orig_blob, ours_blob, out)
        print(json.dumps({k: summary[k] for k in summary if k != "paired"}, indent=2, default=str), flush=True)
        print("paired first divergences:", flush=True)
        for row in summary["paired"]:
            print(row["index"], row["tag"], row["first_divergence"], flush=True)
    print("DONE diag", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
