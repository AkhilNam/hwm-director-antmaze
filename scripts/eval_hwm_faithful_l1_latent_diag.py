#!/usr/bin/env python3
"""Paired latent diagnostics: released L1 vs reproduced L1.

Evaluation only. Does not train, does not change MPPI hyperparameters,
does not modify data. Reuses the pinned local-control protocol.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/storage/scratch1/2/anampally3/hwm-director-antmaze")
OURS_CKPT = REPO / "checkpoints/hwm_faithful/l1/latest.pt"
LOCAL_ART = REPO / "artifacts/hwm_faithful/l1_local_control"
ART = REPO / "artifacts/hwm_faithful/l1_latent_diag"

CLOSED_LOOP_STEPS = 10
PLANNING_HORIZON = 10
NUM_SAMPLES = 500
N_PROGRESS_ACTIONS = 40
SEED = 0
START_MATCH_TOL = 1e-4
N_TRIALS = 16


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


def vis_l2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = (a - b).reshape(a.shape[0], -1)
    return torch.linalg.vector_norm(d, dim=-1)


def vis_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = (a - b).reshape(a.shape[0], -1)
    return d.pow(2).mean(dim=-1)


def channel_std(z: torch.Tensor) -> np.ndarray:
    # z: [C,H,W] or [B,C,H,W]
    if z.ndim == 3:
        z = z.unsqueeze(0)
    return z.reshape(z.shape[0], z.shape[1], -1).std(dim=-1).mean(dim=0).cpu().numpy()


@torch.no_grad()
def encode_obs(model, image, proprio, goal_image, device):
    from hwm_faithful.data.env import encode_goal
    from hwm_faithful.models.conv_predictor import split_fused

    img = image.unsqueeze(0).to(device) if image.ndim == 3 else image.to(device)
    pr = proprio.unsqueeze(0).to(device) if proprio.ndim == 1 else proprio.to(device)
    enc = model.encoder(img, pr)
    goal_v = encode_goal(model.encoder, goal_image.unsqueeze(0).to(device))
    vis, _ = split_fused(enc.fused)
    return enc, vis, goal_v


@torch.no_grad()
def closed_loop(model, planner, adapter, obs, *, device, seed: int) -> dict:
    from hwm_faithful.data.env import encode_goal

    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    planner.reset()
    start_xy = obs.xy.copy()
    goal_xy = obs.goal_xy.copy()
    d0 = float(np.linalg.norm(start_xy - goal_xy))
    xy = [start_xy.tolist()]
    images = [obs.image.cpu().clone()]
    proprios = [obs.proprio.cpu().clone()]
    finite = True
    for _ in range(CLOSED_LOOP_STEPS):
        img = obs.image.unsqueeze(0).to(device)
        pr = obs.proprio.unsqueeze(0).to(device)
        enc = model.encoder(img, pr)
        goal_v = encode_goal(model.encoder, obs.goal_image.unsqueeze(0).to(device))
        plan = planner.plan(enc.fused, goal_v, planning_horizon=PLANNING_HORIZON)
        if not (
            torch.isfinite(plan.cost).all()
            and torch.isfinite(plan.action_sequence).all()
        ):
            finite = False
            break
        obs = adapter.step_raw(plan.action_sequence[0, 0])
        xy.append(obs.xy.tolist())
        images.append(obs.image.cpu().clone())
        proprios.append(obs.proprio.cpu().clone())
    d1 = float(np.linalg.norm(obs.xy - goal_xy))
    arr = np.asarray(xy, dtype=np.float64)
    return {
        "start_xy": start_xy.tolist(),
        "target_xy": goal_xy.tolist(),
        "xy_traj": xy,
        "images": images,
        "proprios": proprios,
        "goal_image": obs.goal_image.cpu().clone(),
        "initial_distance": d0,
        "final_distance": d1,
        "distance_reduction": d0 - d1,
        "displacement": float(np.linalg.norm(arr[-1] - arr[0])),
        "finite": finite,
        "env_ok": True,
    }


@torch.no_grad()
def shared_candidates(device: torch.device) -> torch.Tensor:
    from hwm_faithful.planning.mppi import bound_plan, sample_noise

    noise = sample_noise(
        NUM_SAMPLES,
        PLANNING_HORIZON,
        2,
        5.0,
        device=device,
        dtype=torch.float32,
    )
    u0 = torch.zeros(PLANNING_HORIZON, 2, device=device, dtype=torch.float32)
    return bound_plan(u0.unsqueeze(0) + noise, 0.0, 1.0)


@torch.no_grad()
def predictor_and_cost_pack(model, fused, goal_v, actions_ktb, cost_fn):
    """actions_ktb: [K,T,2] normalized/bound. Returns numpy summaries + arrays."""
    from hwm_faithful.models.conv_predictor import split_fused

    k, t, _ = actions_ktb.shape
    h0 = fused.expand(k, -1, -1, -1)
    a0 = actions_ktb[:, 0]
    one = model.predictor(h0, a0)
    vis0, _ = split_fused(fused[:1])
    vis0 = vis0.expand(k, -1, -1, -1)
    goal = goal_v.expand(k, -1, -1, -1)
    res_vis = vis_l2(one.obs_component, vis0)
    res_fused = vis_l2(one.fused, fused.expand(k, -1, -1, -1))
    delta_l2 = vis_l2(one.delta, torch.zeros_like(one.delta))
    pred_flat = one.obs_component.reshape(k, -1)
    spread = pred_flat.std(dim=0).mean()
    pairwise = (pred_flat - pred_flat.mean(dim=0, keepdim=True)).pow(2).mean().sqrt()

    d0 = vis_l2(vis0, goal)
    d1 = vis_l2(one.obs_component, goal)
    one_improve = d0 - d1

    rolled = model.predictor.rollout(
        h0, actions_ktb.permute(1, 0, 2).contiguous()
    )
    costs = cost_fn(rolled.obs_component, goal_v)
    last = rolled.obs_component[-1]
    traj_improve = vis_l2(vis0, goal) - vis_l2(last, goal)

    pack = {
        "residual_vis_l2_mean": float(res_vis.mean()),
        "residual_vis_l2_std": float(res_vis.std()),
        "residual_fused_l2_mean": float(res_fused.mean()),
        "delta_l2_mean": float(delta_l2.mean()),
        "delta_l2_std": float(delta_l2.std()),
        "frac_delta_lt_1e-4": float((delta_l2 < 1e-4).float().mean()),
        "action_spread_std_mean": float(spread),
        "action_spread_rms": float(pairwise),
        "one_step_improve_mean": float(one_improve.mean()),
        "one_step_improve_std": float(one_improve.std()),
        "traj_improve_mean": float(traj_improve.mean()),
        "traj_improve_std": float(traj_improve.std()),
        "frac_pred_improve": float((traj_improve > 0).float().mean()),
    }
    arrays = {
        "costs": costs.detach().cpu().numpy().astype(np.float32),
        "delta_l2": delta_l2.detach().cpu().numpy().astype(np.float32),
        "residual_vis_l2": res_vis.detach().cpu().numpy().astype(np.float32),
        "one_step_improve": one_improve.detach().cpu().numpy().astype(np.float32),
        "traj_improve": traj_improve.detach().cpu().numpy().astype(np.float32),
    }
    return pack, arrays


@torch.no_grad()
def encoder_on_traj(model, images, proprios, xy, goal_image, device):
    n = len(images)
    imgs = torch.stack(images, dim=0).to(device)
    pr = torch.stack(proprios, dim=0).to(device)
    enc = model.encoder(imgs, pr)
    goal_v = encode_single_goal(model, goal_image, device)
    vis = enc.visual
    d_goal = vis_l2(vis, goal_v.expand(n, -1, -1, -1))
    consec = vis_l2(vis[1:], vis[:-1]) if n > 1 else vis.new_zeros((0,))
    xy_a = np.asarray(xy, dtype=np.float64)
    xy_step = np.linalg.norm(xy_a[1:] - xy_a[:-1], axis=-1) if n > 1 else np.zeros(0)
    ch = channel_std(vis[0])
    ch_goal = channel_std((vis[0] - goal_v[0]).abs())
    return {
        "z_goal_l2": float(d_goal[0]),
        "z_goal_mse": float(vis_mse(vis[:1], goal_v).mean()),
        "z_goal_l2_mean_traj": float(d_goal.mean()),
        "consec_vis_l2_mean": float(consec.mean()) if consec.numel() else 0.0,
        "consec_vis_l2": consec.detach().cpu().numpy().astype(np.float32),
        "xy_step": xy_step.astype(np.float32),
        "channel_std_z": ch.astype(np.float32),
        "channel_std_goal_delta": ch_goal.astype(np.float32),
        "feature_std_mean": float(vis.reshape(n, -1).std(dim=-1).mean()),
    }


def encode_single_goal(model, goal_image, device):
    from hwm_faithful.data.env import encode_goal

    g = goal_image.unsqueeze(0).to(device) if goal_image.ndim == 3 else goal_image.to(device)
    return encode_goal(model.encoder, g)


def progress_from_first_actions(adapter, spec, actions_raw_first, idxs):
    """Execute first unnormalized actions; re-pin after each. Model-independent."""
    from hwm_faithful.eval.local_control import read_pinned

    rows = []
    start = np.asarray(spec["start_xy"], dtype=np.float64)
    tgt = np.asarray(spec["target_xy"], dtype=np.float64)
    d0 = float(np.linalg.norm(start - tgt))
    for i in idxs:
        obs = read_pinned(adapter, start, tgt)
        a = actions_raw_first[int(i)]
        nxt = adapter.step_raw(a)
        d1 = float(np.linalg.norm(nxt.xy - tgt))
        disp = float(np.linalg.norm(nxt.xy - obs.xy))
        rows.append(
            {
                "k": int(i),
                "xy_progress": d0 - d1,
                "xy_disp": disp,
            }
        )
    return rows


def save_plots(summary: dict, npz: dict, out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    def _save(fig, name):
        p = out_dir / name
        fig.tight_layout()
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(str(p))

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(npz["orig_xy_step"], npz["orig_enc_orig_consec"], s=12, alpha=0.55, label="original E on orig traj")
    ax.scatter(npz["orig_xy_step"], npz["orig_enc_ours_consec"], s=12, alpha=0.55, label="ours E on orig traj")
    ax.set_xlabel("physical step displacement (m)")
    ax.set_ylabel("encoder visual L2  ||E(o_{t+1})-E(o_t)||")
    ax.set_title("Physical vs encoder displacement (same orig frames)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    _save(fig, "encoder_vs_xy.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.hist(npz["orig_z_goal"], bins=12, alpha=0.6, label="original")
    ax.hist(npz["ours_z_goal"], bins=12, alpha=0.6, label="ours")
    ax.set_xlabel("||z_goal - z_t|| visual L2 at pin")
    ax.set_ylabel("trials")
    ax.set_title("Latent distance-to-goal at t=0")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, "latent_goal_distance.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.hist(npz["orig_delta_l2"].reshape(-1), bins=40, alpha=0.55, label="original", density=True)
    ax.hist(npz["ours_delta_l2"].reshape(-1), bins=40, alpha=0.55, label="ours", density=True)
    ax.set_xlabel("one-step residual L2  ||delta||")
    ax.set_ylabel("density")
    ax.set_title("Predictor residual magnitudes (shared actions)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, "predictor_residuals.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.hist(npz["orig_costs"].reshape(-1), bins=40, alpha=0.55, label="original", density=True)
    ax.hist(npz["ours_costs"].reshape(-1), bins=40, alpha=0.55, label="ours", density=True)
    ax.set_xlabel("MPPI rollout cost (K=500, shared actions)")
    ax.set_ylabel("density")
    ax.set_title("MPPI cost distributions")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, "mppi_costs.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.hist(npz["orig_traj_improve"].reshape(-1), bins=40, alpha=0.55, label="original", density=True)
    ax.hist(npz["ours_traj_improve"].reshape(-1), bins=40, alpha=0.55, label="ours", density=True)
    ax.set_xlabel("predicted latent goal improvement  ||z_t-z*|| - ||z_T-z*||")
    ax.set_ylabel("density")
    ax.set_title("Predicted latent goal-improvement")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, "pred_goal_improve.png")
    return paths


if __name__ == "__main__":
    import argparse

    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours-ckpt", default=str(OURS_CKPT))
    parser.add_argument("--art", default=str(ART))
    parser.add_argument("--local-art", default=str(LOCAL_ART))
    args = parser.parse_args()
    OURS_CKPT = Path(args.ours_ckpt)
    ART = Path(args.art)
    LOCAL_ART = Path(args.local_art)

    from hwm_faithful.data.env import encode_goal, original_env_importable, original_env_import_error
    from hwm_faithful.data.normalizer import ACTION_MEAN, ACTION_STD
    from hwm_faithful.eval.latent_diagnostics import (
        classify_failure,
        cost_geometry,
        select_divergent_trials,
        spearman,
    )
    from hwm_faithful.eval.local_control import (
        LocalTrialSpec,
        adapter_from_env,
        close_cached_envs,
        get_cached_env,
        read_pinned,
    )
    from hwm_faithful.eval.original_l1_adapter import load_original_l1_into_ours
    from hwm_faithful.losses.level1_objective import Level1Objective
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.planning.actions import unnormalize_action
    from hwm_faithful.planning.costs import RepresentationCost
    from hwm_faithful.training.checkpoint import apply_checkpoint, load_checkpoint

    ART.mkdir(parents=True, exist_ok=True)
    if not original_env_importable():
        print("env import failed", original_env_import_error(), flush=True)
        sys.exit(2)

    orig_lc = json.loads((LOCAL_ART / "original_results.json").read_text())
    ours_lc = json.loads((LOCAL_ART / "ours_results.json").read_text())
    specs_blob = json.loads((LOCAL_ART / "trial_specs.json").read_text())
    spec_by_id = {int(s["trial_id"]): s for s in specs_blob["trials"]}
    selected = select_divergent_trials(orig_lc, ours_lc, n=N_TRIALS)
    _json(ART / "selected_trials.json", {"n": len(selected), "trials": selected})
    print("selected", [s["trial_id"] for s in selected], flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    bundle = load_original_l1_into_ours(device=device)
    orig_model = bundle.ours.eval()
    ours_model = Level1WorldModel().to(device).eval()
    obj = Level1Objective().to(device)
    blob = load_checkpoint(OURS_CKPT, map_location=device)
    apply_checkpoint(
        blob, encoder=ours_model.encoder, predictor=ours_model.predictor, idm=obj.idm
    )
    orig_planner = make_planner(orig_model.predictor, device)
    ours_planner = make_planner(ours_model.predictor, device)
    cost_fn = RepresentationCost(sum_all_diffs=True)
    act_mean = ACTION_MEAN.to(device)
    act_std = ACTION_STD.to(device)

    torch.manual_seed(SEED)
    shared_act = shared_candidates(device)
    raw_first = unnormalize_action(shared_act[:, 0], mean=act_mean, std=act_std)
    prog_idx = np.linspace(0, NUM_SAMPLES - 1, N_PROGRESS_ACTIONS, dtype=int)

    rows = []
    orig_costs = []
    ours_costs = []
    orig_delta = []
    ours_delta = []
    orig_impr = []
    ours_impr = []
    orig_zgoal = []
    ours_zgoal = []
    orig_xy_step = []
    orig_e_orig = []
    orig_e_ours = []
    start_mismatches = 0

    for sel in selected:
        spec_d = spec_by_id[sel["trial_id"]]
        spec = LocalTrialSpec(
            trial_id=int(spec_d["trial_id"]),
            bucket=float(spec_d["bucket"]),
            source_index=int(spec_d["source_index"]),
            map_layout=str(spec_d["map_layout"]),
            start_xy=list(spec_d["start_xy"]),
            target_xy=list(spec_d["target_xy"]),
            designed_distance=float(spec_d["designed_distance"]),
        )
        print(f"trial {spec.trial_id} bucket {spec.bucket:.2f}", flush=True)
        env = get_cached_env(spec.map_layout)
        adapter = adapter_from_env(env)
        spec_dict = spec.as_dict()
        try:
            obs = read_pinned(adapter, spec.start_xy, spec.target_xy)
            o0_enc, o0_vis, o0_goal = encode_obs(
                orig_model, obs.image, obs.proprio, obs.goal_image, device
            )
            u0_enc, u0_vis, u0_goal = encode_obs(
                ours_model, obs.image, obs.proprio, obs.goal_image, device
            )
            o_pack, o_arr = predictor_and_cost_pack(
                orig_model, o0_enc.fused, o0_goal, shared_act, cost_fn
            )
            u_pack, u_arr = predictor_and_cost_pack(
                ours_model, u0_enc.fused, u0_goal, shared_act, cost_fn
            )
            prog = progress_from_first_actions(
                adapter, spec_dict, raw_first.detach().cpu(), prog_idx
            )
            prog_xy = np.asarray([p["xy_progress"] for p in prog], dtype=np.float64)
            o_c_sub = o_arr["costs"][prog_idx]
            u_c_sub = u_arr["costs"][prog_idx]
            sp_o = spearman(o_c_sub, prog_xy)
            sp_u = spearman(u_c_sub, prog_xy)

            obs = read_pinned(adapter, spec.start_xy, spec.target_xy)
            cl_o = closed_loop(
                orig_model,
                orig_planner,
                adapter,
                obs,
                device=device,
                seed=SEED + spec.trial_id,
            )
            obs = read_pinned(adapter, spec.start_xy, spec.target_xy)
            start_err = float(
                np.linalg.norm(np.asarray(obs.xy) - np.asarray(cl_o["start_xy"]))
            )
            if start_err > START_MATCH_TOL:
                start_mismatches += 1
            cl_u = closed_loop(
                ours_model,
                ours_planner,
                adapter,
                obs,
                device=device,
                seed=SEED + spec.trial_id,
            )
            enc_oo = encoder_on_traj(
                orig_model, cl_o["images"], cl_o["proprios"], cl_o["xy_traj"],
                cl_o["goal_image"], device,
            )
            enc_uo = encoder_on_traj(
                ours_model, cl_o["images"], cl_o["proprios"], cl_o["xy_traj"],
                cl_o["goal_image"], device,
            )
            enc_uu = encoder_on_traj(
                ours_model, cl_u["images"], cl_u["proprios"], cl_u["xy_traj"],
                cl_u["goal_image"], device,
            )
            enc_ou = encoder_on_traj(
                orig_model, cl_u["images"], cl_u["proprios"], cl_u["xy_traj"],
                cl_u["goal_image"], device,
            )
        except Exception as exc:
            print("FAIL", spec.trial_id, type(exc).__name__, exc, flush=True)
            rows.append(
                {
                    "trial_id": spec.trial_id,
                    "bucket": spec.bucket,
                    "env_ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        o_geo = cost_geometry(o_arr["costs"])
        u_geo = cost_geometry(u_arr["costs"])
        row = {
            "trial_id": spec.trial_id,
            "bucket": spec.bucket,
            "env_ok": True,
            "start_match_err": start_err,
            "orig_reduction": cl_o["distance_reduction"],
            "ours_reduction": cl_u["distance_reduction"],
            "orig_disp": cl_o["displacement"],
            "ours_disp": cl_u["displacement"],
            "encoder": {
                "orig_z_goal_l2": float(vis_l2(o0_vis, o0_goal)),
                "ours_z_goal_l2": float(vis_l2(u0_vis, u0_goal)),
                "orig_z_goal_mse": float(vis_mse(o0_vis, o0_goal)),
                "ours_z_goal_mse": float(vis_mse(u0_vis, u0_goal)),
                "orig_on_orig_traj_consec": enc_oo["consec_vis_l2_mean"],
                "ours_on_orig_traj_consec": enc_uo["consec_vis_l2_mean"],
                "orig_channel_std_mean": float(np.mean(enc_oo["channel_std_z"])),
                "ours_channel_std_mean": float(np.mean(enc_uu["channel_std_z"])),
            },
            "predictor": {"original": o_pack, "ours": u_pack},
            "mppi_cost": {"original": o_geo, "ours": u_geo},
            "cost_vs_progress_spearman": {"original": sp_o, "ours": sp_u},
            "closed_loop_finite": bool(cl_o["finite"] and cl_u["finite"]),
        }
        rows.append(row)
        orig_costs.append(o_arr["costs"])
        ours_costs.append(u_arr["costs"])
        orig_delta.append(o_arr["delta_l2"])
        ours_delta.append(u_arr["delta_l2"])
        orig_impr.append(o_arr["traj_improve"])
        ours_impr.append(u_arr["traj_improve"])
        orig_zgoal.append(row["encoder"]["orig_z_goal_l2"])
        ours_zgoal.append(row["encoder"]["ours_z_goal_l2"])
        orig_xy_step.append(enc_oo["xy_step"])
        orig_e_orig.append(enc_oo["consec_vis_l2"])
        orig_e_ours.append(enc_uo["consec_vis_l2"])

    ok = [r for r in rows if r.get("env_ok")]
    if not ok:
        _json(ART / "summary.json", {"n_ok": 0, "trials": rows, "error": "all trials failed"})
        print("all trials failed", flush=True)
        sys.exit(2)
    orig_costs_a = np.stack(orig_costs) if orig_costs else np.zeros((0, NUM_SAMPLES))
    ours_costs_a = np.stack(ours_costs) if ours_costs else np.zeros((0, NUM_SAMPLES))
    orig_delta_a = np.stack(orig_delta) if orig_delta else np.zeros((0, NUM_SAMPLES))
    ours_delta_a = np.stack(ours_delta) if ours_delta else np.zeros((0, NUM_SAMPLES))
    orig_impr_a = np.stack(orig_impr) if orig_impr else np.zeros((0, NUM_SAMPLES))
    ours_impr_a = np.stack(ours_impr) if ours_impr else np.zeros((0, NUM_SAMPLES))
    npz = {
        "orig_costs": orig_costs_a.astype(np.float32),
        "ours_costs": ours_costs_a.astype(np.float32),
        "orig_delta_l2": orig_delta_a.astype(np.float32),
        "ours_delta_l2": ours_delta_a.astype(np.float32),
        "orig_traj_improve": orig_impr_a.astype(np.float32),
        "ours_traj_improve": ours_impr_a.astype(np.float32),
        "orig_z_goal": np.asarray(orig_zgoal, dtype=np.float32),
        "ours_z_goal": np.asarray(ours_zgoal, dtype=np.float32),
        "orig_xy_step": np.concatenate(orig_xy_step) if orig_xy_step else np.zeros(0, np.float32),
        "orig_enc_orig_consec": np.concatenate(orig_e_orig) if orig_e_orig else np.zeros(0, np.float32),
        "orig_enc_ours_consec": np.concatenate(orig_e_ours) if orig_e_ours else np.zeros(0, np.float32),
        "trial_ids": np.asarray([r["trial_id"] for r in ok], dtype=np.int32),
    }
    np.savez_compressed(ART / "arrays.npz", **npz)

    def _mean(key_path, side=None):
        vals = []
        for r in ok:
            cur = r
            for k in key_path:
                cur = cur[k]
            vals.append(float(cur))
        return float(np.mean(vals)) if vals else float("nan")

    enc_delta_orig = _mean(("encoder", "orig_on_orig_traj_consec"))
    enc_delta_ours = _mean(("encoder", "ours_on_orig_traj_consec"))
    zgoal_orig = _mean(("encoder", "orig_z_goal_l2"))
    zgoal_ours = _mean(("encoder", "ours_z_goal_l2"))
    res_orig = _mean(("predictor", "original", "delta_l2_mean"))
    res_ours = _mean(("predictor", "ours", "delta_l2_mean"))
    spr_orig = _mean(("predictor", "original", "action_spread_rms"))
    spr_ours = _mean(("predictor", "ours", "action_spread_rms"))
    cv_o = float(np.nanmean([r["mppi_cost"]["original"]["cv"] for r in ok]))
    cv_u = float(np.nanmean([r["mppi_cost"]["ours"]["cv"] for r in ok]))
    sp_o = float(np.nanmean([r["cost_vs_progress_spearman"]["original"] for r in ok]))
    sp_u = float(np.nanmean([r["cost_vs_progress_spearman"]["ours"] for r in ok]))
    imp_std_o = _mean(("predictor", "original", "traj_improve_std"))
    imp_std_u = _mean(("predictor", "ours", "traj_improve_std"))

    def ratio(a, b):
        if not np.isfinite(a) or abs(a) < 1e-12:
            return float("nan")
        return float(b / a)

    decision = classify_failure(
        encoder_delta_ratio=ratio(enc_delta_orig, enc_delta_ours),
        encoder_goal_ratio=ratio(zgoal_orig, zgoal_ours),
        residual_ratio=ratio(res_orig, res_ours),
        action_spread_ratio=ratio(spr_orig, spr_ours),
        cost_cv_orig=cv_o,
        cost_cv_ours=cv_u,
        spearman_orig=sp_o,
        spearman_ours=sp_u,
        pred_improve_std_ratio=ratio(imp_std_o, imp_std_u),
    )
    table = [
        {
            "trial_id": r["trial_id"],
            "bucket": r["bucket"],
            "orig_red": r["orig_reduction"],
            "ours_red": r["ours_reduction"],
            "orig_z_goal": r["encoder"]["orig_z_goal_l2"],
            "ours_z_goal": r["encoder"]["ours_z_goal_l2"],
            "orig_consec": r["encoder"]["orig_on_orig_traj_consec"],
            "ours_consec": r["encoder"]["ours_on_orig_traj_consec"],
            "orig_delta": r["predictor"]["original"]["delta_l2_mean"],
            "ours_delta": r["predictor"]["ours"]["delta_l2_mean"],
            "orig_spread": r["predictor"]["original"]["action_spread_rms"],
            "ours_spread": r["predictor"]["ours"]["action_spread_rms"],
            "orig_cost_cv": r["mppi_cost"]["original"]["cv"],
            "ours_cost_cv": r["mppi_cost"]["ours"]["cv"],
            "orig_cost_range": r["mppi_cost"]["original"]["best_vs_worst"],
            "ours_cost_range": r["mppi_cost"]["ours"]["best_vs_worst"],
            "orig_spearman": r["cost_vs_progress_spearman"]["original"],
            "ours_spearman": r["cost_vs_progress_spearman"]["ours"],
        }
        for r in ok
    ]
    plots = save_plots({"rows": ok}, npz, ART)
    summary = {
        "n_selected": len(selected),
        "n_ok": len(ok),
        "start_mismatches": start_mismatches,
        "all_matched": start_mismatches == 0 and len(ok) == N_TRIALS,
        "shared_mppi": {
            "K": NUM_SAMPLES,
            "T": PLANNING_HORIZON,
            "U0": "zeros",
            "noise_sigma_variance": 5.0,
        },
        "means": {
            "orig_reduction": float(np.mean([r["orig_reduction"] for r in ok])),
            "ours_reduction": float(np.mean([r["ours_reduction"] for r in ok])),
            "encoder_consec_orig_on_orig_traj": enc_delta_orig,
            "encoder_consec_ours_on_orig_traj": enc_delta_ours,
            "z_goal_l2_orig": zgoal_orig,
            "z_goal_l2_ours": zgoal_ours,
            "delta_l2_orig": res_orig,
            "delta_l2_ours": res_ours,
            "action_spread_orig": spr_orig,
            "action_spread_ours": spr_ours,
            "cost_cv_orig": cv_o,
            "cost_cv_ours": cv_u,
            "cost_vs_progress_spearman_orig": sp_o,
            "cost_vs_progress_spearman_ours": sp_u,
            "traj_improve_mean_orig": _mean(("predictor", "original", "traj_improve_mean")),
            "traj_improve_mean_ours": _mean(("predictor", "ours", "traj_improve_mean")),
            "traj_improve_std_orig": imp_std_o,
            "traj_improve_std_ours": imp_std_u,
            "frac_pred_improve_orig": _mean(("predictor", "original", "frac_pred_improve")),
            "frac_pred_improve_ours": _mean(("predictor", "ours", "frac_pred_improve")),
        },
        "ratios_ours_over_orig": {
            "encoder_consec": ratio(enc_delta_orig, enc_delta_ours),
            "z_goal_l2": ratio(zgoal_orig, zgoal_ours),
            "delta_l2": ratio(res_orig, res_ours),
            "action_spread": ratio(spr_orig, spr_ours),
            "pred_improve_std": ratio(imp_std_o, imp_std_u),
        },
        "decision": decision,
        "table": table,
        "plots": plots,
        "trials": rows,
    }
    _json(ART / "summary.json", summary)
    close_cached_envs()
    print(json.dumps({k: summary[k] for k in summary if k != "trials"}, indent=2, default=str), flush=True)
    print("DONE latent-diag", decision["letter"], "matched", summary["all_matched"], flush=True)
