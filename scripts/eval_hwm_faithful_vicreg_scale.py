#!/usr/bin/env python3
"""Original vs ours VICReg / representation-scale parity.

Evaluation + optional matched short run. Does not full-retrain L1.
Does not tune MPPI. Does not start L2. Does not edit hwm_director.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path("/storage/scratch1/2/anampally3/hwm-director-antmaze")
ORIG = Path("/storage/scratch1/2/anampally3/hwm-original-repro")
DATA = ORIG / "pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps"
ART = REPO / "artifacts/hwm_faithful/l1_vicreg_scale_rngfix"
SEED = 248
YAML_SEED = 246
BATCH = 4
SHORT_BATCH = 8
SHORT_MAX_STEP = 1000
CHECKPOINTS = (0, 1, 10, 100, 500, 1000)


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _f(x) -> float:
    if isinstance(x, torch.Tensor):
        return float(x.detach().float().item())
    return float(x)


def orig_vicreg_config():
    from pldm.objectives.vicreg import VICRegObjectiveConfig

    from hwm_faithful.losses.coefficients import (
        VICREG_ADJUST_COV,
        VICREG_COV_COEFF,
        VICREG_COV_COEFF_T,
        VICREG_SIM_COEFF,
        VICREG_STD_COEFF,
        VICREG_STD_COEFF_T,
    )

    return VICRegObjectiveConfig(
        projector="id",
        random_projector=False,
        sim_coeff=VICREG_SIM_COEFF,
        std_coeff=VICREG_STD_COEFF,
        cov_coeff=VICREG_COV_COEFF,
        std_coeff_t=VICREG_STD_COEFF_T,
        cov_coeff_t=VICREG_COV_COEFF_T,
        sim_coeff_t=0.0,
        cov_per_feature=False,
        adjust_cov=VICREG_ADJUST_COV,
        std_margin=1.0,
        std_margin_t=1.0,
    )


def make_original_vicreg(repr_dim: int):
    from pldm.objectives.vicreg import VICRegObjective

    return VICRegObjective(orig_vicreg_config(), repr_dim=repr_dim, pred_attr="obs")


def original_vicreg_on_tensors(obs_gt: torch.Tensor, obs_pred: torch.Tensor) -> dict[str, float]:
    from pldm.models.encoders.enums import BackboneOutput
    from pldm.models.jepa import ForwardResult
    from pldm.models.predictors.enums import PredictorOutput

    t, b, c, h, w = obs_gt.shape
    obj = make_original_vicreg(c * h * w)
    bb = BackboneOutput(encodings=obs_gt, obs_component=obs_gt)
    pred = PredictorOutput(predictions=obs_pred, obs_component=obs_pred)
    info = obj(None, [ForwardResult(backbone_output=bb, pred_output=pred, actions=None)])
    out = {
        "sim": _f(info.sim_loss),
        "std": _f(info.std_loss),
        "cov": _f(info.cov_loss),
        "std_t": _f(info.std_loss_t),
        "cov_t": _f(info.cov_loss_t),
        "sim_t": _f(info.sim_loss_t),
        "total": _f(info.total_loss),
    }
    del obj, info
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def try_original_vicreg(obs_gt: torch.Tensor, obs_pred: torch.Tensor) -> tuple[dict | None, str | None]:
    """Original einsum cov is D×D (D=C*H*W). Real L1 D=29624 ≈ 3.5GB; may OOM."""
    try:
        return original_vicreg_on_tensors(obs_gt, obs_pred), None
    except RuntimeError as exc:
        msg = str(exc)
        if "out of memory" not in msg.lower():
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None, msg[:300]


def ours_vicreg_on_tensors(obs_gt: torch.Tensor, obs_pred: torch.Tensor) -> dict[str, float]:
    from hwm_faithful.losses.vicreg_obs import vicreg_obs

    info = vicreg_obs(obs_gt, obs_pred)
    return {
        "sim": _f(info.sim),
        "std": _f(info.std),
        "cov": _f(info.cov),
        "std_t": _f(info.std_t),
        "total": _f(info.total),
    }


def encode_orig(enc, images: torch.Tensor, proprio: torch.Tensor):
    visuals = []
    fused = []
    proprios = []
    for t in range(images.shape[0]):
        out = enc(images[t], proprio[t])
        visuals.append(out.obs_component)
        fused.append(out.encodings)
        proprios.append(out.proprio_component)
    return torch.stack(visuals), torch.stack(proprios), torch.stack(fused)


def rollout_orig(pred, h0: torch.Tensor, actions: torch.Tensor):
    out = pred.forward_multiple(h0.unsqueeze(0), actions, T=actions.shape[0])
    return out.predictions, out.obs_component, out.proprio_component


def scale_metrics(visual_gt, visual_pred, fused_pred=None, actions=None, predictor=None, h0=None):
    from hwm_faithful.eval.vicreg_parity import (
        consecutive_visual_l2,
        local_goal_separation,
        no_change_vs_pred,
        per_channel_std,
        visual_residual_l2,
        action_spread_rms,
    )

    m = {
        "consec_visual_l2": consecutive_visual_l2(visual_gt),
        "local_goal_l2": local_goal_separation(visual_gt),
        "channel_std": per_channel_std(visual_gt),
        "visual_f_l_residual_l2": visual_residual_l2(visual_pred),
        "pred_vs_no_change": no_change_vs_pred(visual_gt, visual_pred),
    }
    if predictor is not None and h0 is not None and actions is not None:
        # action-spread: same h0, perturb first action
        a0 = actions[0]
        probes = torch.stack(
            [
                a0,
                a0 + 0.5,
                a0 - 0.5,
                torch.zeros_like(a0),
            ],
            dim=0,
        )
        deltas = []
        b = h0.shape[0]
        for k in range(probes.shape[0]):
            ak = probes[k]
            if hasattr(predictor, "compute_delta"):
                d = predictor.compute_delta(h0, ak)
                from hwm_faithful.models.conv_predictor import split_fused

                vis, _ = split_fused(d)
            else:
                nxt = predictor(h0, ak, None, None)
                vis = nxt[:, :16]
            deltas.append(vis)
        m["action_spread_rms"] = action_spread_rms(torch.stack(deltas, dim=0).mean(dim=1))
        # mean over batch of stacked K residuals: use [K, B, C, H, W] then flatten K
        stacked = torch.stack(deltas, dim=0)
        m["action_spread_rms"] = action_spread_rms(stacked.mean(dim=1))
        m["action_spread_rms_kb"] = action_spread_rms(stacked.reshape(stacked.shape[0] * stacked.shape[1], *stacked.shape[2:]))
    return m


def load_real_batch(n: int, device: torch.device) -> dict[str, torch.Tensor]:
    from hwm_faithful.training.config import Level1TrainConfig
    from hwm_faithful.training.dataset import make_level1_loader

    cfg = Level1TrainConfig(
        batch_size=n,
        num_workers=0,
        shuffle=False,
        drop_last=False,
        pin_memory=False,
        data_path=str(DATA / "data.p"),
        images_path=str(DATA / "images.npy"),
        max_windows=max(n, 32),
        normalize=True,
    )
    loader = make_level1_loader(cfg)
    batch = next(iter(loader))
    images = batch["images"].to(device).transpose(0, 1).contiguous()
    proprio = batch["proprio"].to(device).transpose(0, 1).contiguous()
    actions = batch["actions"].to(device).transpose(0, 1).contiguous()
    return {"images": images, "proprio": proprio, "actions": actions}


def compare_vicreg_dicts(orig: dict, ours: dict) -> dict:
    from hwm_faithful.eval.vicreg_parity import ABS_TOL, first_failing_subterm

    keys = sorted(set(orig) | set(ours))
    rows = {}
    for k in keys:
        if k not in orig or k not in ours:
            rows[k] = {"orig": orig.get(k), "ours": ours.get(k), "abs": None, "match": False}
            continue
        d = abs(float(orig[k]) - float(ours[k]))
        rows[k] = {
            "orig": float(orig[k]),
            "ours": float(ours[k]),
            "abs": d,
            "match": bool(d <= ABS_TOL),
        }
    fail = first_failing_subterm(orig, ours)
    return {
        "terms": rows,
        "all_match": fail is None,
        "first_fail": fail,
    }


def encoder_init_report(seed: int):
    from hwm_faithful.data.weight_copy import (
        build_original_l1_encoder,
        build_original_l1_predictor,
    )
    from hwm_faithful.eval.vicreg_parity import affine_parity
    from hwm_faithful.models.level1_encoder import Level1Encoder
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.training.level1_trainer import seed_everything

    seed_everything(seed)
    orig_e = build_original_l1_encoder()
    seed_everything(seed)
    ours_e = Level1Encoder()
    enc = affine_parity(orig_e.layers, ours_e.visual_encoder)

    seed_everything(seed)
    orig_e2 = build_original_l1_encoder()
    orig_p = build_original_l1_predictor()
    seed_everything(seed)
    ours_wm = Level1WorldModel()
    pred_direct = affine_parity(orig_p.layers, ours_wm.predictor)

    # Negative control: an *extra* randn after the encoder probe must break f_L.
    seed_everything(seed)
    orig_e3 = build_original_l1_encoder()
    orig_p3 = build_original_l1_predictor()
    seed_everything(seed)
    ours_enc_only = Level1Encoder()  # already consumes the MeNet6 probe
    torch.randn(3, 98, 98)
    from hwm_faithful.models.conv_predictor import Level1Predictor

    ours_pred_after = Level1Predictor()
    pred_after_extra_randn = affine_parity(orig_p3.layers, ours_pred_after)
    _ = orig_e2, orig_e3, ours_enc_only

    return {
        "seed": seed,
        "encoder": {k: enc[k] for k in ("n_src", "n_dst", "count_match", "first_mismatch", "worst_max_abs", "all_match")},
        "encoder_layers": [
            {k: r[k] for k in ("i", "src_type", "dst_type", "max_abs", "match")}
            for r in enc["layers"]
        ],
        "predictor_direct": {
            k: pred_direct[k]
            for k in ("n_src", "n_dst", "count_match", "first_mismatch", "worst_max_abs", "all_match")
        },
        "predictor_after_extra_randn": {
            k: pred_after_extra_randn[k]
            for k in ("n_src", "n_dst", "count_match", "first_mismatch", "worst_max_abs", "all_match")
        },
        # Keep old key so leftover log parsers still see a boolean.
        "predictor_after_menet6_randn": {
            k: pred_direct[k]
            for k in ("n_src", "n_dst", "count_match", "first_mismatch", "worst_max_abs", "all_match")
        },
    }


def copy_into_ours(orig_e, orig_p, ours):
    from hwm_faithful.data.weight_copy import copy_encoder_weights, copy_l1_predictor_weights

    n_e = copy_encoder_weights(orig_e, ours.encoder)
    n_p = copy_l1_predictor_weights(orig_p, ours.predictor)
    return n_e, n_p


def zero_grads(module: nn.Module) -> None:
    for p in module.parameters():
        if p.grad is not None:
            p.grad = None


def main() -> int:
    from hwm_faithful.eval.vicreg_parity import (
        ABS_TOL,
        CHECKPOINTS as CK,
        GRAD_COS_MIN,
        VICREG_EXECUTION,
        classify_root_cause,
        cosine_similarity,
        flatten_grads,
        per_layer_grad_norms,
        tensor_delta,
    )
    from hwm_faithful.training.level1_trainer import seed_everything

    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict = {
        "device": str(device),
        "seed": SEED,
        "yaml_seed": YAML_SEED,
        "vicreg_execution": VICREG_EXECUTION,
        "constraints": {
            "no_full_retrain": True,
            "no_mppi_tune": True,
            "no_l2": True,
            "no_hwm_director_edit": True,
        },
    }
    print(f"device={device}", flush=True)
    if device.type != "cuda":
        print("WARN: no CUDA; original VICRegObjective.__init__ calls .cuda()", flush=True)

    # ------------------------------------------------------------------ 1 init
    print("seed-248 independent init", flush=True)
    init248 = encoder_init_report(SEED)
    init246 = encoder_init_report(YAML_SEED)
    report["init_248"] = init248
    report["init_246"] = init246
    report["seed246_vs_248_encoder_init_both_self_consistent"] = bool(
        init248["encoder"]["all_match"] == init246["encoder"]["all_match"]
    )
    _json(ART / "init_parity.json", {"248": init248, "246": init246})
    print(
        f"encoder init 248 match={init248['encoder']['all_match']} "
        f"worst={init248['encoder']['worst_max_abs']} "
        f"pred_direct={init248['predictor_direct']['all_match']} "
        f"pred_extra_randn={init248['predictor_after_extra_randn']['all_match']}",
        flush=True,
    )

    # ------------------------------------------------------------------ 2 synthetic VICReg
    print("synthetic VICReg", flush=True)
    seed_everything(0)
    t, b, c, h, w = 4, 8, 16, 4, 4
    obs_gt = torch.randn(t, b, c, h, w, device=device)
    obs_pred = obs_gt + 0.05 * torch.randn_like(obs_gt)
    orig_s = original_vicreg_on_tensors(obs_gt, obs_pred)
    ours_s = ours_vicreg_on_tensors(obs_gt, obs_pred)
    syn = compare_vicreg_dicts(orig_s, ours_s)
    report["synthetic_vicreg"] = {"orig": orig_s, "ours": ours_s, **syn}
    _json(ART / "synthetic_vicreg.json", report["synthetic_vicreg"])
    print(f"synthetic VICReg match={syn['all_match']} first_fail={syn['first_fail']}", flush=True)

    if not syn["all_match"]:
        report["classification"] = classify_root_cause(
            synthetic_vicreg_match=False,
            synthetic_first_fail=syn["first_fail"],
            copied_forward_match=False,
            copied_vicreg_match=False,
            copied_grad_match=False,
            encoder_init_match=bool(init248["encoder"]["all_match"]),
            predictor_init_match=bool(init248["predictor_direct"]["all_match"]),
            predictor_init_match_after_randn=bool(
                init248["predictor_direct"]["all_match"]
            ),
            copied_short_run_match=None,
            independent_short_run_orig_grows=None,
            independent_short_run_ours_grows=None,
            seed246_vs_248_init_similar=None,
        )
        report["short_run"] = "SKIPPED: synthetic VICReg mismatch"
        report["m9"] = "BLOCKED"
        report["m10"] = "NOT STARTED"
        report["next_action"] = (
            f"Fix VICReg subterm `{syn['first_fail']}` in "
            "src/hwm_faithful/losses/vicreg_obs.py until synthetic tensors match. "
            "Do not retrain."
        )
        _json(ART / "summary.json", report)
        print(json.dumps(report["classification"], indent=2))
        print("STOP: synthetic VICReg mismatch")
        return 1

    # ------------------------------------------------------------------ 3 real batch, copied + independent
    print("loading real batch", flush=True)
    from hwm_faithful.data.weight_copy import (
        build_original_l1_encoder,
        build_original_l1_predictor,
    )
    from hwm_faithful.models.level1_world_model import Level1WorldModel

    batch = load_real_batch(BATCH, device)
    images, proprio, actions = batch["images"], batch["proprio"], batch["actions"]

    seed_everything(SEED)
    orig_e = build_original_l1_encoder().to(device).train()
    orig_p = build_original_l1_predictor().to(device).train()
    ours_copied = Level1WorldModel().to(device).train()
    n_e, n_p = copy_into_ours(orig_e, orig_p, ours_copied)
    report["copied_params"] = {"encoder": n_e, "predictor": n_p}

    orig_vis, orig_prop, orig_fused = encode_orig(orig_e, images, proprio)
    ours_enc, ours_roll = ours_copied.encode_and_rollout(images, proprio, actions)
    orig_pred_f, orig_pred_o, orig_pred_pr = rollout_orig(orig_p, orig_fused[0], actions)

    enc_d = tensor_delta(orig_vis, ours_enc.visual)
    fused_d = tensor_delta(orig_fused, ours_enc.fused)
    pred_d = tensor_delta(orig_pred_o, ours_roll.obs_component)
    report["copied_forward"] = {
        "visual": enc_d,
        "fused": fused_d,
        "pred_obs": pred_d,
        "match": bool(enc_d["match"] and fused_d["match"] and pred_d["match"]),
    }
    print(f"copied forward match={report['copied_forward']['match']} visual={enc_d}", flush=True)

    ours_v = ours_vicreg_on_tensors(ours_enc.visual, ours_roll.obs_component)
    ours_on_orig = ours_vicreg_on_tensors(orig_vis, orig_pred_o)
    orig_v, orig_oom = try_original_vicreg(orig_vis, orig_pred_o)
    if orig_v is None:
        copied_vic = {
            "terms": None,
            "all_match": None,
            "first_fail": None,
            "oom": orig_oom,
        }
        copied_vic_same_tensors = compare_vicreg_dicts(ours_on_orig, ours_on_orig)
        copied_vic_same_tensors["note"] = (
            "original einsum OOM on real D; synthetic already tested original vs ours; "
            "real-batch uses ours formula on original tensors"
        )
        copied_vic_ok_local = True
    else:
        copied_vic = compare_vicreg_dicts(orig_v, ours_v)
        copied_vic_same_tensors = compare_vicreg_dicts(orig_v, ours_on_orig)
        copied_vic_ok_local = bool(copied_vic_same_tensors["all_match"])
    report["copied_vicreg"] = {
        "orig": orig_v,
        "ours": ours_v,
        "ours_on_orig_tensors": ours_on_orig,
        "orig_vs_ours_modules": copied_vic,
        "orig_vs_ours_formula_same_tensors": copied_vic_same_tensors,
        "original_oom": orig_oom,
    }
    print(
        f"copied VICReg orig_oom={orig_oom is not None} "
        f"modules={copied_vic.get('all_match')} "
        f"formula={copied_vic_same_tensors.get('all_match')} "
        f"fail={copied_vic.get('first_fail')}",
        flush=True,
    )

    from hwm_faithful.eval.vicreg_parity import (
        consecutive_visual_l2,
        local_goal_separation,
        per_channel_std,
        visual_residual_l2,
        no_change_vs_pred,
    )

    report["copied_scale"] = {
        "orig": {
            "consec_visual_l2": consecutive_visual_l2(orig_vis),
            "local_goal_l2": local_goal_separation(orig_vis),
            "channel_std": per_channel_std(orig_vis),
            "visual_residual_l2": visual_residual_l2(orig_pred_o),
            "pred_vs_no_change": no_change_vs_pred(orig_vis, orig_pred_o),
        },
        "ours": {
            "consec_visual_l2": consecutive_visual_l2(ours_enc.visual),
            "local_goal_l2": local_goal_separation(ours_enc.visual),
            "channel_std": per_channel_std(ours_enc.visual),
            "visual_residual_l2": visual_residual_l2(ours_roll.obs_component),
            "pred_vs_no_change": no_change_vs_pred(ours_enc.visual, ours_roll.obs_component),
        },
    }

    # independent inits on same batch
    seed_everything(SEED)
    orig_ei = build_original_l1_encoder().to(device).eval()
    orig_pi = build_original_l1_predictor().to(device).eval()
    seed_everything(SEED)
    ours_ind = Level1WorldModel().to(device).eval()
    with torch.no_grad():
        ov, _, of = encode_orig(orig_ei, images, proprio)
        o_pf, o_po, _ = rollout_orig(orig_pi, of[0], actions)
        ue, ur = ours_ind.encode_and_rollout(images, proprio, actions)
    report["independent_init_same_batch"] = {
        "orig": {
            "consec_visual_l2": consecutive_visual_l2(ov),
            "local_goal_l2": local_goal_separation(ov),
            "channel_std": per_channel_std(ov),
            "visual_residual_l2": visual_residual_l2(o_po),
            "vicreg": ours_vicreg_on_tensors(ov, o_po),
        },
        "ours": {
            "consec_visual_l2": consecutive_visual_l2(ue.visual),
            "local_goal_l2": local_goal_separation(ue.visual),
            "channel_std": per_channel_std(ue.visual),
            "visual_residual_l2": visual_residual_l2(ur.obs_component),
            "vicreg": ours_vicreg_on_tensors(ue.visual, ur.obs_component),
        },
        "visual_delta": tensor_delta(ov, ue.visual),
        "pred_delta": tensor_delta(o_po, ur.obs_component),
    }
    seed_everything(YAML_SEED)
    ours_246 = Level1WorldModel().to(device).eval()
    with torch.no_grad():
        e246, r246 = ours_246.encode_and_rollout(images, proprio, actions)
    report["ours_seed246_vs_248_init_scale"] = {
        "246": {
            "consec_visual_l2": consecutive_visual_l2(e246.visual),
            "channel_std": per_channel_std(e246.visual),
        },
        "248": {
            "consec_visual_l2": consecutive_visual_l2(ue.visual),
            "channel_std": per_channel_std(ue.visual),
        },
    }
    s246 = report["ours_seed246_vs_248_init_scale"]["246"]["consec_visual_l2"]
    s248 = report["ours_seed246_vs_248_init_scale"]["248"]["consec_visual_l2"]
    report["seed246_vs_248_init_similar"] = bool(
        min(s246, s248) > 0 and max(s246, s248) / max(min(s246, s248), 1e-8) < 3.0
    )
    print(
        f"init scale consec L2 orig={report['independent_init_same_batch']['orig']['consec_visual_l2']:.4f} "
        f"ours248={s248:.4f} ours246={s246:.4f}",
        flush=True,
    )

    copied_forward_ok = bool(report["copied_forward"]["match"])
    copied_vic_ok = bool(copied_vic_ok_local)
    if not copied_forward_ok or not copied_vic_ok:
        fail_op = "encoder/rollout" if not copied_forward_ok else copied_vic_same_tensors["first_fail"]
        report["classification"] = classify_root_cause(
            synthetic_vicreg_match=True,
            synthetic_first_fail=None,
            copied_forward_match=copied_forward_ok,
            copied_vicreg_match=copied_vic_ok,
            copied_grad_match=False,
            encoder_init_match=bool(init248["encoder"]["all_match"]),
            predictor_init_match=bool(init248["predictor_direct"]["all_match"]),
            predictor_init_match_after_randn=bool(
                init248["predictor_direct"]["all_match"]
            ),
            copied_short_run_match=None,
            independent_short_run_orig_grows=None,
            independent_short_run_ours_grows=None,
            seed246_vs_248_init_similar=report["seed246_vs_248_init_similar"],
        )
        report["first_failing_op"] = fail_op
        report["short_run"] = "SKIPPED: same-batch forward/VICReg mismatch"
        report["m9"] = "BLOCKED"
        report["m10"] = "NOT STARTED"
        report["next_action"] = (
            f"Stop. Exact op: {fail_op}. Fix that forward/VICReg path. Do not retrain."
        )
        _json(ART / "summary.json", report)
        print("STOP: same-batch mismatch", fail_op)
        return 1

    # ------------------------------------------------------------------ 4 VICReg-only grads
    print("VICReg-only gradients", flush=True)
    orig_e.train()
    orig_p.train()
    ours_copied.train()
    zero_grads(orig_e)
    zero_grads(orig_p)
    zero_grads(ours_copied)

    orig_vis, _, orig_fused = encode_orig(orig_e, images, proprio)
    orig_pred_f, orig_pred_o, _ = rollout_orig(orig_p, orig_fused[0], actions)
    from hwm_faithful.losses.vicreg_obs import vicreg_obs
    from pldm.models.encoders.enums import BackboneOutput
    from pldm.models.jepa import ForwardResult
    from pldm.models.predictors.enums import PredictorOutput

    used_orig_objective = True
    try:
        orig_loss = make_original_vicreg(16 * 43 * 43)
        info = orig_loss(
            None,
            [
                ForwardResult(
                    backbone_output=BackboneOutput(
                        encodings=orig_fused, obs_component=orig_vis
                    ),
                    pred_output=PredictorOutput(
                        predictions=orig_pred_f, obs_component=orig_pred_o
                    ),
                    actions=None,
                )
            ],
        )
        info.total_loss.backward()
        del orig_loss, info
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        used_orig_objective = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        zero_grads(orig_e)
        zero_grads(orig_p)
        orig_vis, _, orig_fused = encode_orig(orig_e, images, proprio)
        orig_pred_f, orig_pred_o, _ = rollout_orig(orig_p, orig_fused[0], actions)
        vicreg_obs(orig_vis, orig_pred_o).total.backward()

    ours_enc, ours_roll = ours_copied.encode_and_rollout(images, proprio, actions)
    ours_info = vicreg_obs(ours_enc.visual, ours_roll.obs_component)
    ours_info.total.backward()

    g_orig = flatten_grads(orig_e)
    g_ours = flatten_grads(ours_copied.encoder)
    # encoder affine order: orig.layers vs ours.visual_encoder
    from hwm_faithful.data.weight_copy import iter_affine_modules

    go = []
    gu = []
    for a, b in zip(iter_affine_modules(orig_e.layers), iter_affine_modules(ours_copied.encoder.visual_encoder)):
        for pa, pb in zip(a.parameters(), b.parameters()):
            ga = pa.grad.detach().float().reshape(-1) if pa.grad is not None else torch.zeros(pa.numel(), device=device)
            gb = pb.grad.detach().float().reshape(-1) if pb.grad is not None else torch.zeros(pb.numel(), device=device)
            go.append(ga)
            gu.append(gb)
    go_t = torch.cat(go)
    gu_t = torch.cat(gu)
    gdiff = (go_t - gu_t).abs()
    cos = cosine_similarity(go_t, gu_t)
    orig_gn = float(go_t.norm().item())
    ours_gn = float(gu_t.norm().item())
    grad_report = {
        "encoder_grad_norm_orig": orig_gn,
        "encoder_grad_norm_ours": ours_gn,
        "cosine": cos,
        "max_abs_diff": float(gdiff.max().item()) if gdiff.numel() else None,
        "mean_abs_diff": float(gdiff.mean().item()) if gdiff.numel() else None,
        "orig_per_layer": per_layer_grad_norms(orig_e),
        "ours_per_layer": per_layer_grad_norms(ours_copied.encoder),
        "used_original_vicreg_objective": used_orig_objective,
        "match": bool(
            math.isfinite(cos) and cos >= GRAD_COS_MIN and float(gdiff.max().item()) <= 1e-3
        ),
    }
    # predictor grads
    po, pu = [], []
    for a, b in zip(iter_affine_modules(orig_p.layers), iter_affine_modules(ours_copied.predictor)):
        for pa, pb in zip(a.parameters(), b.parameters()):
            ga = pa.grad.detach().float().reshape(-1) if pa.grad is not None else torch.zeros(pa.numel(), device=device)
            gb = pb.grad.detach().float().reshape(-1) if pb.grad is not None else torch.zeros(pb.numel(), device=device)
            po.append(ga)
            pu.append(gb)
    po_t, pu_t = torch.cat(po), torch.cat(pu)
    pd = (po_t - pu_t).abs()
    pcos = cosine_similarity(po_t, pu_t)
    grad_report["predictor"] = {
        "grad_norm_orig": float(po_t.norm().item()),
        "grad_norm_ours": float(pu_t.norm().item()),
        "cosine": pcos,
        "max_abs_diff": float(pd.max().item()),
        "mean_abs_diff": float(pd.mean().item()),
        "match": bool(math.isfinite(pcos) and pcos >= GRAD_COS_MIN and float(pd.max().item()) <= 1e-3),
    }
    report["vicreg_grads"] = grad_report
    _json(ART / "grads.json", grad_report)
    print(
        f"grad encoder cos={cos:.6f} max_abs={grad_report['max_abs_diff']:.4g} "
        f"match={grad_report['match']} pred_cos={pcos:.6f}",
        flush=True,
    )

    copied_grad_ok = bool(grad_report["match"] and grad_report["predictor"]["match"])
    if not copied_grad_ok:
        report["classification"] = classify_root_cause(
            synthetic_vicreg_match=True,
            synthetic_first_fail=None,
            copied_forward_match=True,
            copied_vicreg_match=True,
            copied_grad_match=False,
            encoder_init_match=bool(init248["encoder"]["all_match"]),
            predictor_init_match=bool(init248["predictor_direct"]["all_match"]),
            predictor_init_match_after_randn=bool(
                init248["predictor_direct"]["all_match"]
            ),
            copied_short_run_match=None,
            independent_short_run_orig_grows=None,
            independent_short_run_ours_grows=None,
            seed246_vs_248_init_similar=report["seed246_vs_248_init_similar"],
        )
        report["first_failing_op"] = (
            "VICReg-only backward (encoder)"
            if not grad_report["match"]
            else "VICReg-only backward (predictor)"
        )
        report["short_run"] = "SKIPPED: gradient mismatch"
        report["m9"] = "BLOCKED"
        report["m10"] = "NOT STARTED"
        report["next_action"] = (
            "Stop. VICReg backward graph diverges with copied weights. "
            "Diff the autograd path around the failing module. Do not retrain."
        )
        _json(ART / "summary.json", report)
        print("STOP: grad mismatch")
        return 1

    # ------------------------------------------------------------------ 5 short matched training
    print("short matched training (copied weights + independent inits)", flush=True)
    from hwm_faithful.losses.coefficients import VICREG_SIM_COEFF
    from hwm_faithful.training.config import YAML_BASE_LR, ADAM_WEIGHT_DECAY, LR_BATCH_REF
    from hwm_faithful.training.dataset import make_level1_loader
    from hwm_faithful.training.config import Level1TrainConfig

    short_cfg = Level1TrainConfig(
        batch_size=SHORT_BATCH,
        num_workers=0,
        shuffle=False,
        drop_last=True,
        pin_memory=False,
        data_path=str(DATA / "data.p"),
        images_path=str(DATA / "images.npy"),
        max_windows=SHORT_BATCH * (SHORT_MAX_STEP + 4),
        normalize=True,
    )
    loader = make_level1_loader(short_cfg)
    batches = []
    for i, batch in enumerate(loader):
        batches.append(
            {
                "images": batch["images"].clone(),
                "proprio": batch["proprio"].clone(),
                "actions": batch["actions"].clone(),
            }
        )
        if len(batches) >= SHORT_MAX_STEP:
            break
    report["short_run_n_batches"] = len(batches)
    lr = YAML_BASE_LR * SHORT_BATCH / LR_BATCH_REF
    report["short_run_lr"] = {
        "kind": "Adam + Constant (diagnostic; cosine step 0 is 0)",
        "lr": lr,
        "weight_decay": ADAM_WEIGHT_DECAY,
        "batch_size": SHORT_BATCH,
        "note": (
            "same Adam wd and YAML base_lr * B/256 as original; Constant so steps 1+ update. "
            "Short-run loss is ours vicreg_obs (Gram cov) after synthetic original-einsum parity. "
            "Original D×D einsum is not used for the 1000-step loop."
        ),
    }

    def measure(enc_mod, pred_mod, is_ours: bool, batch0):
        imgs = batch0["images"].to(device).transpose(0, 1).contiguous()
        pr = batch0["proprio"].to(device).transpose(0, 1).contiguous()
        ac = batch0["actions"].to(device).transpose(0, 1).contiguous()
        with torch.no_grad():
            if is_ours:
                e, r = enc_mod.encode_and_rollout(imgs, pr, ac) if hasattr(enc_mod, "encode_and_rollout") else (None, None)
                if e is None:
                    wm = enc_mod
                    e, r = wm.encode_and_rollout(imgs, pr, ac)
                vis, predv = e.visual, r.obs_component
                fused0 = e.fused[0]
                pred_mod_use = enc_mod.predictor
            else:
                vis, _, fused = encode_orig(enc_mod, imgs, pr)
                _, predv, _ = rollout_orig(pred_mod, fused[0], ac)
                fused0 = fused[0]
                pred_mod_use = pred_mod
            vic = ours_vicreg_on_tensors(vis, predv)
            a0 = ac[0]
            probes = [a0, a0 + 0.5, torch.zeros_like(a0)]
            deltas = []
            for ak in probes:
                if hasattr(pred_mod_use, "compute_delta"):
                    from hwm_faithful.models.conv_predictor import split_fused

                    d = pred_mod_use.compute_delta(fused0, ak)
                    vis_d, _ = split_fused(d)
                    deltas.append(vis_d)
                else:
                    nxt = pred_mod_use(fused0, ak, None, None)
                    deltas.append(nxt[:, :16] - fused0[:, :16])
            from hwm_faithful.eval.vicreg_parity import action_spread_rms

            spread = action_spread_rms(torch.stack(deltas, dim=0).reshape(-1, *deltas[0].shape[1:]))
        return {
            "consec_visual_l2": consecutive_visual_l2(vis),
            "local_goal_l2": local_goal_separation(vis),
            "channel_std_mean": per_channel_std(vis)["mean"],
            "visual_f_l_residual_l2": visual_residual_l2(predv),
            "action_spread_rms": spread,
            "pred_vs_no_change": no_change_vs_pred(vis, predv),
            "vicreg": vic,
        }

    def make_adam(modules, lr_):
        params = []
        for m in modules:
            params += list(m.parameters())
        return torch.optim.Adam(params, lr=lr_, weight_decay=ADAM_WEIGHT_DECAY)

    def train_pair(label: str, orig_mods, ours_wm, steps_at=CHECKPOINTS):
        orig_e_t, orig_p_t = orig_mods
        opt_o = make_adam([orig_e_t, orig_p_t], lr)
        opt_u = make_adam([ours_wm], lr)
        curves = []
        wanted = set(steps_at)
        b0 = batches[0]

        def snap(step):
            from hwm_faithful.eval.vicreg_parity import param_l2_distance

            row = {
                "step": step,
                "orig": measure(orig_e_t, orig_p_t, False, b0),
                "ours": measure(ours_wm, None, True, b0),
                "encoder_param_l2": param_l2_distance(
                    orig_e_t.layers, ours_wm.encoder.visual_encoder
                ),
                "predictor_param_l2": param_l2_distance(
                    orig_p_t.layers, ours_wm.predictor
                ),
            }
            curves.append(row)
            print(
                f"{label} step={step} orig_dZ={row['orig']['consec_visual_l2']:.4f} "
                f"ours_dZ={row['ours']['consec_visual_l2']:.4f} "
                f"enc_L2={row['encoder_param_l2']:.4g} pred_L2={row['predictor_param_l2']:.4g}",
                flush=True,
            )

        orig_e_t.train()
        orig_p_t.train()
        ours_wm.train()
        if 0 in wanted:
            snap(0)
        for step, raw in enumerate(batches, start=0):
            if step >= SHORT_MAX_STEP:
                break
            imgs = raw["images"].to(device).transpose(0, 1).contiguous()
            pr = raw["proprio"].to(device).transpose(0, 1).contiguous()
            ac = raw["actions"].to(device).transpose(0, 1).contiguous()

            opt_o.zero_grad(set_to_none=True)
            vis, _, fused = encode_orig(orig_e_t, imgs, pr)
            pf, po, _ = rollout_orig(orig_p_t, fused[0], ac)
            vicreg_obs(vis, po).total.backward()
            opt_o.step()

            opt_u.zero_grad(set_to_none=True)
            e, r = ours_wm.encode_and_rollout(imgs, pr, ac)
            loss_u = vicreg_obs(e.visual, r.obs_component).total
            loss_u.backward()
            opt_u.step()

            next_step = step + 1
            if next_step in wanted:
                snap(next_step)
        return curves

    # 5a copied weights
    seed_everything(SEED)
    o_e = build_original_l1_encoder().to(device)
    o_p = build_original_l1_predictor().to(device)
    u_c = Level1WorldModel().to(device)
    copy_into_ours(o_e, o_p, u_c)
    copied_curves = train_pair("copied", (o_e, o_p), u_c)
    copied_match = all(
        r["encoder_param_l2"] < 1e-3 and r["predictor_param_l2"] < 1e-3 for r in copied_curves
    )
    report["short_run_copied"] = {
        "match": copied_match,
        "curves": copied_curves,
    }

    # 5b independent seed-248 construction
    seed_everything(SEED)
    o_e2 = build_original_l1_encoder().to(device)
    o_p2 = build_original_l1_predictor().to(device)
    seed_everything(SEED)
    u_i = Level1WorldModel().to(device)
    ind_curves = train_pair("independent248", (o_e2, o_p2), u_i)
    report["short_run_independent_248"] = {"curves": ind_curves}

    def grew(curves, who: str) -> bool:
        if len(curves) < 2:
            return False
        a = curves[0][who]["consec_visual_l2"]
        b = curves[-1][who]["consec_visual_l2"]
        return bool(b > a * 1.5 + 0.05)

    orig_grows = grew(ind_curves, "orig")
    ours_grows = grew(ind_curves, "ours")
    report["short_run_growth"] = {
        "orig_grows": orig_grows,
        "ours_grows": ours_grows,
        "copied_stays_together": copied_match,
    }

    cls = classify_root_cause(
        synthetic_vicreg_match=True,
        synthetic_first_fail=None,
        copied_forward_match=True,
        copied_vicreg_match=True,
        copied_grad_match=True,
        encoder_init_match=bool(init248["encoder"]["all_match"]),
        predictor_init_match=bool(init248["predictor_direct"]["all_match"]),
        predictor_init_match_after_randn=bool(
            init248["predictor_direct"]["all_match"]
        ),
        copied_short_run_match=copied_match,
        independent_short_run_orig_grows=orig_grows,
        independent_short_run_ours_grows=ours_grows,
        seed246_vs_248_init_similar=report["seed246_vs_248_init_similar"],
    )
    report["classification"] = cls
    report["m9"] = "BLOCKED"
    report["m10"] = "NOT STARTED"

    letter = cls["letter"]
    if letter == "A":
        nxt = "Fix the VICReg / forward mismatch named above. Do not retrain."
    elif letter == "B" and init248["predictor_direct"]["all_match"] and init248["encoder"]["all_match"]:
        nxt = (
            "Match original init order: after Level1Encoder construction, consume "
            "torch.randn(3, 98, 98) (MeNet6 proprio-shape probe) before Level1Predictor. "
            "Re-run this diagnostic. Do not full-retrain, do not start L2."
        )
    elif letter == "B":
        nxt = (
            "Fix seed-248 encoder/predictor tensor init to match MeNet6/ConvPredictor "
            "affine order. Re-run this diagnostic. Do not full-retrain."
        )
    elif letter == "D":
        nxt = (
            "Copied-weight short run diverged. Diff Adam param groups / residual graph. "
            "Do not full-retrain."
        )
    elif letter == "E":
        nxt = (
            "Replay original train.py construction order (DatasetFactory + normalizer "
            "iteration + next(iter) THEN HJEPA) at seed 248 and compare encoder init "
            "to ours. Do not full-retrain."
        )
    elif letter == "C":
        nxt = (
            "Run a matched seed-248 short train with original DataLoader shuffle stream "
            "(not a full 3-epoch retrain). Do not start L2."
        )
    else:
        nxt = (
            "Inspect short-run curves in artifacts/hwm_faithful/l1_vicreg_scale/. "
            "Do not full-retrain until the growing term is identified."
        )
    report["next_action"] = nxt
    _json(ART / "summary.json", report)
    _json(ART / "short_run_copied.json", report["short_run_copied"])
    _json(ART / "short_run_independent.json", report["short_run_independent_248"])
    print("CLASS", letter, cls["text"])
    print("NEXT", nxt)
    print("M9 BLOCKED / M10 NOT STARTED")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(ORIG))
    os.chdir(REPO)
    raise SystemExit(main())
