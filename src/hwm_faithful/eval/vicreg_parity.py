"""Original vs ours VICRegObs / representation-scale parity helpers.

Evaluation only. Reconstructs executed original ``VICRegObjective``
(``pred_attr='obs'``) from ``pldm/objectives/vicreg.py`` at SHA ``e197375``.
Does not train. Does not import ``hwm_director``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from hwm_faithful.data.weight_copy import iter_affine_modules
from hwm_faithful.losses.coefficients import (
    VICREG_ADJUST_COV,
    VICREG_COV_COEFF,
    VICREG_COV_COEFF_T,
    VICREG_COV_PER_FEATURE,
    VICREG_PROJECTOR,
    VICREG_RANDOM_PROJECTOR,
    VICREG_SIM_COEFF,
    VICREG_STD_COEFF,
    VICREG_STD_COEFF_T,
    VICREG_STD_MARGIN,
    VICREG_STD_MARGIN_T,
    VICREG_VAR_EPS,
)
from hwm_faithful.shapes import FEATURE_SIZE, VISUAL_CHANNELS

# Float32 GPU / large-D covariance. Tighter on synthetic small-D.
ABS_TOL = 1e-4
REL_TOL = 1e-4
INIT_TOL = 1e-7
GRAD_COS_MIN = 0.999
CHECKPOINTS = (0, 1, 10, 100, 500, 1000)


# Exact executed original VICRegObs (YAML vicreg_obs + Python, not dead fields).
VICREG_EXECUTION: list[dict[str, Any]] = [
    {
        "field": "pred_attr",
        "original": "obs",
        "ours": "obs_gt / obs_pred visual maps",
        "match": True,
    },
    {
        "field": "tensors",
        "original": "backbone_output.obs_component and pred_output.obs_component",
        "ours": "encoded.visual and rolled.obs_component",
        "match": True,
        "note": "16 visual channels only; fused 18-channel encodings are unused by VICRegObs",
    },
    {
        "field": "sim timesteps",
        "original": "obs_component[1:] vs pred obs_component[1:]",
        "ours": "obs_gt[1:] vs obs_pred[1:]",
        "match": True,
        "note": "index 0 is encoded t=0 / rollout h0; predictions[0] is not in the MSE",
    },
    {
        "field": "sim reduction",
        "original": "(enc - pred).pow(2).mean() over all remaining dims",
        "ours": "prediction_mse",
        "match": True,
        "note": "no detach; PredictionObjective global_coeff=1 then * sim_coeff",
    },
    {
        "field": "sim_coeff",
        "original": 1.0,
        "ours": VICREG_SIM_COEFF,
        "match": True,
    },
    {
        "field": "std tensors",
        "original": "flatten(obs)[:1]  → encoded visual at t=0 only, shape [1, B, D]",
        "ours": "flat[:1]",
        "match": True,
        "note": "predictions are not used; encoder regularizer",
    },
    {
        "field": "std centering",
        "original": "x - x.mean(dim=1, keepdim=True)  (across batch K)",
        "ours": "same",
        "match": True,
    },
    {
        "field": "std var",
        "original": "torch.var(dim=1) default unbiased=True, then sqrt(var + 0.0001)",
        "ours": "unbiased var + VICREG_VAR_EPS",
        "match": True,
        "eps": VICREG_VAR_EPS,
        "unbiased": True,
    },
    {
        "field": "std hinge",
        "original": "mean(relu(std_margin - std), dim=-1) then .mean(); margin=1",
        "ours": "std_hinge then .mean()",
        "match": True,
        "margin": VICREG_STD_MARGIN,
    },
    {
        "field": "std_coeff",
        "original": 29.409481669124336,
        "ours": VICREG_STD_COEFF,
        "match": True,
    },
    {
        "field": "cov tensors",
        "original": "same flat[:1] as std; cov_per_feature=false so D = C*H*W",
        "ours": "cov_offdiag(flat[:1]) Gram form",
        "match": True,
        "note": "algebraically equal to einsum D×D; adjust_cov=true → divide by D*(D-1)",
    },
    {
        "field": "cov formula",
        "original": "einsum('bki,bkj->bij')/(K-1); (||cov||F^2 - ||diag||^2)/D/(D-1)",
        "ours": "K×K Gram identity for ||X^T X||_F^2",
        "match": True,
        "adjust_cov": VICREG_ADJUST_COV,
        "cov_per_feature": VICREG_COV_PER_FEATURE,
    },
    {
        "field": "cov_coeff",
        "original": 17.8664279184067,
        "ours": VICREG_COV_COEFF,
        "match": True,
    },
    {
        "field": "std_t tensors",
        "original": "flat[1:].permute(1,0,2) → [B, T-1, D]; std across time dim=1",
        "ours": "same permute",
        "match": True,
        "margin": VICREG_STD_MARGIN_T,
    },
    {
        "field": "std_coeff_t",
        "original": 2.9199,
        "ours": VICREG_STD_COEFF_T,
        "match": True,
    },
    {
        "field": "sim_t / cov_t",
        "original": "coeffs 0; Python short-circuits std/cov to zeros when coeff is 0",
        "ours": "not computed",
        "match": True,
        "sim_coeff_t": 0.0,
        "cov_coeff_t": VICREG_COV_COEFF_T,
    },
    {
        "field": "projector",
        "original": "arch='id' Identity; still constructed and .cuda()'d; random=false",
        "ours": "no projector module",
        "match": True,
        "projector": VICREG_PROJECTOR,
        "random": VICREG_RANDOM_PROJECTOR,
        "detach": False,
    },
    {
        "field": "flatten",
        "original": "view(T, B, -1) for 5D",
        "ours": "reshape(T, B, -1)",
        "match": True,
    },
    {
        "field": "coeff application order",
        "original": "sim*c_sim + cov.mean()*c_cov + std.mean()*c_std + std_t.mean()*c_std_t",
        "ours": "same four terms",
        "match": True,
        "note": "cov_t and sim_t multiplied by 0",
    },
]


def tensor_delta(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    if a.shape != b.shape:
        return {
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
            "max_abs": float("inf"),
            "mean_abs": float("inf"),
            "rel": float("inf"),
            "match": False,
        }
    d = (a.detach().float() - b.detach().float()).abs()
    denom = torch.maximum(a.detach().float().abs(), b.detach().float().abs())
    rel = (d / denom.clamp_min(1e-12)).max()
    max_abs = float(d.max().item())
    return {
        "max_abs": max_abs,
        "mean_abs": float(d.mean().item()),
        "rel": float(rel.item()),
        "match": bool(max_abs <= ABS_TOL),
    }


def flatten_grads(module: nn.Module) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for p in module.parameters():
        if p.grad is None:
            parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            parts.append(p.grad.detach().float().reshape(-1))
    if not parts:
        return torch.zeros(0)
    return torch.cat(parts)


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    if a.numel() == 0 or b.numel() == 0 or a.numel() != b.numel():
        return float("nan")
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(torch.dot(a, b).item() / (na * nb))


def per_layer_grad_norms(module: nn.Module) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, child in module.named_modules():
        if not isinstance(child, (nn.Conv2d, nn.GroupNorm, nn.Linear, nn.LayerNorm)):
            continue
        total = 0.0
        n = 0
        for p in child.parameters(recurse=False):
            if p.grad is None:
                continue
            total += float(p.grad.detach().float().norm().item() ** 2)
            n += 1
        if n:
            out[name or type(child).__name__] = total**0.5
    return out


def affine_parity(src: nn.Module, dst: nn.Module) -> dict[str, Any]:
    src_ms = iter_affine_modules(src)
    dst_ms = iter_affine_modules(dst)
    rows: list[dict[str, Any]] = []
    n = min(len(src_ms), len(dst_ms))
    first: str | None = None
    worst = 0.0
    for i in range(n):
        a, b = src_ms[i], dst_ms[i]
        type_ok = type(a) is type(b)
        sa, sb = a.state_dict(), b.state_dict()
        key_ok = sa.keys() == sb.keys()
        tensors: dict[str, float] = {}
        max_abs = 0.0
        if type_ok and key_ok:
            for k in sa:
                if sa[k].shape != sb[k].shape:
                    tensors[k] = float("inf")
                    max_abs = float("inf")
                else:
                    d = float((sa[k].float() - sb[k].float()).abs().max().item())
                    tensors[k] = d
                    max_abs = max(max_abs, d)
        else:
            max_abs = float("inf")
        ok = bool(type_ok and key_ok and max_abs <= INIT_TOL)
        if not ok and first is None:
            first = f"{i}:{type(a).__name__}"
        worst = max(worst, max_abs if max_abs < float("inf") else worst)
        rows.append(
            {
                "i": i,
                "src_type": type(a).__name__,
                "dst_type": type(b).__name__,
                "max_abs": max_abs,
                "match": ok,
                "tensors": tensors,
            }
        )
    return {
        "n_src": len(src_ms),
        "n_dst": len(dst_ms),
        "count_match": len(src_ms) == len(dst_ms),
        "first_mismatch": first,
        "worst_max_abs": worst if rows else float("inf"),
        "all_match": bool(
            len(src_ms) == len(dst_ms) and all(r["match"] for r in rows)
        ),
        "layers": rows,
    }


def consecutive_visual_l2(visual: torch.Tensor) -> float:
    """Mean L2 between consecutive visual maps. ``visual`` is [T, B, C, H, W]."""
    d = visual[1:] - visual[:-1]
    return float(d.flatten(start_dim=2).norm(dim=-1).mean().item())


def local_goal_separation(visual: torch.Tensor, span: int = 4) -> float:
    """Mean ||z_{t+span} - z_t|| as a cheap local-goal proxy on a window."""
    if visual.shape[0] <= span:
        span = max(1, visual.shape[0] - 1)
    d = visual[span:] - visual[:-span]
    return float(d.flatten(start_dim=2).norm(dim=-1).mean().item())


def per_channel_std(visual: torch.Tensor) -> dict[str, float]:
    # visual [T,B,C,H,W] → std over T,B,H,W per channel, then mean/min/max
    x = visual.permute(2, 0, 1, 3, 4).reshape(visual.shape[2], -1)
    std = x.std(dim=1)
    return {
        "mean": float(std.mean().item()),
        "min": float(std.min().item()),
        "max": float(std.max().item()),
        "n_channels": int(std.numel()),
    }


def visual_residual_l2(obs_pred: torch.Tensor) -> float:
    """Mean ||pred[t+1] - pred[t]|| on visual maps (rollout includes h0 at 0)."""
    d = obs_pred[1:] - obs_pred[:-1]
    return float(d.flatten(start_dim=2).norm(dim=-1).mean().item())


def no_change_vs_pred(obs_gt: torch.Tensor, obs_pred: torch.Tensor) -> dict[str, float]:
    """Visual prediction MSE vs no-change baseline on t>=1."""
    pred = (obs_gt[1:] - obs_pred[1:]).pow(2).mean()
    nochg = (obs_gt[1:] - obs_gt[:-1]).pow(2).mean()
    return {
        "pred_mse": float(pred.item()),
        "no_change_mse": float(nochg.item()),
        "pred_minus_no_change": float((pred - nochg).item()),
        "beats_no_change": bool(float(pred.item()) < float(nochg.item())),
    }


def action_spread_rms(deltas: torch.Tensor) -> float:
    """RMS of per-sample residual deviation from the batch-mean residual."""
    # deltas [B, C, H, W] one-step, several actions stacked as [K, B, ...]
    # or [K, C, H, W] for K actions on one state.
    flat = deltas.reshape(deltas.shape[0], -1)
    centered = flat - flat.mean(dim=0, keepdim=True)
    return float(centered.pow(2).mean().sqrt().item())


def param_l2_distance(a: nn.Module, b: nn.Module) -> float:
    """Affine-module-order L2, not name-matched (orig Sequential vs ours ModuleList)."""
    total = 0.0
    src_ms = iter_affine_modules(a)
    dst_ms = iter_affine_modules(b)
    for sa, sb in zip(src_ms, dst_ms):
        pa = list(sa.parameters(recurse=False))
        pb = list(sb.parameters(recurse=False))
        for x, y in zip(pa, pb):
            if x.shape != y.shape:
                continue
            total += float((x.detach().float() - y.detach().float()).pow(2).sum().item())
    return total**0.5


def first_failing_subterm(orig: dict[str, float], ours: dict[str, float]) -> str | None:
    order = ("sim", "std", "cov", "std_t", "total")
    for k in order:
        if k not in orig or k not in ours:
            return k
        if abs(float(orig[k]) - float(ours[k])) > ABS_TOL:
            return k
    return None


def classify_root_cause(
    *,
    synthetic_vicreg_match: bool,
    synthetic_first_fail: str | None,
    copied_forward_match: bool,
    copied_vicreg_match: bool,
    copied_grad_match: bool,
    encoder_init_match: bool,
    predictor_init_match: bool,
    predictor_init_match_after_randn: bool | None,
    copied_short_run_match: bool | None,
    independent_short_run_orig_grows: bool | None,
    independent_short_run_ours_grows: bool | None,
    seed246_vs_248_init_similar: bool | None,
) -> dict[str, Any]:
    """A VICReg / B init / C sample-order-seed / D optimizer-LR / E hidden config / F unresolved."""
    if not synthetic_vicreg_match:
        return {
            "letter": "A",
            "text": (
                "VICReg implementation mismatch on identical tensors. "
                f"First failing subterm: {synthetic_first_fail}."
            ),
            "stop_reason": "initial forward parity failed",
        }
    if not copied_forward_match or not copied_vicreg_match:
        return {
            "letter": "A",
            "text": (
                "VICReg math matches on synthetic tensors, but the same-batch "
                "encoder/rollout path diverges with copied weights."
            ),
            "stop_reason": "same-batch forward parity failed",
        }
    if not copied_grad_match:
        return {
            "letter": "A",
            "text": "VICReg-only gradients diverge with copied weights.",
            "stop_reason": "gradient parity failed",
        }
    if not encoder_init_match:
        return {
            "letter": "B",
            "text": (
                "VICReg forward/grad match, but seed-248 encoder tensors do not. "
                "Initialization protocol, not the loss formula."
            ),
            "stop_reason": "encoder init mismatch",
        }
    if not predictor_init_match:
        extra = ""
        if predictor_init_match_after_randn:
            extra = (
                " Match restores after consuming MeNet6's torch.randn(input_dim) "
                "between encoder and predictor construction."
            )
        return {
            "letter": "B",
            "text": (
                "Encoder init matches at seed 248; f_L init does not."
                + extra
            ),
            "stop_reason": "predictor init mismatch",
        }
    if copied_short_run_match is False:
        return {
            "letter": "D",
            "text": (
                "Copied-weight short run diverged: optimizer, LR application, "
                "or a hidden extra original op (E) remains."
            ),
            "stop_reason": "short-run divergence with matched weights",
        }
    if (
        independent_short_run_orig_grows is True
        and independent_short_run_ours_grows is False
        and encoder_init_match
        and synthetic_vicreg_match
    ):
        return {
            "letter": "E",
            "text": (
                "Loss and independent encoder init match, but original training "
                "grows visual scale and ours does not. Hidden original train "
                "construction (dataset-before-model RNG) is the remaining live path."
            ),
            "stop_reason": None,
        }
    if seed246_vs_248_init_similar is False and independent_short_run_ours_grows is None:
        return {
            "letter": "C",
            "text": "Seed-246 vs 248 inits already differ in scale; seed is not yet ruled out.",
            "stop_reason": None,
        }
    if copied_short_run_match is True and independent_short_run_ours_grows is True:
        return {
            "letter": "C",
            "text": (
                "Matched-init training grows scale on both. Full-run collapse is "
                "likely sample-order / seed-246 trajectory, not VICReg math."
            ),
            "stop_reason": None,
        }
    return {
        "letter": "F",
        "text": "Parity checks passed or were incomplete; representation-scale gap is still unresolved.",
        "stop_reason": None,
    }


def visual_flat_dim() -> int:
    return VISUAL_CHANNELS * FEATURE_SIZE * FEATURE_SIZE
