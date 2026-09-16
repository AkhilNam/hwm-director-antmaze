"""Load released original HWM Level-1 weights into the faithful stack.

Does not train. Does not replace our checkpoint. Original files stay read-only.

Released L1 (also the L1 submodule inside the official eval L2 ckpt, tensors
equal):

    pldm/pretrained/3-9-1-seed248_epoch=3_sample_step=15465472.ckpt

Official hierarchical eval checkpoint (contains the same L1 + L2):

    pldm/pretrained/load_from_l1248-seed248_epoch=5_sample_step=10789632.ckpt
    config: pldm/configs/diverse_maze/icml/large_diverse_25maps_l2.yaml
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from hwm_faithful.data.diverse_maze import DEFAULT_ORIGINAL_ROOT
from hwm_faithful.data.weight_copy import (
    build_original_l1_encoder,
    build_original_l1_predictor,
    copy_encoder_weights,
    copy_l1_predictor_weights,
    ensure_original_path,
)
from hwm_faithful.models.level1_world_model import Level1WorldModel
from hwm_faithful.shapes import FEATURE_SIZE, FUSED_CHANNELS, IMAGE_SIZE

ORIGINAL_L1_CKPT = (
    DEFAULT_ORIGINAL_ROOT
    / "pldm/pretrained/3-9-1-seed248_epoch=3_sample_step=15465472.ckpt"
)
ORIGINAL_EVAL_L2_CKPT = (
    DEFAULT_ORIGINAL_ROOT
    / "pldm/pretrained/load_from_l1248-seed248_epoch=5_sample_step=10789632.ckpt"
)
ORIGINAL_L2_YAML = (
    DEFAULT_ORIGINAL_ROOT
    / "pldm/configs/diverse_maze/icml/large_diverse_25maps_l2.yaml"
)
ORIGINAL_L1_YAML = (
    DEFAULT_ORIGINAL_ROOT
    / "pldm/configs/diverse_maze/icml/large_diverse_25maps.yaml"
)

L1_BACKBONE_PREFIX = "level1.backbone."
L1_PREDICTOR_PREFIX = "level1.predictor."
L2_ORIG_MOD = "_orig_mod."


def load_original_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "model_state_dict" not in blob:
        raise ValueError(f"{path} is not an original HWM checkpoint")
    sd = blob["model_state_dict"]
    if any(k.startswith(L2_ORIG_MOD) for k in sd):
        sd = {k[len(L2_ORIG_MOD) :]: v for k, v in sd.items()}
    return sd


def strip_prefix(sd: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}


def l1_tensors_equal(l1_path: str | Path, l2_path: str | Path) -> dict[str, Any]:
    a = load_original_state_dict(l1_path)
    b = load_original_state_dict(l2_path)
    keys = [k for k in a if k.startswith("level1.")]
    n_eq = n_diff = n_miss = 0
    diffs = []
    for k in keys:
        if k not in b:
            n_miss += 1
            continue
        if torch.equal(a[k], b[k]):
            n_eq += 1
        else:
            n_diff += 1
            diffs.append(
                {
                    "key": k,
                    "max_abs": float((a[k].float() - b[k].float()).abs().max()),
                }
            )
    return {
        "n_l1_keys": len(keys),
        "n_equal": n_eq,
        "n_diff": n_diff,
        "n_missing_in_l2": n_miss,
        "diffs": diffs[:8],
        "all_equal": n_diff == 0 and n_miss == 0 and n_eq == len(keys),
    }


@dataclass
class OriginalL1Bundle:
    """Original modules + the same weights copied into our Level1WorldModel."""

    ckpt_path: Path
    original_encoder: nn.Module
    original_predictor: nn.Module
    ours: Level1WorldModel
    n_copied_encoder: int
    n_copied_predictor: int


def load_original_l1_into_ours(
    ckpt_path: str | Path | None = None,
    *,
    device: torch.device | str = "cpu",
) -> OriginalL1Bundle:
    """Released L1 → original MeNet6/ConvPredictor → our encoder/predictor."""
    path = Path(ckpt_path or ORIGINAL_L1_CKPT)
    if not path.is_file():
        raise FileNotFoundError(path)
    ensure_original_path()
    sd = load_original_state_dict(path)
    orig_enc = build_original_l1_encoder()
    orig_pred = build_original_l1_predictor()
    enc_sd = strip_prefix(sd, L1_BACKBONE_PREFIX)
    pred_sd = strip_prefix(sd, L1_PREDICTOR_PREFIX)
    missing_e, unexpected_e = orig_enc.load_state_dict(enc_sd, strict=False)
    missing_p, unexpected_p = orig_pred.load_state_dict(pred_sd, strict=False)
    # Parameter-free expanders / identities may be "missing"; weights must match.
    if unexpected_e or unexpected_p:
        raise RuntimeError(
            f"unexpected keys encoder={unexpected_e} predictor={unexpected_p}"
        )
    loaded_e = [k for k in enc_sd if k not in missing_e]
    loaded_p = [k for k in pred_sd if k not in missing_p]
    if len(loaded_e) != 18 or len(loaded_p) != 10:
        raise RuntimeError(
            f"loaded encoder tensors {len(loaded_e)} (expect 18), "
            f"predictor {len(loaded_p)} (expect 10); missing_e={missing_e} missing_p={missing_p}"
        )
    ours = Level1WorldModel()
    n_e = copy_encoder_weights(orig_enc, ours.encoder)
    n_p = copy_l1_predictor_weights(orig_pred, ours.predictor)
    device = torch.device(device)
    orig_enc.to(device).eval()
    orig_pred.to(device).eval()
    ours.to(device).eval()
    for p in orig_enc.parameters():
        p.requires_grad_(False)
    for p in orig_pred.parameters():
        p.requires_grad_(False)
    for p in ours.parameters():
        p.requires_grad_(False)
    return OriginalL1Bundle(
        ckpt_path=path,
        original_encoder=orig_enc,
        original_predictor=orig_pred,
        ours=ours,
        n_copied_encoder=n_e,
        n_copied_predictor=n_p,
    )


@torch.no_grad()
def structural_forward_check(
    bundle: OriginalL1Bundle,
    images: torch.Tensor,
    proprio: torch.Tensor,
    actions: torch.Tensor,
) -> dict[str, Any]:
    """Compare original modules vs copied-into-ours on the same tensors.

    ``images`` ``[B,3,98,98]`` already normalized NCHW.
    ``proprio`` ``[B,2]`` normalized vel.
    ``actions`` ``[T,B,2]`` normalized primitive actions (time-leading).
    """
    orig_enc = bundle.original_encoder
    orig_pred = bundle.original_predictor
    ours = bundle.ours
    o = orig_enc(images, proprio=proprio)
    y = ours.encoder(images, proprio)
    vis_max = float((y.visual - o.obs_component).abs().max())
    fused_max = float((y.fused - o.encodings).abs().max())
    h0 = y.fused
    a0 = actions[0]
    o_next = orig_pred(h0, curr_action=a0, curr_obs=None, curr_proprio=None)
    y_next = ours.predictor(h0, a0)
    step_max = float((y_next.fused - o_next).abs().max())
    rolled = ours.predictor.rollout(h0, actions)
    report = {
        "image_shape": list(images.shape),
        "proprio_shape": list(proprio.shape),
        "action_shape": list(actions.shape),
        "orig_obs_component": list(o.obs_component.shape),
        "ours_visual": list(y.visual.shape),
        "orig_encodings": list(o.encodings.shape),
        "ours_fused": list(y.fused.shape),
        "pred_fused": list(y_next.fused.shape),
        "pred_obs": list(y_next.obs_component.shape),
        "pred_proprio": list(y_next.proprio_component.shape),
        "rollout_fused": list(rolled.fused.shape),
        "channel_order": "visual 16 then proprio 2 on fused 18",
        "residual": "h_next = h + conv(cat(h, expand(a)))",
        "encoder_max_abs_visual": vis_max,
        "encoder_max_abs_fused": fused_max,
        "onestep_max_abs_fused": step_max,
        "shapes_ok": (
            tuple(o.obs_component.shape) == tuple(y.visual.shape)
            and tuple(o.encodings.shape) == tuple(y.fused.shape)
            and y.fused.shape[1] == FUSED_CHANNELS
            and y.fused.shape[-1] == FEATURE_SIZE
            and images.shape[-1] == IMAGE_SIZE
        ),
        "copy_match": vis_max < 1e-5 and fused_max < 1e-5 and step_max < 1e-5,
    }
    return report
