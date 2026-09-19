#!/usr/bin/env python3
"""Pre-launch checks for faithful L2. Does not train. Does not modify L1/data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path("/storage/scratch1/2/anampally3/hwm-director-antmaze")
L1 = REPO / "checkpoints/hwm_faithful/l1_rngfix/latest.pt"


def _parity_table() -> list[tuple[str, str, str]]:
    from hwm_faithful.level2.predictor import Level2Predictor
    from hwm_faithful.level2.world_model import Level2WorldModel
    from hwm_faithful.models.visual_encoder import count_trainable_parameters
    from hwm_faithful.training.l2_config import Level2TrainConfig

    cfg = Level2TrainConfig()
    wm = Level2WorldModel()
    pred = Level2Predictor()
    n_post = count_trainable_parameters(wm.posterior)
    n_enc = count_trainable_parameters(pred.action_encoder)
    n_conv = count_trainable_parameters(pred.blocks)
    rows = [
        ("frozen L1", "corrected encoder + f_L, requires_grad=False", f"freeze_l1={cfg.freeze_l1}"),
        ("window", "61 states, subsample 0,10,...,60 → 7 L1 states", "l2_n_steps=6 skip=10"),
        ("chunks", "[0:10]..[50:60], 10x2 C-order 20D", f"chunked_actions={cfg.chunked_actions}"),
        ("posterior", "20→32 ReLU→32 ReLU→16 split mu/std", cfg.posterior_arch),
        ("mu LN / std", "LayerNorm(mu); softplus+0.05", f"z_min_std={cfg.z_min_std}"),
        ("z", "z_stochastic=false → z=mu, no KL", f"z_stochastic={cfg.z_stochastic}"),
        ("action encoder", "8→64 ReLU→8 expand [B,8,43,43]", cfg.action_encoder_arch),
        ("f_H in ch", "fused 18 + z 8 = 26", "26"),
        ("conv", "26→32 k5 p2 GN4 ReLU ×4, 32→18 k5 p2", cfg.predictor_subclass),
        ("residual", "h_next = h + delta", f"residual={cfg.predictor_residual}"),
        ("posterior params", "2272", str(n_post)),
        ("action encoder params", "1096", str(n_enc)),
        ("L2 conv params", "112402", str(n_conv)),
        ("f_H params", "113498", str(n_enc + n_conv)),
        ("objectives", "PredictionObs, PredictionProprio", " ".join(cfg.objectives)),
        ("coeff obs/prop", "2.416154262252218", f"{cfg.prediction_obs_coeff}"),
        ("no VICReg/IDM/KL", "not in objectives_l2.objectives", "absent"),
        ("seed", "246", str(cfg.seed)),
        ("batch", "128", str(cfg.batch_size)),
        ("epochs YAML / passes", "5 / range(0,6)=6", f"{cfg.epochs}/{cfg.n_epoch_passes}"),
        ("optimizer", "Adam wd=1e-6", f"{cfg.optimizer_type} wd={cfg.weight_decay}"),
        ("base_lr / scaled", "0.0176329 / ×B/256", f"{cfg.base_lr} / {cfg.scaled_base_lr}"),
        ("warmup", "int(0.10*5*14049)=7024, step0 LR=0", str(cfg.warmup_steps)),
        ("shuffle/drop_last", "True/True", f"{cfg.shuffle}/{cfg.drop_last}"),
        ("AMP / clip / compile", "False / None / False (YAML omit→True dead)", f"{cfg.mixed_precision}/{cfg.grad_clip}/{cfg.compile_model}"),
        ("L1 in Adam", "original lists frozen L1; we exclude", str(cfg.include_l1_in_optimizer)),
        ("std-head grads", "computed, unused (no KL) → 0 grad", "z=mu path"),
        ("unused predictor LN", "YAML predictor_ln true, not executed", "omitted"),
    ]
    return rows


def _l1_meta() -> dict:
    from hwm_faithful.training.checkpoint import load_checkpoint

    if not L1.is_file():
        return {"ok": False, "error": f"missing {L1}"}
    blob = load_checkpoint(L1, map_location="cpu")
    return {
        "ok": blob.get("format") == "hwm_faithful_l1"
        and int(blob.get("seed", -1)) == 246
        and int(blob.get("epoch", -1)) == 3
        and int(blob.get("global_step", -1)) == 120823,
        "path": str(L1),
        "format": blob.get("format"),
        "epoch": blob.get("epoch"),
        "global_step": blob.get("global_step"),
        "sample_step": blob.get("sample_step"),
        "seed": blob.get("seed"),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()
    rows = _parity_table()
    print(f"{'field':<24} {'original':<56} {'ours'}")
    print("-" * 120)
    mismatches = []
    for name, orig, ours in rows:
        print(f"{name:<24} {orig:<56} {ours}")
        if name.endswith("params") or name == "f_H params":
            if orig != ours:
                mismatches.append((name, orig, ours))
    meta = _l1_meta()
    print("L1_CHECKPOINT", json.dumps(meta, indent=2, default=str), flush=True)
    payload = {"parity": [{"field": a, "original": b, "ours": c} for a, b, c in rows], "l1": meta}
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "preflight_l2.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    if mismatches or not meta.get("ok"):
        print("PREFLIGHT_FAIL", mismatches, meta, file=sys.stderr)
        return 1
    print("PREFLIGHT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
