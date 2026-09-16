#!/usr/bin/env python3
"""Pre-launch checks for the corrected seed-246 L1 retrain.

Does not train. Does not start L2. Refuses the collapsed checkpoint dir.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

REPO = Path("/storage/scratch1/2/anampally3/hwm-director-antmaze")
COLLAPSED_OUT = REPO / "checkpoints/hwm_faithful/l1"
SAFE_OUT = REPO / "checkpoints/hwm_faithful/l1_rngfix"


def _probe_active() -> dict:
    from hwm_faithful.models.level1_encoder import (
        Level1Encoder,
        consume_menet6_proprio_shape_probe,
    )
    from hwm_faithful.models.level1_world_model import Level1WorldModel

    enc_src = inspect.getsource(Level1Encoder.__init__)
    wm_src = inspect.getsource(Level1WorldModel.__init__)
    ok = (
        "consume_menet6_proprio_shape_probe" in enc_src
        and enc_src.index("VisualEncoder()")
        < enc_src.index("consume_menet6_proprio_shape_probe")
        < enc_src.index("ProprioExpander")
        and "Level1Encoder()" in wm_src
        and wm_src.index("Level1Encoder()") < wm_src.index("Level1Predictor()")
    )
    return {
        "probe_fn": consume_menet6_proprio_shape_probe.__name__,
        "encoder_calls_probe_after_visual_before_expander": ok,
        "world_model_builds_encoder_then_predictor": "Level1Predictor()" in wm_src,
        "ok": ok,
    }


def _seed246_init() -> dict:
    from hwm_faithful.data.weight_copy import (
        build_original_l1_encoder,
        build_original_l1_predictor,
    )
    from hwm_faithful.eval.vicreg_parity import affine_parity
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.training.level1_trainer import seed_everything

    seed_everything(246)
    orig_e = build_original_l1_encoder()
    orig_p = build_original_l1_predictor()
    seed_everything(246)
    ours = Level1WorldModel()
    enc = affine_parity(orig_e.layers, ours.encoder.visual_encoder)
    pred = affine_parity(orig_p.layers, ours.predictor)
    ok = (
        enc["all_match"]
        and pred["all_match"]
        and enc["worst_max_abs"] == 0.0
        and pred["worst_max_abs"] == 0.0
    )
    return {
        "seed": 246,
        "encoder_all_match": enc["all_match"],
        "encoder_worst_max_abs": enc["worst_max_abs"],
        "f_L_all_match": pred["all_match"],
        "f_L_worst_max_abs": pred["worst_max_abs"],
        "ok": ok,
    }


def _config_table() -> dict:
    from hwm_faithful.training.config import Level1TrainConfig

    cfg = Level1TrainConfig()
    rows = [
        ("seed", cfg.seed, 246),
        ("batch_size", cfg.batch_size, 128),
        ("mixed_precision / AMP", cfg.mixed_precision, False),
        ("compile_model", cfg.compile_model, False),
        ("optimizer_type", cfg.optimizer_type, "Adam"),
        ("optimizer_schedule", cfg.optimizer_schedule, "cosine"),
        ("epochs (YAML)", cfg.epochs, 3),
        ("epoch_end_inclusive", cfg.epoch_end_inclusive, True),
        ("n_epoch_passes / indices", cfg.n_epoch_passes, 4),
        ("include_idm_in_optimizer", cfg.include_idm_in_optimizer, False),
        ("objectives", list(cfg.objectives), ["VICRegObs", "IDM", "PredictionProprio"]),
        ("normalize", cfg.normalize, True),
        ("normalizer_hardset", cfg.normalizer_hardset, True),
        ("l1_only", cfg.l1_only, True),
        ("save_every_n_steps", cfg.save_every_n_steps, 2000),
        ("resume_if_possible", cfg.resume_if_possible, True),
    ]
    mismatches = []
    printed = []
    for name, got, want in rows:
        match = got == want
        printed.append({"field": name, "got": got, "want": want, "match": match})
        if not match:
            mismatches.append(name)
    print("CONFIG PARITY TABLE")
    print(f"{'field':<32} {'got':<42} {'want':<42} match")
    for r in printed:
        print(
            f"{r['field']:<32} {str(r['got']):<42} {str(r['want']):<42} "
            f"{'YES' if r['match'] else 'NO'}"
        )
    print(
        f"base_lr={cfg.base_lr} scaled_base_lr={cfg.scaled_base_lr} "
        f"weight_decay={cfg.weight_decay} vicreg_sim={cfg.vicreg_sim_coeff} "
        f"vicreg_std={cfg.vicreg_std_coeff} vicreg_cov={cfg.vicreg_cov_coeff} "
        f"vicreg_std_t={cfg.vicreg_std_coeff_t} idm={cfg.idm_coeff} "
        f"pred_proprio={cfg.prediction_proprio_coeff}"
    )
    return {"ok": not mismatches, "mismatches": mismatches, "rows": printed}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default=str(SAFE_OUT))
    p.add_argument("--skip-init", action="store_true")
    args = p.parse_args()
    out = Path(args.output_dir).resolve()
    collapsed = COLLAPSED_OUT.resolve()
    if out == collapsed:
        print(
            "BLOCKER: output-dir is the collapsed 13156658 checkpoint directory. "
            "Use checkpoints/hwm_faithful/l1_rngfix.",
            file=sys.stderr,
        )
        return 4
    probe = _probe_active()
    print(json.dumps({"probe": probe}, indent=2), flush=True)
    if not probe["ok"]:
        print("BLOCKER: MeNet6 RNG probe is not active in Level1Encoder.", file=sys.stderr)
        return 5
    table = _config_table()
    if not table["ok"]:
        print("BLOCKER: scientific config drift", table["mismatches"], file=sys.stderr)
        return 6
    init = None
    if not args.skip_init:
        init = _seed246_init()
        print(json.dumps({"seed246_init": init}, indent=2), flush=True)
        if not init["ok"]:
            print("BLOCKER: seed-246 encoder/f_L init mismatch.", file=sys.stderr)
            return 7
    payload = {
        "ok": True,
        "output_dir": str(out),
        "collapsed_dir_refused": str(collapsed),
        "probe": probe,
        "seed246_init": init,
        "config_ok": table["ok"],
    }
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
