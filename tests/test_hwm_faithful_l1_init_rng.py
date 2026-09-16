"""Regression: MeNet6 ``torch.randn`` probe before f_L initialization."""

from __future__ import annotations

import pytest
import torch

from hwm_faithful.data.weight_copy import (
    build_original_l1_encoder,
    build_original_l1_predictor,
    original_models_importable,
)
from hwm_faithful.eval.vicreg_parity import affine_parity
from hwm_faithful.models.level1_world_model import Level1WorldModel
from hwm_faithful.training.level1_trainer import seed_everything

pytestmark = pytest.mark.skipif(
    not original_models_importable(),
    reason="original clone not importable",
)


def _init_parity(seed: int) -> dict:
    seed_everything(seed)
    orig_e = build_original_l1_encoder()
    orig_p = build_original_l1_predictor()
    seed_everything(seed)
    ours = Level1WorldModel()
    enc = affine_parity(orig_e.layers, ours.encoder.visual_encoder)
    pred = affine_parity(orig_p.layers, ours.predictor)
    return {"encoder": enc, "predictor": pred}


@pytest.mark.parametrize("seed", [248, 246])
def test_world_model_matches_original_encoder_and_fl_init(seed: int) -> None:
    report = _init_parity(seed)
    enc, pred = report["encoder"], report["predictor"]
    assert enc["all_match"], enc
    assert pred["all_match"], pred
    assert enc["worst_max_abs"] == 0.0
    assert pred["worst_max_abs"] == 0.0
    for row in enc["layers"] + pred["layers"]:
        assert row["max_abs"] == 0.0
        for v in row["tensors"].values():
            assert v == 0.0


def test_extra_randn_after_encoder_breaks_fl_init() -> None:
    """Negative control: a second probe desynchronizes f_L."""
    seed_everything(248)
    orig_e = build_original_l1_encoder()
    orig_p = build_original_l1_predictor()
    seed_everything(248)
    ours = Level1WorldModel()
    torch.randn(3, 98, 98)
    from hwm_faithful.models.conv_predictor import Level1Predictor

    extra = Level1Predictor()
    matched = affine_parity(orig_p.layers, ours.predictor)
    broken = affine_parity(orig_p.layers, extra)
    assert matched["all_match"]
    assert matched["worst_max_abs"] == 0.0
    assert not broken["all_match"]
    assert broken["worst_max_abs"] > 0.0
    _ = orig_e  # encoder was built to consume the original stream
