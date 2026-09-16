"""Focused tests: original L1 checkpoint adapter + target/MPPI field parity."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from hwm_faithful.data.env import encode_goal
from hwm_faithful.data.weight_copy import original_models_importable
from hwm_faithful.eval.original_l1_adapter import (
    ORIGINAL_EVAL_L2_CKPT,
    ORIGINAL_L1_CKPT,
    l1_tensors_equal,
    load_original_l1_into_ours,
    structural_forward_check,
)
from hwm_faithful.models.level1_encoder import Level1Encoder
from hwm_faithful.planning.config import Level1MPPIConfig
from hwm_faithful.shapes import FEATURE_SIZE, IMAGE_SIZE, VISUAL_CHANNELS

pytestmark = pytest.mark.skipif(
    not original_models_importable() or not ORIGINAL_L1_CKPT.is_file(),
    reason="original clone or released L1 ckpt missing",
)


def test_released_l1_equals_l1_inside_eval_l2_ckpt() -> None:
    report = l1_tensors_equal(ORIGINAL_L1_CKPT, ORIGINAL_EVAL_L2_CKPT)
    assert report["all_equal"], report


def test_adapter_loads_released_l1_and_matches_original_modules() -> None:
    bundle = load_original_l1_into_ours(device="cpu")
    assert bundle.n_copied_encoder > 0
    assert bundle.n_copied_predictor > 0
    torch.manual_seed(0)
    images = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    proprio = torch.randn(2, 2)
    actions = torch.randn(4, 2, 2)
    chk = structural_forward_check(bundle, images, proprio, actions)
    assert chk["shapes_ok"]
    assert chk["copy_match"], chk
    assert chk["ours_fused"][-1] == FEATURE_SIZE
    assert chk["channel_order"].startswith("visual 16")


def test_encode_goal_uses_zero_proprio_like_original() -> None:
    enc = Level1Encoder()
    enc.eval()
    img = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        visual = encode_goal(enc, img, goal_proprio=None)
        visual_z = encode_goal(enc, img, goal_proprio=torch.zeros(1, 2))
    assert visual.shape == (1, VISUAL_CHANNELS, FEATURE_SIZE, FEATURE_SIZE)
    torch.testing.assert_close(visual, visual_z)


def test_l1_mppi_yaml_fields() -> None:
    cfg = Level1MPPIConfig()
    assert cfg.noise_sigma == 5.0
    assert cfg.num_samples == 500
    assert cfg.lambda_ == 0.0025
    assert cfg.min_step == 0.0
    assert cfg.max_step == 1.0
    assert cfg.sum_all_diffs is True
    assert cfg.clamp_actions is False
    assert cfg.cost_entity == "obs_component"
    yaml_l2 = Path(
        "/storage/scratch1/2/anampally3/hwm-original-repro/"
        "pldm/configs/diverse_maze/icml/large_diverse_25maps_l2.yaml"
    )
    if yaml_l2.is_file():
        text = yaml_l2.read_text()
        assert "noise_sigma: 5" in text
        assert "num_samples: 500" in text
        assert "lambda_: 0.0025" in text
