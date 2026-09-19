"""Unit tests for faithful Level-2 trainer (M10).

Uses a tiny synthetic pickle+npy plus an in-tmp L1 checkpoint.
Does not modify the corrected L1 rngfix weights or 25-map data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from hwm_faithful.data.diverse_maze import DiverseMazeOfflineDataset
from hwm_faithful.level2.temporal_abstraction import subsample_level2_states
from hwm_faithful.models.level1_world_model import Level1WorldModel
from hwm_faithful.models.visual_encoder import count_trainable_parameters
from hwm_faithful.shapes import IMAGE_SIZE, L2_N_STATES, L2_N_STEPS, L2_STEP_SKIP
from hwm_faithful.training.checkpoint import save_checkpoint
from hwm_faithful.training.l2_checkpoint import load_l2_checkpoint, pick_latest_l2_checkpoint
from hwm_faithful.training.l2_config import (
    EXPECTED_L2_BATCHES_PER_EPOCH,
    EXPECTED_L2_TOTAL_STEPS,
    EXPECTED_L2_WINDOWS,
    Level2TrainConfig,
    YAML_BASE_LR,
)
from hwm_faithful.training.level2_trainer import (
    Level2Trainer,
    _optimizer_param_ids,
    _param_digest,
)
from hwm_faithful.training.scheduler import CosineWarmupScheduler


RNGFIX = Path(
    "/storage/scratch1/2/anampally3/hwm-director-antmaze/"
    "checkpoints/hwm_faithful/l1_rngfix/latest.pt"
)


def _write_tiny(tmp: Path, n_states: int = 80, n_episodes: int = 2) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    splits = []
    frames = []
    for ep in range(n_episodes):
        obs = rng.normal(size=(n_states, 4)).astype(np.float64)
        act = rng.uniform(-1.0, 1.0, size=(n_states - 1, 2)).astype(np.float32)
        splits.append({"actions": act, "observations": obs, "map_idx": ep})
        frames.append(
            rng.integers(20, 220, size=(n_states, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        )
    pickle_path = tmp / "data.p"
    images_path = tmp / "images.npy"
    torch.save(splits, pickle_path)
    np.save(images_path, np.concatenate(frames, axis=0))
    return pickle_path, images_path


def _write_l1_ckpt(tmp: Path, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    model = Level1WorldModel()
    path = tmp / "l1.pt"
    dummy_idm = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(dummy_idm.parameters(), lr=1e-3)
    save_checkpoint(
        path,
        encoder=model.encoder,
        predictor=model.predictor,
        idm=dummy_idm,
        optimizer=opt,
        scheduler_state={"schedule": "constant", "base_lr": 1.0, "batch_size": 1, "epochs": 1, "batch_steps": 1, "last_lr": 0.0},
        epoch=3,
        global_step=120823,
        sample_step=15465472,
        config={"seed": 246, "note": "synthetic l1 for l2 trainer tests"},
        seed=246,
    )
    return path


def test_skip_load_matches_dense_subsample(tmp_path: Path) -> None:
    pickle_path, images_path = _write_tiny(tmp_path, n_states=80, n_episodes=1)
    ds = DiverseMazeOfflineDataset(pickle_path, images_path, l1_only=False)
    dense = ds.get_level2_primitive_window(0)
    skip = ds.get_level2_training_window(0)
    assert skip.images.shape[0] == L2_N_STATES
    assert skip.proprio.shape == (L2_N_STATES, 2)
    assert skip.action_chunks.shape == (L2_N_STEPS, L2_STEP_SKIP, 2)
    torch.testing.assert_close(skip.images, dense.images[::L2_STEP_SKIP])
    torch.testing.assert_close(skip.proprio, dense.proprio[::L2_STEP_SKIP])
    torch.testing.assert_close(
        skip.action_chunks,
        dense.actions.reshape(L2_N_STEPS, L2_STEP_SKIP, 2),
    )
    sampled = subsample_level2_states(dense.images.unsqueeze(1)).squeeze(1)
    torch.testing.assert_close(skip.images, sampled)


def test_l2_window_count_uses_61(tmp_path: Path) -> None:
    pickle_path, images_path = _write_tiny(tmp_path, n_states=101, n_episodes=3)
    ds = DiverseMazeOfflineDataset(pickle_path, images_path, l1_only=False)
    assert len(ds) == (101 - 61) * 3
    l1 = DiverseMazeOfflineDataset(pickle_path, images_path, l1_only=True)
    assert len(l1) == (101 - 15) * 3


def test_original_l2_dataset_arithmetic() -> None:
    assert EXPECTED_L2_WINDOWS == 44959 * 40
    assert EXPECTED_L2_BATCHES_PER_EPOCH == EXPECTED_L2_WINDOWS // 128
    assert EXPECTED_L2_TOTAL_STEPS == 6 * EXPECTED_L2_BATCHES_PER_EPOCH
    cfg = Level2TrainConfig()
    assert cfg.epochs == 5
    assert cfg.n_epoch_passes == 6
    assert cfg.seed == 246
    assert cfg.batch_size == 128
    assert cfg.z_stochastic is False
    assert cfg.mixed_precision is False
    assert cfg.compile_model is False
    assert cfg.grad_clip is None
    assert cfg.include_l1_in_optimizer is False
    assert cfg.objectives == ("PredictionObs", "PredictionProprio")
    sched = CosineWarmupScheduler(
        torch.optim.Adam(torch.nn.Linear(2, 2).parameters()),
        schedule="cosine",
        base_lr=YAML_BASE_LR,
        batch_size=128,
        epochs=5,
        batch_steps=EXPECTED_L2_BATCHES_PER_EPOCH,
    )
    assert sched.lr_at(0) == 0.0
    warmup = int(0.10 * 5 * EXPECTED_L2_BATCHES_PER_EPOCH)
    assert warmup == 7024
    assert sched.lr_at(warmup) == pytest.approx(YAML_BASE_LR * 128 / 256)


def test_l2_trainer_freeze_optimizer_two_steps_resume(tmp_path: Path) -> None:
    pickle_path, images_path = _write_tiny(tmp_path, n_states=80, n_episodes=2)
    l1_path = _write_l1_ckpt(tmp_path)
    out = tmp_path / "l2"
    cfg = Level2TrainConfig(
        data_path=str(pickle_path),
        images_path=str(images_path),
        output_dir=str(out),
        l1_checkpoint=str(l1_path),
        batch_size=2,
        num_workers=0,
        shuffle=False,
        drop_last=False,
        max_windows=4,
        max_steps=2,
        epochs=1,
        epoch_end_inclusive=False,
        optimizer_schedule="constant",
        log_every=1,
        device="cpu",
        pin_memory=False,
        resume_if_possible=False,
        seed=0,
        deterministic=False,
        save_every_n_steps=None,
    )
    trainer = Level2Trainer(cfg)
    enc0 = _param_digest(trainer.l1.encoder)
    pred0 = _param_digest(trainer.l1.predictor)
    opt_ids = _optimizer_param_ids(trainer.optimizer)
    assert all(id(p) not in opt_ids for p in trainer.l1.parameters())
    assert count_trainable_parameters(trainer.l1) == 0
    hist = trainer.train()
    assert len(hist) == 2
    assert all(np.isfinite(r["loss"]) for r in hist)
    assert all(r["grad_norm_l1"] == 0.0 for r in hist)
    assert all(r["posterior_mu_grad_abs_sum"] > 0 for r in hist)
    assert all(r["posterior_std_grad_abs_sum"] == 0.0 for r in hist)
    assert all(r["residual_abs_mean"] > 0 for r in hist)
    assert _param_digest(trainer.l1.encoder) == enc0
    assert _param_digest(trainer.l1.predictor) == pred0
    latest = pick_latest_l2_checkpoint(out)
    assert latest is not None
    blob = load_l2_checkpoint(latest)
    assert blob["format"] == "hwm_faithful_l2"
    assert blob["global_step"] == 1
    assert blob["optimizer"] is not None
    assert blob["scheduler"] is not None
    first_last_loss = hist[-1]["loss"]
    first_lr = hist[-1]["lr"]

    cfg2 = Level2TrainConfig(
        data_path=str(pickle_path),
        images_path=str(images_path),
        output_dir=str(out),
        l1_checkpoint=str(l1_path),
        batch_size=2,
        num_workers=0,
        shuffle=False,
        drop_last=False,
        max_windows=4,
        max_steps=2,
        epochs=1,
        epoch_end_inclusive=False,
        optimizer_schedule="constant",
        log_every=1,
        device="cpu",
        pin_memory=False,
        resume_if_possible=True,
        seed=0,
        deterministic=False,
        save_every_n_steps=None,
    )
    resumed = Level2Trainer(cfg2)
    assert resumed.global_step == 1
    assert _param_digest(resumed.l1.encoder) == enc0
    hist2 = resumed.train()
    assert len(hist2) == 2
    assert hist2[0]["step"] == 2
    assert hist2[0]["lr"] == pytest.approx(first_lr)
    assert all(np.isfinite(r["loss"]) for r in hist2)
    assert hist2[-1]["loss"] != first_last_loss or hist2[0]["loss"] != first_last_loss
    assert _param_digest(resumed.l1.encoder) == enc0
    assert _param_digest(resumed.l1.predictor) == pred0


@pytest.mark.skipif(not RNGFIX.is_file(), reason="corrected L1 rngfix checkpoint missing")
def test_load_rngfix_l1_is_frozen_and_excluded() -> None:
    from hwm_faithful.training.checkpoint import load_checkpoint

    blob = load_checkpoint(RNGFIX, map_location="cpu")
    assert blob["format"] == "hwm_faithful_l1"
    assert int(blob["seed"]) == 246
    assert int(blob["epoch"]) == 3
    assert int(blob["global_step"]) == 120823
    assert int(blob["sample_step"]) == 15465472
    model = Level1WorldModel()
    model.encoder.load_state_dict(blob["encoder"], strict=True)
    model.predictor.load_state_dict(blob["predictor"], strict=True)
    from hwm_faithful.level2.freeze import freeze_module
    from hwm_faithful.level2.world_model import Level2WorldModel
    from hwm_faithful.losses.level2_objective import level2_prediction_losses

    freeze_module(model)
    l2 = Level2WorldModel()
    opt = torch.optim.Adam(l2.parameters(), lr=1e-3)
    opt_ids = _optimizer_param_ids(opt)
    assert all(id(p) not in opt_ids for p in model.parameters())
    assert count_trainable_parameters(model) == 0
    images = torch.randn(7, 2, 3, IMAGE_SIZE, IMAGE_SIZE)
    proprio = torch.randn(7, 2, 2)
    chunks = torch.randn(6, 2, 10, 2)
    with torch.no_grad():
        h_gt = model.encode_sequence(images, proprio).fused
    fwd = l2.forward_train(h_gt, chunks)
    loss = level2_prediction_losses(fwd.h_gt, fwd.h_pred).total
    loss.backward()
    assert all(p.grad is None for p in model.parameters())
    last = l2.posterior.posterior_net[-1]
    assert last.weight.grad is not None
    assert last.weight.grad[: l2.posterior.z_dim].abs().sum() > 0
    assert last.weight.grad[l2.posterior.z_dim :].abs().sum() == 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in l2.predictor.parameters()
    )
    enc_before = _param_digest(model.encoder)
    opt.step()
    assert _param_digest(model.encoder) == enc_before


L2_LATEST = Path(
    "/storage/scratch1/2/anampally3/hwm-director-antmaze/"
    "checkpoints/hwm_faithful/l2/latest.pt"
)


@pytest.mark.skipif(not L2_LATEST.is_file(), reason="trained L2 checkpoint missing")
def test_trained_l2_checkpoint_loads_and_l1_matches_rngfix() -> None:
    from hwm_faithful.training.checkpoint import load_checkpoint
    from hwm_faithful.training.l2_checkpoint import load_l2_checkpoint
    from hwm_faithful.level2.world_model import Level2WorldModel
    from hwm_faithful.level2.freeze import freeze_module
    from hwm_faithful.models.level1_world_model import Level1WorldModel
    from hwm_faithful.planning.hierarchical_planner import HierarchicalPlanner
    from hwm_faithful.planning.config import Level1MPPIConfig, Level2MPPIConfig

    l1_blob = load_checkpoint(RNGFIX, map_location="cpu")
    l2_blob = load_l2_checkpoint(L2_LATEST, map_location="cpu")
    assert l2_blob["format"] == "hwm_faithful_l2"
    assert int(l2_blob["epoch"]) == 5
    assert int(l2_blob["sample_step"]) == 10789632
    assert l2_blob.get("optimizer") is not None
    assert l2_blob.get("scheduler") is not None
    for k, v in l1_blob["encoder"].items():
        torch.testing.assert_close(v, l2_blob["l1_encoder"][k], atol=0.0, rtol=0.0)
    for k, v in l1_blob["predictor"].items():
        torch.testing.assert_close(v, l2_blob["l1_predictor"][k], atol=0.0, rtol=0.0)
    l1 = Level1WorldModel()
    l2 = Level2WorldModel()
    l1.encoder.load_state_dict(l2_blob["l1_encoder"])
    l1.predictor.load_state_dict(l2_blob["l1_predictor"])
    l2.posterior.load_state_dict(l2_blob["l2_posterior"])
    l2.predictor.load_state_dict(l2_blob["l2_predictor"])
    freeze_module(l1)
    assert count_trainable_parameters(l1) == 0
    assert torch.isfinite(next(iter(l2.posterior.parameters()))).all()
    assert torch.isfinite(next(iter(l2.predictor.parameters()))).all()
    h0 = torch.randn(1, 18, 43, 43)
    z = torch.randn(6, 1, 8)
    rolled = l2.predictor.rollout(h0, z)
    assert rolled.fused.shape[0] == 7
    assert torch.isfinite(rolled.fused).all()
    l1c = Level1MPPIConfig(num_samples=4, noise_sigma=5.0, lambda_=0.0025)
    l2c = Level2MPPIConfig(num_samples=4, noise_sigma=10.0, lambda_=0.0025)
    planner = HierarchicalPlanner(l1.predictor, l2.predictor, l1c, l2c)
    goal = torch.randn(1, 16, 43, 43)
    out = planner.plan(h0, goal, l2_horizon=2, l1_horizon=10)
    torch.testing.assert_close(out.l1_target, out.level2.predicted_visual[1])
    assert out.diagnostics["l1_horizon"] == 10
    assert out.diagnostics["handoff"] == "pred_obs[1]"
    assert torch.isfinite(out.level1.action_sequence).all()
