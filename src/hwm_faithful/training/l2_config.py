"""Active Level-2 training settings from ``large_diverse_25maps_l2.yaml``.

Traced from the released YAML + executed Python at SHA ``e197375``
(``pldm/train.py``, ``optimizer_factory.py``, ``schedulers.py``,
``D4RLDataset``). Dead YAML fields are listed below the dataclass and
are **not** used by this trainer.

This is **not** copied from L1 defaults. Epochs, workers, prefetch,
compile omission, and objectives are the L2 YAML values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hwm_faithful.losses.coefficients import PRED_OBS_COEFF, PRED_PROPRIO_COEFF
from hwm_faithful.shapes import (
    ACTION_DIM,
    L2_N_STEPS,
    L2_STEP_SKIP,
    Z_DIM,
)
from hwm_faithful.training.config import (
    ADAM_WEIGHT_DECAY,
    EXPECTED_25MAP_FRAMES,
    LR_BATCH_REF,
    YAML_BASE_LR,
)


DEFAULT_L1_CHECKPOINT = (
    "/storage/scratch1/2/anampally3/hwm-director-antmaze/"
    "checkpoints/hwm_faithful/l1_rngfix/latest.pt"
)

# Original L2 DatasetFactory: 40 valid starts/episode × 44,959 episodes.
EXPECTED_L2_WINDOWS = 1_798_360
EXPECTED_L2_BATCHES_PER_EPOCH = 14_049  # 1798360 // 128, drop_last
EXPECTED_L2_EPOCH_PASSES = 6  # range(epoch, epochs+1) with epochs=5
EXPECTED_L2_TOTAL_STEPS = EXPECTED_L2_EPOCH_PASSES * EXPECTED_L2_BATCHES_PER_EPOCH  # 84294


@dataclass
class Level2TrainConfig:
    """Active L2 training config. Frozen L1 path comes from CLI / sbatch."""

    # DATA (active; original L2 YAML d4rl_config)
    n_steps: int = 15  # YAML n_steps; window count uses max(n_steps, 61)=61
    l2_step_skip: int = L2_STEP_SKIP
    l2_n_steps: int = L2_N_STEPS
    chunked_actions: bool = True
    batch_size: int = 128
    normalize: bool = True
    normalizer_hardset: bool = True
    shuffle: bool = True
    drop_last: bool = True
    # Original L2 YAML: num_workers 12, prefetch 6.
    num_workers: int = 12
    prefetch_factor: int = 6
    pin_memory: bool = True
    prioritized: bool = False
    l1_only: bool = False

    # MODEL (active)
    freeze_l1: bool = True
    load_l1_only: bool = True
    train_l1: bool = False
    disable_l2: bool = False
    z_dim: int = Z_DIM
    z_stochastic: bool = False
    z_min_std: float = 0.05
    posterior_arch: str = "32-32"
    posterior_input_dim: int = 20
    action_encoder_arch: str = "8-64-8"
    predictor_arch: str = "conv2"
    predictor_subclass: str = "l2_d4rl_e_p"
    predictor_residual: bool = True
    action_dim: int = ACTION_DIM
    # L1 maze YAML sets compile_model: False. L2 YAML omits the key, so
    # TrainConfig default True would compile. We keep False: not a
    # scientific field, matches executed maze L1, avoids _orig_mod keys.
    compile_model: bool = False

    # OBJECTIVES (active; L2 YAML objectives_l2.objectives)
    objectives: tuple[str, ...] = ("PredictionObs", "PredictionProprio")
    prediction_obs_coeff: float = PRED_OBS_COEFF
    prediction_proprio_coeff: float = PRED_PROPRIO_COEFF

    # OPTIMIZER / SCHEDULER (active L2 YAML + TrainConfig Cosine default)
    optimizer_type: str = "Adam"
    base_lr: float = YAML_BASE_LR
    weight_decay: float = ADAM_WEIGHT_DECAY
    optimizer_schedule: str = "cosine"
    # Original OptimizerFactory still lists frozen L1 params. User requires
    # L1 absent from our optimizer; frozen weights still do not update.
    include_l1_in_optimizer: bool = False
    grad_clip: float | None = None
    mixed_precision: bool = False  # original has no AMP

    # TRAINING (active)
    epochs: int = 5
    # Original loop is ``range(epoch, epochs + 1)`` → 6 passes when epochs=5.
    epoch_end_inclusive: bool = True
    seed: int = 246
    save_every_n_epochs: int = 1
    # Infra-only crash snapshots. Same payload as epoch checkpoints.
    save_every_n_steps: int | None = 2000
    log_every: int = 100
    resume_if_possible: bool = True
    deterministic: bool = True

    # Runtime / CLI (not YAML)
    data_path: str | None = None
    images_path: str | None = None
    output_dir: str | None = None
    resume_path: str | None = None
    l1_checkpoint: str = DEFAULT_L1_CHECKPOINT
    device: str = "cuda"
    max_steps: int | None = None
    max_windows: int | None = None
    max_epochs: int | None = None
    require_25maps: bool = False
    expected_frames: int = EXPECTED_25MAP_FRAMES

    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def scaled_base_lr(self) -> float:
        return self.base_lr * self.batch_size / LR_BATCH_REF

    @property
    def n_epoch_passes(self) -> int:
        n = self.epochs if self.max_epochs is None else int(self.max_epochs)
        return n + 1 if self.epoch_end_inclusive else n

    @property
    def warmup_steps(self) -> int:
        """``int(0.10 * YAML_epochs * batch_steps)``. YAML epochs=5, not 6."""
        return int(0.10 * self.epochs * EXPECTED_L2_BATCHES_PER_EPOCH)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["scaled_base_lr"] = self.scaled_base_lr
        d["n_epoch_passes"] = self.n_epoch_passes
        d["expected_l2_windows"] = EXPECTED_L2_WINDOWS
        d["expected_batches_per_epoch"] = EXPECTED_L2_BATCHES_PER_EPOCH
        d["expected_total_steps"] = EXPECTED_L2_TOTAL_STEPS
        return d


L2_DEAD_YAML_FIELDS: dict[str, str] = {
    "val_fraction: 0.2": "D4RL factory sets val_ds=None; unused for L2.",
    "objectives_l2.vicreg_obs": "Present in YAML but not in objectives_l2.objectives.",
    "objectives_l2.probe": "Not listed in objectives_l2.objectives.",
    "predictor_ln: true": "SequencePredictor builds unused LayerNorm; ConvPredictor never applies it.",
    "backbone.channels: 16 / final_ln: false / late_proprio id_expand": "IdentityEncoder concats L1 maps; 0 params.",
    "backbone_width_factor: 2": "No Python code reads this.",
    "compile_model default True": "L2 YAML omits the key; TrainConfig default True. We keep False like maze L1.",
    "wandb: true": "Disabled for our jobs; not part of the model.",
    "eval_* / eval_cfg / h_d4rl_planning": "Evaluation YAML; not L2 training.",
    "load_checkpoint_path original 3-9-1-seed248": "We load corrected rngfix L1, not the released seed-248 ckpt.",
    "z_discrete / prior_arch / posterior_drop_p": "Unused on the executed z=mu path.",
}


def l2_overfit_config(**overrides: Any) -> Level2TrainConfig:
    """Tiny real-subset overfit: Constant LR so step 0 is not a no-op."""
    cfg = Level2TrainConfig(
        batch_size=4,
        num_workers=0,
        prefetch_factor=4,
        shuffle=False,
        drop_last=False,
        optimizer_schedule="constant",
        epochs=40,
        epoch_end_inclusive=False,
        max_windows=8,
        max_steps=40,
        log_every=1,
        save_every_n_epochs=1,
        pin_memory=False,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def l2_smoke_config(**overrides: Any) -> Level2TrainConfig:
    cfg = Level2TrainConfig(
        max_steps=400,
        log_every=10,
        epochs=5,
        epoch_end_inclusive=True,
        save_every_n_epochs=1,
        save_every_n_steps=200,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def resolve_device(name: str) -> str:
    import torch

    if name == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return name


def output_path(cfg: Level2TrainConfig) -> Path:
    if not cfg.output_dir:
        raise ValueError("output_dir is required")
    return Path(cfg.output_dir)
