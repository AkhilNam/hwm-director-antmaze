"""CLI for faithful Level-2 training, smoke, and resume.

Paths come from flags / environment. Frozen L1 is the corrected rngfix
checkpoint. Does not train Level 1. Does not modify images.npy / data.p.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from hwm_faithful.data.diverse_maze import DiverseMazePaths
from hwm_faithful.training.dataset import (
    describe_images,
    locate_25maps_images,
    make_level2_loader,
)
from hwm_faithful.training.l2_checkpoint import (
    pick_latest_l2_checkpoint,
    write_json,
)
from hwm_faithful.training.l2_config import (
    DEFAULT_L1_CHECKPOINT,
    EXPECTED_L2_BATCHES_PER_EPOCH,
    EXPECTED_L2_TOTAL_STEPS,
    EXPECTED_L2_WINDOWS,
    L2_DEAD_YAML_FIELDS,
    Level2TrainConfig,
    l2_overfit_config,
    l2_smoke_config,
    resolve_device,
)
from hwm_faithful.training.level2_trainer import Level2Trainer, summarize_l2_run


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, default=str), flush=True)


def _default_probe_paths() -> tuple[str | None, str | None]:
    p = DiverseMazePaths.probe()
    data = str(p.pickle_path) if p.pickle_path.is_file() else None
    images = str(p.images_path) if p.images_path is not None else None
    return data, images


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Faithful HWM Level-2 trainer")
    p.add_argument(
        "--mode",
        required=True,
        choices=("train", "overfit", "smoke", "describe-images", "describe-dataset"),
    )
    p.add_argument("--data-path", default=None)
    p.add_argument("--images-path", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--l1-checkpoint", default=DEFAULT_L1_CHECKPOINT)
    p.add_argument("--resume", default=None, dest="resume_path")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-windows", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--prefetch-factor", type=int, default=None)
    p.add_argument("--save-every-n-steps", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--require-25maps", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    return p


def _apply_cli(cfg: Level2TrainConfig, args: argparse.Namespace) -> Level2TrainConfig:
    probe_data, probe_images = _default_probe_paths()
    cfg.data_path = args.data_path or cfg.data_path or probe_data
    cfg.images_path = args.images_path or cfg.images_path or probe_images
    cfg.output_dir = args.output_dir or cfg.output_dir
    cfg.resume_path = args.resume_path or cfg.resume_path
    cfg.l1_checkpoint = args.l1_checkpoint or cfg.l1_checkpoint
    cfg.device = resolve_device(args.device)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.max_windows is not None:
        cfg.max_windows = args.max_windows
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.prefetch_factor is not None:
        cfg.prefetch_factor = args.prefetch_factor
    if args.save_every_n_steps is not None:
        cfg.save_every_n_steps = args.save_every_n_steps
    if args.log_every is not None:
        cfg.log_every = args.log_every
    if args.require_25maps:
        cfg.require_25maps = True
    if args.no_resume:
        cfg.resume_if_possible = False
        cfg.resume_path = None
    cfg.pin_memory = cfg.device == "cuda"
    return cfg


def cmd_describe_images(args: argparse.Namespace) -> int:
    path = args.images_path or locate_25maps_images()
    if path is None:
        _print_json({"found": False, "blocker": "images.npy not found"})
        return 2
    info = describe_images(path)
    _print_json(info)
    return 0 if info["matches_25map_expectation"] else 3


def cmd_describe_dataset(cfg: Level2TrainConfig) -> int:
    loader = make_level2_loader(cfg)
    n_windows = len(loader.dataset)
    n_batches = len(loader)
    payload = {
        "n_windows": n_windows,
        "n_batches": n_batches,
        "batch_size": cfg.batch_size,
        "drop_last": cfg.drop_last,
        "shuffle": cfg.shuffle,
        "expected_windows": EXPECTED_L2_WINDOWS,
        "expected_batches_per_epoch": EXPECTED_L2_BATCHES_PER_EPOCH,
        "n_epoch_passes": cfg.n_epoch_passes,
        "expected_total_steps": EXPECTED_L2_TOTAL_STEPS,
        "total_steps_this_config": cfg.n_epoch_passes * n_batches
        if cfg.max_steps is None
        else min(cfg.max_steps, cfg.n_epoch_passes * n_batches),
        "l1_checkpoint": cfg.l1_checkpoint,
        "data_path": cfg.data_path,
        "images_path": cfg.images_path,
    }
    if cfg.output_dir:
        write_json(Path(cfg.output_dir) / "dataset_describe.json", payload)
    _print_json(payload)
    return 0


def cmd_train(cfg: Level2TrainConfig, *, label: str) -> int:
    if cfg.output_dir is None:
        raise SystemExit("--output-dir is required")
    if cfg.require_25maps and locate_25maps_images(cfg.images_path) is None:
        print(
            "BLOCKER: 25-map images.npy not found. Refusing L2 training.",
            file=sys.stderr,
        )
        return 2
    if cfg.train_l1:
        raise SystemExit("train_l1 must be False for L2")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", cfg.to_dict())
    write_json(out / "dead_yaml_fields.json", L2_DEAD_YAML_FIELDS)
    trainer = Level2Trainer(cfg)
    trainer.assert_l1_frozen()
    history = trainer.train()
    trainer.assert_l1_frozen()
    summary: dict[str, Any] = {
        "label": label,
        "n_logged": len(history),
        "last": history[-1] if history else None,
        "output_dir": str(out),
        "device": cfg.device,
        "l1_source": trainer.l1_meta,
        "l1_encoder_sha256": trainer._l1_encoder_digest,
        "l1_predictor_sha256": trainer._l1_predictor_digest,
        "latest": str(pick_latest_l2_checkpoint(out) or ""),
    }
    if history:
        summary["run"] = summarize_l2_run(history)
    write_json(out / "train_summary.json", summary)
    _print_json(summary)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.mode == "describe-images":
        return cmd_describe_images(args)

    if args.mode == "overfit":
        cfg = l2_overfit_config()
    elif args.mode == "smoke":
        cfg = l2_smoke_config()
    else:
        cfg = Level2TrainConfig()
    cfg = _apply_cli(cfg, args)

    if args.mode == "describe-dataset":
        return cmd_describe_dataset(cfg)
    if args.mode in ("train", "overfit", "smoke"):
        if args.mode == "train":
            cfg.require_25maps = True
        return cmd_train(cfg, label=args.mode)
    raise SystemExit(f"unknown mode {args.mode}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    raise SystemExit(main())
