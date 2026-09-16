#!/usr/bin/env python3
"""Infrastructure benchmark only. Does not change scientific hyperparameters.

Times DataLoader worker/prefetch settings on the validated 25-map mmap,
then runs a few train steps to split data wait vs GPU compute.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch

from hwm_faithful.training.config import Level1TrainConfig
from hwm_faithful.training.dataset import build_offline_dataset, make_level1_loader
from hwm_faithful.training.level1_trainer import Level1Trainer


def _gpu_util() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        name, ug, um, mem_u, mem_t = [x.strip() for x in out.split(",")]
        return {
            "name": name,
            "util_gpu": float(ug),
            "util_mem": float(um),
            "mem_used_mb": float(mem_u),
            "mem_total_mb": float(mem_t),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def time_loader(cfg: Level1TrainConfig, offline, n_warmup: int, n_batches: int) -> dict:
    loader = make_level1_loader(cfg, offline=offline)
    it = iter(loader)
    for _ in range(n_warmup):
        next(it)
    t0 = time.time()
    for _ in range(n_batches):
        batch = next(it)
        _ = batch["images"].shape
    elapsed = time.time() - t0
    del loader
    return {
        "num_workers": cfg.num_workers,
        "prefetch_factor": cfg.prefetch_factor,
        "pin_memory": cfg.pin_memory,
        "n_batches": n_batches,
        "sec_total": elapsed,
        "sec_per_batch": elapsed / max(n_batches, 1),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", required=True)
    p.add_argument("--images-path", required=True)
    p.add_argument("--report-json", required=True)
    p.add_argument("--train-steps", type=int, default=20)
    args = p.parse_args()

    base = Level1TrainConfig(
        data_path=args.data_path,
        images_path=args.images_path,
        batch_size=128,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        l1_only=True,
        require_25maps=True,
        device="cuda" if torch.cuda.is_available() else "cpu",
        num_workers=4,
        prefetch_factor=4,
    )
    t_build = time.time()
    offline = build_offline_dataset(base)
    build_s = time.time() - t_build
    print(f"dataset_init_s={build_s:.2f} n_windows={len(offline)}", flush=True)

    combos = []
    for nw in (4, 8, 10, 12):
        for pf in (2, 4):
            cfg = Level1TrainConfig(
                data_path=args.data_path,
                images_path=args.images_path,
                batch_size=128,
                shuffle=True,
                drop_last=True,
                pin_memory=True,
                l1_only=True,
                num_workers=nw,
                prefetch_factor=pf,
                device=base.device,
            )
            print(f"timing loader workers={nw} prefetch={pf}", flush=True)
            rec = time_loader(cfg, offline, n_warmup=2, n_batches=12)
            print(f"  {rec['sec_per_batch']:.4f} s/batch", flush=True)
            combos.append(rec)

    best = min(combos, key=lambda r: r["sec_per_batch"])
    print(f"BEST loader {best}", flush=True)

    train_cfg = Level1TrainConfig(
        data_path=args.data_path,
        images_path=args.images_path,
        output_dir=None,
        batch_size=128,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        l1_only=True,
        require_25maps=True,
        num_workers=int(best["num_workers"]),
        prefetch_factor=int(best["prefetch_factor"]),
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_steps=int(args.train_steps),
        log_every=1,
        resume_if_possible=False,
        optimizer_schedule="cosine",
        include_idm_in_optimizer=False,
    )
    loader = make_level1_loader(train_cfg, offline=offline)
    trainer = Level1Trainer(train_cfg, loader=loader)
    hist = trainer.train()
    gpu = _gpu_util()
    # skip first 2 steps (warmup / first-batch mmap)
    steady = hist[2:] if len(hist) > 2 else hist
    mean_train = sum(r["train_time"] for r in steady) / max(len(steady), 1)
    mean_data = sum(r.get("data_time", 0.0) for r in steady) / max(len(steady), 1)
    report = {
        "gpu": gpu,
        "dataset_init_s": build_s,
        "loader_combos": combos,
        "chosen": best,
        "train_steps": len(hist),
        "mean_train_time_s": mean_train,
        "mean_data_time_s": mean_data,
        "mean_step_s": mean_train,  # train_time is compute after batch arrives
        "overlap_note": "data_time is wait for next batch after previous step finished",
        "examples_per_s": 128 / max(mean_train, 1e-9),
        "last": hist[-1] if hist else None,
        "pin_memory": True,
        "persistent_workers": True,
    }
    print(json.dumps(report, indent=2, default=str), flush=True)
    Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_json).write_text(json.dumps(report, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
