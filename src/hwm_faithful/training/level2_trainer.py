"""Level-2 trainer for the faithful HWM.

Independently implemented. Matches the executed original loop in
``pldm/train.py`` for L2 Diverse Maze:

    freeze L1, skip-10 encode, posterior z=mu, residual f_H,
    PredictionObs + PredictionProprio, Adam cosine.

Does not train Level 1. Frozen L1 is excluded from the optimizer.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from hwm_faithful.level2.freeze import freeze_module
from hwm_faithful.level2.world_model import Level2WorldModel
from hwm_faithful.losses.level2_objective import (
    Level2ObjectiveOutput,
    level2_prediction_losses,
)
from hwm_faithful.models.level1_world_model import Level1WorldModel
from hwm_faithful.models.visual_encoder import count_trainable_parameters
from hwm_faithful.training.checkpoint import load_checkpoint
from hwm_faithful.training.dataset import make_level2_loader
from hwm_faithful.training.l2_checkpoint import (
    apply_l2_checkpoint,
    checkpoint_filename,
    load_l2_checkpoint,
    pick_latest_l2_checkpoint,
    save_l2_checkpoint,
)
from hwm_faithful.training.l2_config import ADAM_WEIGHT_DECAY, Level2TrainConfig
from hwm_faithful.training.level1_trainer import seed_everything
from hwm_faithful.training.scheduler import CosineWarmupScheduler


def _module_grad_norm(module: torch.nn.Module) -> float:
    total = 0.0
    has_grad = False
    for p in module.parameters():
        if p.grad is None:
            continue
        has_grad = True
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            return float("nan")
        total += float(g.float().norm().item() ** 2)
    if not has_grad:
        return 0.0
    return math.sqrt(total)


def _param_digest(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in module.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _tensor_stats(x: torch.Tensor) -> dict[str, float]:
    xf = x.detach().float()
    return {
        "mean": float(xf.mean().item()),
        "std": float(xf.std(unbiased=False).item()) if xf.numel() > 1 else 0.0,
        "min": float(xf.min().item()),
        "max": float(xf.max().item()),
        "abs_mean": float(xf.abs().mean().item()),
        "finite": bool(torch.isfinite(xf).all()),
    }


def _optimizer_param_ids(optimizer: torch.optim.Optimizer) -> set[int]:
    ids: set[int] = set()
    for group in optimizer.param_groups:
        for p in group["params"]:
            ids.add(id(p))
    return ids


def _metrics_from_loss(out: Level2ObjectiveOutput) -> dict[str, float]:
    return {
        "loss": float(out.total.item()),
        "prediction_obs": float(out.prediction_obs.item()),
        "prediction_obs_raw": float(out.prediction_obs_raw.item()),
        "prediction_proprio": float(out.prediction_proprio.item()),
        "prediction_proprio_raw": float(out.prediction_proprio_raw.item()),
    }


class Level2Trainer:
    """Frozen L1 encoder + trainable L2 posterior / f_H."""

    def __init__(self, cfg: Level2TrainConfig, loader: DataLoader | None = None) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        seed_everything(cfg.seed, deterministic=cfg.deterministic)

        if not cfg.l1_checkpoint:
            raise ValueError("l1_checkpoint is required")
        l1_path = Path(cfg.l1_checkpoint)
        if not l1_path.is_file():
            raise FileNotFoundError(l1_path)

        self.l1 = Level1WorldModel().to(self.device)
        blob = load_checkpoint(l1_path, map_location=self.device)
        if blob.get("format") != "hwm_faithful_l1":
            raise ValueError(f"{l1_path} is not a hwm_faithful_l1 checkpoint")
        self.l1.encoder.load_state_dict(blob["encoder"], strict=True)
        self.l1.predictor.load_state_dict(blob["predictor"], strict=True)
        self.l1_meta = {
            "path": str(l1_path.resolve()),
            "epoch": int(blob["epoch"]),
            "global_step": int(blob["global_step"]),
            "sample_step": int(blob["sample_step"]),
            "seed": int(blob.get("seed", -1)),
            "format": blob.get("format"),
        }
        freeze_module(self.l1)
        self.l1.train()  # original freeze does not call eval()
        self._l1_encoder_digest = _param_digest(self.l1.encoder)
        self._l1_predictor_digest = _param_digest(self.l1.predictor)

        self.l2 = Level2WorldModel().to(self.device)
        if cfg.compile_model:
            self.l2 = torch.compile(self.l2)  # type: ignore[assignment]

        l2_params = [p for p in self.l2.parameters() if p.requires_grad]
        if cfg.include_l1_in_optimizer:
            raise RuntimeError("include_l1_in_optimizer is forbidden for faithful L2")
        self.optimizer = torch.optim.Adam(
            l2_params, weight_decay=cfg.weight_decay or ADAM_WEIGHT_DECAY
        )
        opt_ids = _optimizer_param_ids(self.optimizer)
        for p in self.l1.parameters():
            if id(p) in opt_ids:
                raise RuntimeError("frozen L1 parameter leaked into the L2 optimizer")
            if p.requires_grad:
                raise RuntimeError("L1 parameter is still trainable after freeze")

        self.loader = loader if loader is not None else make_level2_loader(cfg)
        batch_steps = max(len(self.loader), 1)
        self.scheduler = CosineWarmupScheduler.from_config(
            self.optimizer, cfg, batch_steps=batch_steps  # type: ignore[arg-type]
        )

        self.epoch = 0
        self.global_step = 0
        self.sample_step = 0
        self._resume_completed_step: int | None = None
        self.history: list[dict[str, Any]] = []
        self.output_dir = Path(cfg.output_dir) if cfg.output_dir else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        n_post = count_trainable_parameters(self.posterior)
        n_enc = count_trainable_parameters(self.predictor.action_encoder)
        n_conv = count_trainable_parameters(self.predictor.blocks)
        print(
            f"loaded frozen L1 from {l1_path} "
            f"epoch={self.l1_meta['epoch']} step={self.l1_meta['global_step']} "
            f"sample_step={self.l1_meta['sample_step']} seed={self.l1_meta['seed']}",
            flush=True,
        )
        print(
            f"L2 params posterior={n_post} action_encoder={n_enc} "
            f"conv={n_conv} f_H={n_enc + n_conv} trainable={n_post + n_enc + n_conv} "
            f"L1_trainable={count_trainable_parameters(self.l1)}",
            flush=True,
        )
        self._maybe_resume()

    @property
    def encoder(self) -> torch.nn.Module:
        return self.l1.encoder

    @property
    def l1_predictor(self) -> torch.nn.Module:
        return self.l1.predictor

    @property
    def posterior(self) -> torch.nn.Module:
        return self.l2.posterior

    @property
    def predictor(self) -> torch.nn.Module:
        return self.l2.predictor

    def _log_path(self) -> Path | None:
        if self.output_dir is None:
            return None
        return self.output_dir / "metrics.jsonl"

    def _append_log(self, row: dict[str, Any]) -> None:
        self.history.append(row)
        path = self._log_path()
        if path is None:
            return
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def assert_l1_frozen(self) -> None:
        if count_trainable_parameters(self.l1) != 0:
            raise RuntimeError("L1 has trainable parameters during L2 training")
        opt_ids = _optimizer_param_ids(self.optimizer)
        for p in self.l1.parameters():
            if id(p) in opt_ids:
                raise RuntimeError("L1 parameter is in the L2 optimizer")
            if p.requires_grad:
                raise RuntimeError("L1 requires_grad is True")
        if _param_digest(self.l1.encoder) != self._l1_encoder_digest:
            raise RuntimeError("frozen L1 encoder weights changed")
        if _param_digest(self.l1.predictor) != self._l1_predictor_digest:
            raise RuntimeError("frozen L1 predictor weights changed")

    def _maybe_resume(self) -> bool:
        path = None
        if self.cfg.resume_path:
            path = Path(self.cfg.resume_path)
        elif self.cfg.resume_if_possible and self.output_dir is not None:
            path = pick_latest_l2_checkpoint(self.output_dir)
        if path is None:
            return False
        blob = load_l2_checkpoint(path, map_location=self.device)
        apply_l2_checkpoint(
            blob,
            l1_encoder=None,
            l1_predictor=None,
            l2_posterior=self.posterior,
            l2_predictor=self.predictor,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
        )
        self.epoch = int(blob["epoch"])
        self.global_step = int(blob["global_step"])
        self.sample_step = int(blob["sample_step"])
        self._resume_completed_step = self.global_step
        self.assert_l1_frozen()
        print(
            f"resumed L2 from {path} epoch={self.epoch} "
            f"step={self.global_step} sample_step={self.sample_step} "
            f"next_step={self.global_step + 1} last_lr={self.scheduler.last_lr}",
            flush=True,
        )
        return True

    def save(self, epoch: int | None = None) -> Path | None:
        if self.output_dir is None:
            return None
        self.assert_l1_frozen()
        epoch = self.epoch if epoch is None else int(epoch)
        name = checkpoint_filename(epoch, self.sample_step)
        path = save_l2_checkpoint(
            self.output_dir / name,
            l1_encoder=self.encoder,
            l1_predictor=self.l1_predictor,
            l2_posterior=self.posterior,
            l2_predictor=self.predictor,
            optimizer=self.optimizer,
            scheduler_state=self.scheduler.state_dict(),
            epoch=epoch,
            global_step=self.global_step,
            sample_step=self.sample_step,
            config=self.cfg,
            seed=self.cfg.seed,
            extra={
                "l1_source": self.l1_meta,
                "l1_encoder_sha256": self._l1_encoder_digest,
                "l1_predictor_sha256": self._l1_predictor_digest,
            },
        )
        latest = self.output_dir / "latest.pt"
        try:
            if latest.exists() or latest.is_symlink():
                latest.unlink()
            os.link(path, latest)
        except OSError:
            shutil.copy2(path, latest)
        print(f"saved {path}", flush=True)
        return path

    def _encode_l1(
        self, images: torch.Tensor, proprio: torch.Tensor
    ) -> torch.Tensor:
        """Frozen L1 encode under no_grad. ``images/proprio`` are time-leading."""
        with torch.no_grad():
            fused = self.l1.encode_sequence(images, proprio).fused
        return fused

    def _forward_batch(self, batch: dict[str, torch.Tensor]) -> tuple[Level2ObjectiveOutput, Any]:
        images = batch["images"].to(self.device, non_blocking=True).transpose(0, 1)
        proprio = batch["proprio"].to(self.device, non_blocking=True).transpose(0, 1)
        chunks = batch["action_chunks"].to(self.device, non_blocking=True).transpose(0, 1)
        h_gt = self._encode_l1(images, proprio)
        fwd = self.l2.forward_train(h_gt, chunks)
        out = level2_prediction_losses(fwd.h_gt, fwd.h_pred)
        return out, fwd

    def train(self) -> list[dict[str, Any]]:
        cfg = self.cfg
        self.l1.train()
        self.l2.train()
        n_passes = cfg.n_epoch_passes
        start_epoch = self.epoch
        steps_done_this_run = 0
        epoch = start_epoch
        nan_inf = 0

        while True:
            self.epoch = epoch
            epoch_t0 = time.time()
            n_batches = max(len(self.loader), 1)
            end_time = time.time()
            for batch_idx, batch in enumerate(self.loader):
                start_time = time.time()
                data_time = start_time - end_time
                step = epoch * n_batches + batch_idx
                if (
                    self._resume_completed_step is not None
                    and step <= self._resume_completed_step
                ):
                    end_time = time.time()
                    continue
                self.global_step = step
                t0 = start_time
                lr = self.scheduler.adjust_learning_rate(step)
                bsz = int(batch["images"].shape[0])
                self.sample_step += bsz

                self.optimizer.zero_grad(set_to_none=True)
                out, fwd = self._forward_batch(batch)
                loss = out.total
                if not torch.isfinite(loss):
                    nan_inf += 1
                    raise RuntimeError(f"NaN/inf loss at step {step}: {loss}")
                loss.backward()

                should_log = cfg.log_every <= 1 or step % cfg.log_every == 0
                if should_log:
                    post_gn = _module_grad_norm(self.posterior)
                    pred_gn = _module_grad_norm(self.predictor)
                    l1_gn = _module_grad_norm(self.l1)
                    last = self.posterior.posterior_net[-1]
                    mu_g = 0.0
                    std_g = 0.0
                    if last.weight.grad is not None:
                        zdim = self.posterior.z_dim
                        mu_g = float(last.weight.grad[:zdim].abs().sum().item())
                        std_g = float(last.weight.grad[zdim:].abs().sum().item())
                    if any(p.grad is not None for p in self.l1.parameters()):
                        raise RuntimeError(f"L1 accumulated gradients at step {step}")
                    if l1_gn != 0.0:
                        raise RuntimeError(f"nonzero L1 grad norm at step {step}: {l1_gn}")
                    if not (math.isfinite(post_gn) and math.isfinite(pred_gn)):
                        nan_inf += 1
                        raise RuntimeError(f"non-finite L2 gradients at step {step}")
                if cfg.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.l2.parameters() if p.requires_grad],
                        cfg.grad_clip,
                    )
                self.optimizer.step()
                steps_done_this_run += 1

                if should_log:
                    residual = (fwd.h_pred[1:] - fwd.h_pred[:-1]).abs().mean()
                    row = {
                        "epoch": epoch,
                        "step": step,
                        "sample_step": self.sample_step,
                        "lr": float(lr),
                        "batch_size": bsz,
                        "grad_norm_posterior": post_gn,
                        "grad_norm_predictor": pred_gn,
                        "grad_norm_l1": l1_gn,
                        "grad_norm": math.sqrt(post_gn**2 + pred_gn**2),
                        "posterior_mu_grad_abs_sum": mu_g,
                        "posterior_std_grad_abs_sum": std_g,
                        "train_time": time.time() - t0,
                        "data_time": float(data_time),
                        "residual_abs_mean": float(residual.item()),
                        "nan_inf": nan_inf,
                        **_metrics_from_loss(out),
                        **{f"z_{k}": v for k, v in _tensor_stats(fwd.z).items()},
                        **{f"mu_{k}": v for k, v in _tensor_stats(fwd.posterior_mu).items()},
                        **{f"std_{k}": v for k, v in _tensor_stats(fwd.posterior_std).items()},
                    }
                    if self.device.type == "cuda":
                        row["gpu_mem_allocated_mb"] = (
                            torch.cuda.memory_allocated() / 1e6
                        )
                        row["gpu_mem_reserved_mb"] = (
                            torch.cuda.memory_reserved() / 1e6
                        )
                        row["gpu_mem_max_allocated_mb"] = (
                            torch.cuda.max_memory_allocated() / 1e6
                        )
                    self._append_log(row)
                    print(
                        f"epoch={epoch} step={step} loss={row['loss']:.4f} "
                        f"obs={row['prediction_obs']:.4f} "
                        f"prop={row['prediction_proprio']:.4f} lr={lr:.6g} "
                        f"gn={row['grad_norm']:.4g} res={row['residual_abs_mean']:.4g} "
                        f"data={row['data_time']:.3f}s compute={row['train_time']:.3f}s",
                        flush=True,
                    )
                end_time = time.time()

                n_save = cfg.save_every_n_steps
                if n_save is not None and n_save > 0 and step > 0 and step % n_save == 0:
                    self.save(epoch)

                if cfg.max_steps is not None and steps_done_this_run >= cfg.max_steps:
                    self.save(epoch)
                    return self.history

            print(
                f"epoch {epoch} done in {time.time() - epoch_t0:.1f}s "
                f"n_batches={n_batches}",
                flush=True,
            )
            if (epoch > 0 and epoch % cfg.save_every_n_epochs == 0) or epoch >= (
                n_passes - 1
            ):
                self.save(epoch)

            epoch += 1
            if epoch >= n_passes and cfg.max_steps is None:
                break

        self.assert_l1_frozen()
        return self.history


def summarize_l2_run(history: list[dict[str, Any]]) -> dict[str, Any]:
    if not history:
        raise ValueError("need at least one logged step")
    first, last = history[0], history[-1]
    keys = ("loss", "prediction_obs", "prediction_proprio")
    compute = [float(r.get("train_time", float("nan"))) for r in history]
    data = [float(r.get("data_time", float("nan"))) for r in history]
    # Skip the first logged step for steady-state timing (loader warmup).
    steady_c = compute[1:] if len(compute) > 2 else compute
    steady_d = data[1:] if len(data) > 2 else data
    out: dict[str, Any] = {
        "n_logged": len(history),
        "first_step": first.get("step"),
        "last_step": last.get("step"),
        "first": {k: first.get(k) for k in keys},
        "last": {k: last.get(k) for k in keys},
        "nan": any(
            not math.isfinite(float(r.get("loss", float("nan")))) for r in history
        ),
        "wall_sec_per_step_mean": float(sum(compute) / max(len(compute), 1)),
        "compute_sec_per_step_mean": float(sum(compute) / max(len(compute), 1)),
        "data_time_mean": float(sum(data) / max(len(data), 1)),
        "steady_compute_sec_per_step": float(sum(steady_c) / max(len(steady_c), 1)),
        "steady_data_time": float(sum(steady_d) / max(len(steady_d), 1)),
        "steady_wall_sec_per_step": float(
            (sum(steady_c) + sum(steady_d)) / max(len(steady_c), 1)
        ),
        "peak_vram_mb": max(
            (float(r.get("gpu_mem_max_allocated_mb", 0.0)) for r in history),
            default=0.0,
        ),
        "residual_first": first.get("residual_abs_mean"),
        "residual_last": last.get("residual_abs_mean"),
        "z_mean_last": last.get("z_mean"),
        "mu_mean_last": last.get("mu_mean"),
        "std_mean_last": last.get("std_mean"),
        "posterior_std_grad_last": last.get("posterior_std_grad_abs_sum"),
        "posterior_mu_grad_last": last.get("posterior_mu_grad_abs_sum"),
        "grad_norm_l1_max": max(
            (float(r.get("grad_norm_l1", 0.0)) for r in history), default=0.0
        ),
    }
    for k in keys:
        out[f"{k}_decreased"] = float(last[k]) < float(first[k])
    return out
