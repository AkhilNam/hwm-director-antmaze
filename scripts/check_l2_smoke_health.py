#!/usr/bin/env python3
"""L2 smoke health check. Read-only on metrics/checkpoints. Does not train."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from hwm_faithful.training.l2_checkpoint import load_l2_checkpoint, pick_latest_l2_checkpoint
from hwm_faithful.training.l2_config import (
    EXPECTED_L2_BATCHES_PER_EPOCH,
    EXPECTED_L2_TOTAL_STEPS,
    EXPECTED_L2_WINDOWS,
)
from hwm_faithful.training.level2_trainer import summarize_l2_run


def _load_metrics(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--copy-sec", type=float, default=0.0)
    p.add_argument("--resume-ok", action="store_true")
    p.add_argument("--report-json", default=None)
    args = p.parse_args()
    out = Path(args.output_dir)
    metrics_path = out / "metrics.jsonl"
    if not metrics_path.is_file():
        raise SystemExit(f"missing {metrics_path}")
    rows = _load_metrics(metrics_path)
    if len(rows) < 2:
        raise SystemExit(f"need >=2 logged steps, got {len(rows)}")
    summary = summarize_l2_run(rows)
    latest = pick_latest_l2_checkpoint(out)
    ckpt_ok = latest is not None and latest.is_file()
    blob = load_l2_checkpoint(latest) if ckpt_ok else {}
    first, last = rows[0], rows[-1]
    checks = {
        "losses_finite": (not summary["nan"])
        and math.isfinite(float(first["loss"]))
        and math.isfinite(float(last["loss"])),
        "prediction_obs_decreased": bool(summary["prediction_obs_decreased"]),
        "prediction_proprio_decreased": bool(summary["prediction_proprio_decreased"]),
        "residual_nonzero": float(last.get("residual_abs_mean", 0.0)) > 0.0,
        "z_finite": bool(last.get("z_finite", True)),
        "mu_finite": bool(last.get("mu_finite", True)),
        "std_finite": bool(last.get("std_finite", True)),
        "l1_no_grad": float(summary["grad_norm_l1_max"]) == 0.0,
        "mu_path_grads": float(last.get("posterior_mu_grad_abs_sum", 0.0)) > 0.0,
        "std_half_no_grad": float(last.get("posterior_std_grad_abs_sum", 1.0)) == 0.0,
        "checkpoint_saved": ckpt_ok,
        "resume_ok": bool(args.resume_ok),
        "vram_stable": float(summary["peak_vram_mb"]) < 35000.0,
        "no_major_io_stall": float(summary["steady_data_time"]) < 5.0,
    }
    wall = float(summary["steady_wall_sec_per_step"])
    total_h = (
        EXPECTED_L2_TOTAL_STEPS * wall + float(args.copy_sec) + 1800.0
    ) / 3600.0
    # 25% safety margin
    estimate_h = total_h * 1.25
    slurm_h = max(12.0, math.ceil(estimate_h + 2.0))
    report = {
        "ok": all(checks.values()),
        "checks": checks,
        "failed": [k for k, v in checks.items() if not v],
        "n_logged": len(rows),
        "first_step": first.get("step"),
        "last_step": last.get("step"),
        "initial_total_loss": first.get("loss"),
        "final_total_loss": last.get("loss"),
        "initial_prediction_obs": first.get("prediction_obs"),
        "final_prediction_obs": last.get("prediction_obs"),
        "initial_prediction_proprio": first.get("prediction_proprio"),
        "final_prediction_proprio": last.get("prediction_proprio"),
        "wall_sec_per_step": summary["wall_sec_per_step_mean"],
        "steady_wall_sec_per_step": wall,
        "compute_sec_per_step": summary["compute_sec_per_step_mean"],
        "steady_compute_sec_per_step": summary["steady_compute_sec_per_step"],
        "data_time": summary["data_time_mean"],
        "steady_data_time": summary["steady_data_time"],
        "peak_vram_mb": summary["peak_vram_mb"],
        "z": {k: last.get(k) for k in last if k.startswith("z_")},
        "mu": {k: last.get(k) for k in last if k.startswith("mu_")},
        "std": {k: last.get(k) for k in last if k.startswith("std_")},
        "residual_abs_mean_last": last.get("residual_abs_mean"),
        "checkpoint": str(latest) if latest else None,
        "ckpt_epoch": blob.get("epoch"),
        "ckpt_global_step": blob.get("global_step"),
        "ckpt_sample_step": blob.get("sample_step"),
        "l1_source": (blob.get("extra") or {}).get("l1_source"),
        "valid_l2_windows": EXPECTED_L2_WINDOWS,
        "batches_per_epoch": EXPECTED_L2_BATCHES_PER_EPOCH,
        "total_optimizer_steps": EXPECTED_L2_TOTAL_STEPS,
        "copy_sec": float(args.copy_sec),
        "estimated_full_hours_raw": total_h,
        "estimated_full_hours_with_margin": estimate_h,
        "recommended_slurm_hours": slurm_h,
        "summary": summary,
    }
    print(json.dumps(report, indent=2, default=str), flush=True)
    dest = Path(args.report_json) if args.report_json else out / "smoke_health.json"
    dest.write_text(json.dumps(report, indent=2, default=str) + "\n")
    if not report["ok"]:
        print("SMOKE_HEALTH_FAIL", report["failed"], flush=True)
        return 1
    print("SMOKE_HEALTH_OK", flush=True)
    (out / "SMOKE_PASS").write_text("ok\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
