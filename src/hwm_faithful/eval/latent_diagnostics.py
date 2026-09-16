"""Paired latent diagnostics for reproduced vs released L1.

Evaluation only. No training. Does not import the env package so CPU tests
can select trials and summarize tensors without MuJoCo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ORIG_PROGRESS_MIN = 0.15
OURS_PROGRESS_MAX = 0.05
N_SELECT = 16
BUCKETS = (0.25, 0.5, 0.75, 1.0)


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def select_divergent_trials(
    orig_results: dict[str, Any],
    ours_results: dict[str, Any],
    *,
    n: int = N_SELECT,
    orig_min: float = ORIG_PROGRESS_MIN,
    ours_max: float = OURS_PROGRESS_MAX,
) -> list[dict[str, Any]]:
    """Deterministic 16-trial subset: original progresses, ours does not.

    Prefers 4 trials per distance bucket, ranked by orig−ours reduction.
    """
    orig = {int(r["trial_id"]): r for r in orig_results["trials"] if r.get("env_ok")}
    ours = {int(r["trial_id"]): r for r in ours_results["trials"] if r.get("env_ok")}
    ids = sorted(set(orig) & set(ours))
    candidates: list[dict[str, Any]] = []
    for tid in ids:
        o = orig[tid]
        u = ours[tid]
        o_red = float(o["distance_reduction"])
        u_red = float(u["distance_reduction"])
        if o_red < orig_min or u_red > ours_max:
            continue
        candidates.append(
            {
                "trial_id": tid,
                "bucket": float(o["bucket"]),
                "orig_reduction": o_red,
                "ours_reduction": u_red,
                "delta_reduction": o_red - u_red,
                "orig_disp": float(o.get("displacement", 0.0)),
                "ours_disp": float(u.get("displacement", 0.0)),
            }
        )
    candidates.sort(key=lambda r: (-float(r["bucket"]), -r["delta_reduction"], r["trial_id"]))
    per = max(1, n // len(BUCKETS))
    chosen: list[dict[str, Any]] = []
    used: set[int] = set()
    for b in BUCKETS:
        bucket_rows = [c for c in candidates if abs(c["bucket"] - b) < 1e-6]
        for row in bucket_rows[:per]:
            if row["trial_id"] not in used:
                chosen.append(row)
                used.add(row["trial_id"])
        if len(chosen) >= n:
            break
    if len(chosen) < n:
        for row in candidates:
            if row["trial_id"] in used:
                continue
            chosen.append(row)
            used.add(row["trial_id"])
            if len(chosen) >= n:
                break
    chosen = chosen[:n]
    chosen.sort(key=lambda r: (r["bucket"], r["trial_id"]))
    if len(chosen) < n:
        raise RuntimeError(
            f"only found {len(chosen)}/{n} trials with orig red>={orig_min} "
            f"and ours red<={ours_max}"
        )
    return chosen


def cost_geometry(costs: np.ndarray) -> dict[str, float]:
    c = np.asarray(costs, dtype=np.float64).reshape(-1)
    c = c[np.isfinite(c)]
    if c.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "median": float("nan"),
            "best_vs_median": float("nan"),
            "best_vs_worst": float("nan"),
            "cv": float("nan"),
        }
    mean = float(c.mean())
    std = float(c.std())
    lo = float(c.min())
    hi = float(c.max())
    med = float(np.median(c))
    return {
        "n": int(c.size),
        "mean": mean,
        "std": std,
        "min": lo,
        "max": hi,
        "median": med,
        "best_vs_median": med - lo,
        "best_vs_worst": hi - lo,
        "cv": float(std / mean) if abs(mean) > 1e-12 else float("nan"),
    }


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 5 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if denom < 1e-12:
        return float("nan")
    return float((ra * rb).sum() / denom)


def classify_failure(
    *,
    encoder_delta_ratio: float,
    encoder_goal_ratio: float,
    residual_ratio: float,
    action_spread_ratio: float,
    cost_cv_orig: float,
    cost_cv_ours: float,
    spearman_orig: float,
    spearman_ours: float,
    pred_improve_std_ratio: float,
) -> dict[str, Any]:
    """E encoder / F predictor / G cost geometry / mixed."""
    e = encoder_delta_ratio < 0.25 or encoder_goal_ratio < 0.25
    f = residual_ratio < 0.25 or action_spread_ratio < 0.25
    orig_cost_has_range = np.isfinite(cost_cv_orig) and cost_cv_orig > 0.02
    ours_flat = (not np.isfinite(cost_cv_ours)) or cost_cv_ours < 0.05 * max(
        cost_cv_orig, 1e-6
    ) or (
        orig_cost_has_range and np.isfinite(cost_cv_ours) and cost_cv_ours < 0.05
    )
    ours_misaligned = np.isfinite(spearman_orig) and spearman_orig < -0.15 and (
        not np.isfinite(spearman_ours) or spearman_ours > -0.05
    )
    g = (not e) and (not f) and (
        ours_flat or ours_misaligned or pred_improve_std_ratio < 0.25
    )
    flags = {"E": bool(e), "F": bool(f), "G": bool(g)}
    n_flags = sum(flags.values())
    if n_flags == 0:
        letter = "mixed"
        text = "No single collapse threshold fired; inspect per-trial tables."
    elif n_flags > 1:
        letter = "mixed"
        hit = "+".join(k for k, v in flags.items() if v)
        text = f"Multiple collapses: {hit}."
    else:
        letter = next(k for k, v in flags.items() if v)
        text = {
            "E": "Encoder visual latents are over-smooth / poorly state-discriminative.",
            "F": "Encoder separates states enough, but f_L residuals are near-zero / action-insensitive.",
            "G": "Encoder and f_L move, but MPPI cost / latent goal-distance is flat or misaligned.",
        }[letter]
    return {
        "letter": letter,
        "text": text,
        "flags": flags,
        "encoder_delta_ratio": encoder_delta_ratio,
        "encoder_goal_ratio": encoder_goal_ratio,
        "residual_ratio": residual_ratio,
        "action_spread_ratio": action_spread_ratio,
        "cost_cv_orig": cost_cv_orig,
        "cost_cv_ours": cost_cv_ours,
        "spearman_orig": spearman_orig,
        "spearman_ours": spearman_ours,
        "pred_improve_std_ratio": pred_improve_std_ratio,
    }
