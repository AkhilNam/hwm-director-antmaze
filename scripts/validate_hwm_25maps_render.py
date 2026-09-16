#!/usr/bin/env python3
"""Read-only validation of maze2d_large_diverse_25maps/images.npy.

Checks pickle↔npy indexing, 8-shard coverage, chunked unwritten-frame
scan, original-renderer pixel parity, and a faithful L1 loader smoke.
Does not train, does not write images.npy, does not delete PNGs.

Global image index (original D4RLDataset._load_images_tensor):

    g(episode, t) = sum_{i < episode} len(observations_i) + t
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

EXPECTED_FRAMES = 4_540_859
IMAGE_HW = 98
HARD_RGB_MEAN = np.array([146.5709, 120.0509, 93.3956], dtype=np.float64)
HARD_RGB_STD = np.array([84.9847, 45.3689, 10.3962], dtype=np.float64)
LEGACY_RESUME_END_EXCLUSIVE = 59  # worker 0 resumed after episode 58


def _load_pickle(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def npy_header_info(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"not an .npy file: {path}")
        ver_maj, ver_min = fh.read(2)
        if ver_maj == 1:
            hlen = int.from_bytes(fh.read(2), "little")
            preamble = 10
        else:
            hlen = int.from_bytes(fh.read(4), "little")
            preamble = 12
        header = fh.read(hlen).decode("latin1")
        data_offset = preamble + hlen
    size = path.stat().st_size
    return {
        "magic_ok": True,
        "version": [int(ver_maj), int(ver_min)],
        "header": header.strip(),
        "data_offset": data_offset,
        "file_size": size,
        "payload_bytes": size - data_offset,
        "payload_expected": EXPECTED_FRAMES * IMAGE_HW * IMAGE_HW * 3,
    }


def shard_ranges(n_episodes: int, n_shards: int) -> list[tuple[int, int]]:
    """Match scripts/sbatch_hwm_25maps_render_array.sbatch integer split."""
    return [
        (w * n_episodes // n_shards, (w + 1) * n_episodes // n_shards)
        for w in range(n_shards)
    ]


def verify_shard_coverage(
    ranges: list[tuple[int, int]], n_episodes: int
) -> dict[str, Any]:
    covered: list[int] = []
    overlap = False
    for a, b in ranges:
        if a < 0 or b > n_episodes or a >= b:
            overlap = True
        if covered and a < covered[-1]:
            overlap = True
        covered.extend(range(a, b))
    union = set(covered)
    gaps = sorted(set(range(n_episodes)) - union)
    dups = sorted({e for e in covered if covered.count(e) > 1})[:20]
    return {
        "n_shards": len(ranges),
        "ranges": [{"start_episode": a, "end_episode_exclusive": b} for a, b in ranges],
        "no_overlap": not dups and not overlap,
        "no_gaps": not gaps,
        "covers_all_once": len(covered) == n_episodes and not dups and not gaps,
        "n_gap_episodes": len(gaps),
        "n_duplicate_episodes": len(dups),
        "gap_head": gaps[:10],
        "dup_head": dups[:10],
    }


def episode_stats(splits: list) -> dict[str, Any]:
    lengths = np.array([len(s["observations"]) for s in splits], dtype=np.int64)
    n_act = np.array([len(s["actions"]) for s in splits], dtype=np.int64)
    total = int(lengths.sum())
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    return {
        "n_episodes": int(len(splits)),
        "min_episode_length": int(lengths.min()),
        "max_episode_length": int(lengths.max()),
        "mean_episode_length": float(lengths.mean()),
        "n_unique_lengths": int(len(np.unique(lengths))),
        "all_length_101": bool(np.all(lengths == 101)),
        "actions_plus_one_eq_obs": bool(np.all(n_act + 1 == lengths)),
        "total_frames": total,
        "matches_expected_frames": total == EXPECTED_FRAMES,
        "global_index_formula": "g(episode, t) = sum(len(obs_i) for i < episode) + t",
        "lengths": lengths,
        "offsets": offsets,
    }


def global_index(offsets: np.ndarray, episode: int, t: int) -> int:
    return int(offsets[episode]) + int(t)


def scan_unwritten(
    images: np.ndarray, chunk: int
) -> dict[str, Any]:
    n = int(images.shape[0])
    n_zero = 0
    n_constant = 0
    n_low_max = 0
    zero_indices: list[int] = []
    const_indices: list[int] = []
    gmin = 255
    gmax = 0
    # per-channel running sum / sumsq over pixels
    sum_c = np.zeros(3, dtype=np.float64)
    sumsq_c = np.zeros(3, dtype=np.float64)
    n_pix = 0
    t0 = time.time()
    for start in range(0, n, chunk):
        sl = np.asarray(images[start : start + chunk])  # [C,H,W,3] uint8 copy of chunk
        mins = sl.min(axis=(1, 2, 3))
        maxs = sl.max(axis=(1, 2, 3))
        gmin = min(gmin, int(mins.min()))
        gmax = max(gmax, int(maxs.max()))
        z = np.where(maxs == 0)[0]
        c = np.where(mins == maxs)[0]
        lo = np.where(maxs < 10)[0]
        n_zero += int(z.size)
        n_constant += int(c.size)
        n_low_max += int(lo.size)
        if z.size and len(zero_indices) < 32:
            zero_indices.extend((start + z).tolist())
        if c.size and len(const_indices) < 32:
            const_indices.extend((start + c).tolist())
        flat = sl.reshape(-1, 3).astype(np.float64, copy=False)
        sum_c += flat.sum(axis=0)
        sumsq_c += np.square(flat).sum(axis=0)
        n_pix += int(flat.shape[0])
        if start == 0 or (start // chunk) % 50 == 0:
            print(
                f"scan {start}/{n} zero={n_zero} const={n_constant} "
                f"min={gmin} max={gmax}",
                flush=True,
            )
    mean = sum_c / max(n_pix, 1)
    var = sumsq_c / max(n_pix, 1) - np.square(mean)
    std = np.sqrt(np.maximum(var, 0.0))
    rel_mean = (mean - HARD_RGB_MEAN) / HARD_RGB_MEAN
    rel_std = (std - HARD_RGB_STD) / HARD_RGB_STD
    return {
        "n_frames_scanned": n,
        "chunk": chunk,
        "n_all_zero": n_zero,
        "n_constant": n_constant,
        "n_max_lt_10": n_low_max,
        "zero_index_head": zero_indices[:32],
        "constant_index_head": const_indices[:32],
        "global_min": gmin,
        "global_max": gmax,
        "channel_mean": mean.tolist(),
        "channel_std": std.tolist(),
        "hardset_mean": HARD_RGB_MEAN.tolist(),
        "hardset_std": HARD_RGB_STD.tolist(),
        "rel_diff_mean": rel_mean.tolist(),
        "rel_diff_std": rel_std.tolist(),
        "elapsed_s": time.time() - t0,
        "pass_zero_unwritten": n_zero == 0 and n_low_max == 0 and n_constant == 0,
    }


def _raw_to_npy_frame(raw: np.ndarray, transform, png_roundtrip: bool) -> np.ndarray:
    img = Image.fromarray(np.uint8(raw))
    if png_roundtrip:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            img.save(tmp.name, format="png")
            with Image.open(tmp.name) as reopened:
                img = transform(reopened)
                arr = np.array(img)
    else:
        img = transform(img)
        arr = np.array(img)
    if arr.shape != (IMAGE_HW, IMAGE_HW, 3) or arr.dtype != np.uint8:
        raise ValueError(f"unexpected frame {arr.shape} {arr.dtype}")
    return arr


def _make_drawer(config: dict, map_metadata, map_idx: int):
    from pldm_envs.diverse_maze import ant_draw, maze_draw

    env = ant_draw.load_environment(
        name=f"{config['env']}_{map_idx}", map_key=map_metadata[map_idx]
    )
    return maze_draw.create_drawer(env, env.name)


def rerender_pairs(
    splits: list,
    images: np.ndarray,
    offsets: np.ndarray,
    config: dict,
    maps,
    pairs: list[tuple[int, int]],
    *,
    png_roundtrip: bool,
    drawer_mode: str = "one",
    max_mismatch_records: int = 64,
) -> dict[str, Any]:
    from pldm_envs.diverse_maze.transforms import select_transforms

    # cache: keep every map drawer (can go stale after gym/EGL re-register)
    # one:   live drawer for the current map only (matches sequential render)
    # fresh: new drawer every frame
    if drawer_mode not in {"cache", "one", "fresh"}:
        raise ValueError(f"bad drawer_mode {drawer_mode}")

    transform = select_transforms(config["env"])
    drawers: dict[int, Any] = {}
    live_map: int | None = None
    live_drawer = None
    n_created = 0
    exact = 0
    max_abs = 0
    sum_abs = 0.0
    n_pix = 0
    mismatches: list[dict[str, Any]] = []
    t0 = time.time()
    for i, (e, t) in enumerate(pairs):
        map_idx = int(splits[e]["map_idx"])
        if drawer_mode == "fresh" or (
            drawer_mode == "one" and live_map != map_idx
        ):
            live_drawer = _make_drawer(config, maps, map_idx)
            live_map = map_idx
            n_created += 1
            drawer = live_drawer
        elif drawer_mode == "cache":
            if map_idx not in drawers:
                drawers[map_idx] = _make_drawer(config, maps, map_idx)
                n_created += 1
            drawer = drawers[map_idx]
        else:
            drawer = live_drawer
        raw = drawer.render_state(splits[e]["observations"][t])
        got = _raw_to_npy_frame(raw, transform, png_roundtrip)
        g = global_index(offsets, e, t)
        ref = np.asarray(images[g])
        d = np.abs(got.astype(np.int16) - ref.astype(np.int16))
        dmax = int(d.max())
        dmean = float(d.mean())
        max_abs = max(max_abs, dmax)
        sum_abs += float(d.sum())
        n_pix += int(d.size)
        if dmax == 0:
            exact += 1
        elif len(mismatches) < max_mismatch_records:
            mismatches.append(
                {
                    "episode": e,
                    "timestep": t,
                    "global_index": g,
                    "map_idx": map_idx,
                    "max_abs": dmax,
                    "mean_abs": dmean,
                }
            )
        if (i + 1) % 10 == 0 or i == 0:
            print(
                f"rerender {i+1}/{len(pairs)} e={e} t={t} g={g} max_abs={dmax}",
                flush=True,
            )
    return {
        "n_samples": len(pairs),
        "exact_matches": exact,
        "max_abs_diff": max_abs,
        "mean_abs_diff": (sum_abs / max(n_pix, 1)),
        "png_roundtrip": png_roundtrip,
        "drawer_mode": drawer_mode,
        "n_drawers_created": n_created,
        "n_unique_maps": len({int(splits[e]["map_idx"]) for e, _t in pairs}),
        "mismatches": mismatches,
        "elapsed_s": time.time() - t0,
        "pass": exact == len(pairs) and max_abs == 0,
    }


def build_sample_sets(
    lengths: np.ndarray,
    ranges: list[tuple[int, int]],
    rng: np.random.Generator,
    n_random: int,
) -> dict[str, list[tuple[int, int]]]:
    def mid_last(e: int) -> list[tuple[int, int]]:
        L = int(lengths[e])
        return [(e, 0), (e, L // 2), (e, L - 1)]

    legacy: list[tuple[int, int]] = []
    for e in (0, 1, 30, 58):
        if e < len(lengths):
            legacy.extend(mid_last(e))
    # extra first-shard coverage inside 0-58
    if 58 < len(lengths):
        legacy.append((58, int(lengths[58]) - 1))

    random_pairs: list[tuple[int, int]] = []
    n_shards = len(ranges)
    per = n_random // n_shards
    extra = n_random % n_shards
    for w, (a, b) in enumerate(ranges):
        k = per + (1 if w < extra else 0)
        for _ in range(k):
            e = int(rng.integers(a, b))
            t = int(rng.integers(0, int(lengths[e])))
            random_pairs.append((e, t))

    boundaries: list[tuple[int, int]] = []
    for i in range(len(ranges) - 1):
        e_last = ranges[i][1] - 1
        e_first = ranges[i + 1][0]
        boundaries.extend(mid_last(e_last))
        boundaries.extend(mid_last(e_first))

    align: list[tuple[int, int]] = []
    n_ep = int(len(lengths))
    for e in (0, n_ep // 2, n_ep - 1):
        align.extend(mid_last(e))
    for a, b in ranges:
        align.extend(mid_last(a))
        align.extend(mid_last(b - 1))

    return {
        "legacy_0_58": _unique(legacy),
        "random": _unique(random_pairs),
        "boundaries": _unique(boundaries),
        "alignment": _unique(align),
    }


def _unique(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def file_integrity(path: Path, images: np.ndarray, offsets: np.ndarray) -> dict[str, Any]:
    header = npy_header_info(path)
    n = int(images.shape[0])
    last = np.asarray(images[n - 1])
    mid = np.asarray(images[n // 2])
    first = np.asarray(images[0])
    far = [0, n // 7, n // 3, (2 * n) // 3, n - 1]
    readable = []
    for idx in far:
        fr = np.asarray(images[idx])
        readable.append(
            {
                "index": int(idx),
                "min": int(fr.min()),
                "max": int(fr.max()),
                "mean": float(fr.mean()),
                "sha256_16k": hashlib.sha256(fr.tobytes()[:16384]).hexdigest(),
            }
        )
    payload_ok = header["payload_bytes"] == header["payload_expected"]
    shape_ok = tuple(images.shape) == (EXPECTED_FRAMES, IMAGE_HW, IMAGE_HW, 3)
    dtype_ok = str(images.dtype) == "uint8"
    return {
        "header": header,
        "shape": list(images.shape),
        "dtype": str(images.dtype),
        "shape_ok": shape_ok,
        "dtype_ok": dtype_ok,
        "payload_ok": payload_ok,
        "first_minmax": [int(first.min()), int(first.max())],
        "mid_minmax": [int(mid.min()), int(mid.max())],
        "last_minmax": [int(last.min()), int(last.max())],
        "last_readable": bool(last.size == IMAGE_HW * IMAGE_HW * 3),
        "spot_reads": readable,
        "offsets_match_n": int(offsets[-1]) == n,
        "pass": shape_ok and dtype_ok and payload_ok and int(last.max()) > 0,
    }


def loader_smoke(
    data_path: Path,
    images_path: Path,
    offsets: np.ndarray,
    lengths: np.ndarray,
    ranges: list[tuple[int, int]],
    images: np.ndarray,
    *,
    batch_size: int,
    do_forward: bool,
) -> dict[str, Any]:
    from hwm_faithful.data.diverse_maze import DiverseMazeOfflineDataset, L1_N_STEPS
    from hwm_faithful.training.dataset import Level1WindowDataset, collate_level1

    ds = DiverseMazeOfflineDataset(
        data_path,
        images_path,
        n_steps=L1_N_STEPS,
        normalize=True,
        l1_only=True,
        images_memmap=images,
    )
    windows = []
    picks = [0]
    # last valid window of first episode
    picks.append(int(lengths[0]) - L1_N_STEPS)
    # middle dataset window
    picks.append(len(ds) // 2)
    picks.append(len(ds) - 1)
    for a, b in ranges:
        # first window of shard start episode
        g0 = int(offsets[a])
        # convert global start of episode to a window index via _locate inverse:
        # window idx 0 of episode e is cum_lengths[e-1]
        e = a
        widx = 0 if e == 0 else int(ds.cum_lengths[e - 1])
        picks.append(widx)
        e_last = b - 1
        widx_last = 0 if e_last == 0 else int(ds.cum_lengths[e_last - 1])
        picks.append(widx_last)

    seen: set[int] = set()
    checks = []
    for widx in picks:
        widx = int(np.clip(widx, 0, len(ds) - 1))
        if widx in seen:
            continue
        seen.add(widx)
        win = ds.get_level1_window(widx)
        e, s, g = win.episode_idx, win.start_idx, win.global_index
        expected_g = global_index(offsets, e, s)
        span_ok = s + L1_N_STEPS <= int(lengths[e])
        npy_slice = np.asarray(images[g : g + L1_N_STEPS])
        raw = win.images_raw.permute(0, 2, 3, 1).cpu().numpy()
        pixel_match = bool(np.array_equal(raw.astype(np.uint8), npy_slice))
        finite = bool(
            torch.isfinite(win.images).all()
            and torch.isfinite(win.proprio).all()
            and torch.isfinite(win.actions).all()
        )
        checks.append(
            {
                "window_idx": widx,
                "episode": e,
                "start_idx": s,
                "global_index": g,
                "expected_global": expected_g,
                "index_ok": g == expected_g,
                "no_cross_episode": span_ok,
                "images": list(win.images.shape),
                "proprio": list(win.proprio.shape),
                "actions": list(win.actions.shape),
                "pixel_match": pixel_match,
                "finite": finite,
            }
        )
        windows.append(win)

    # collate B windows
    b = min(batch_size, len(windows))
    items = [
        {
            "images": windows[i].images,
            "proprio": windows[i].proprio,
            "actions": windows[i].actions,
        }
        for i in range(b)
    ]
    batch = collate_level1(items)
    images_bt = batch["images"].transpose(0, 1)
    proprio_bt = batch["proprio"].transpose(0, 1)
    actions_bt = batch["actions"].transpose(0, 1)
    shapes = {
        "images_TB": list(images_bt.shape),
        "proprio_TB": list(proprio_bt.shape),
        "actions_TB": list(actions_bt.shape),
    }
    expected_shapes = {
        "images_TB": [15, b, 3, 98, 98],
        "proprio_TB": [15, b, 2],
        "actions_TB": [14, b, 2],
    }
    shape_ok = shapes == expected_shapes
    forward = None
    if do_forward:
        from hwm_faithful.losses.level1_objective import Level1Objective
        from hwm_faithful.models.level1_world_model import Level1WorldModel

        device = torch.device("cpu")
        model = Level1WorldModel().to(device).eval()
        objective = Level1Objective().to(device).eval()
        with torch.no_grad():
            encoded, rolled = model.encode_and_rollout(
                images_bt.to(device), proprio_bt.to(device), actions_bt.to(device)
            )
            out = objective(
                obs_gt=encoded.visual,
                obs_pred=rolled.obs_component,
                proprio_gt=encoded.proprio_map,
                proprio_pred=rolled.proprio_component,
                fused_gt=encoded.fused,
                actions=actions_bt.to(device),
            )
        forward = {
            "total": float(out.total),
            "vicreg_obs": float(out.vicreg_obs),
            "idm": float(out.idm),
            "prediction_proprio": float(out.prediction_proprio),
            "finite": bool(torch.isfinite(out.total)),
        }
    pass_loader = shape_ok and all(
        c["index_ok"] and c["no_cross_episode"] and c["pixel_match"] and c["finite"]
        for c in checks
    )
    return {
        "n_windows": len(ds),
        "checks": checks,
        "shapes": shapes,
        "expected_shapes": expected_shapes,
        "shape_ok": shape_ok,
        "forward": forward,
        "pass": pass_loader and (forward is None or bool(forward["finite"])),
    }


def probe_control(
    probe_data: Path,
    probe_images: Path,
    n_frames: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    splits = _load_pickle(probe_data)
    config = _load_pickle(probe_data.parent / "metadata.pt")
    maps = _load_pickle(probe_data.parent / "train_maps.pt")
    npy = np.load(probe_images, mmap_mode="r")
    lengths = np.array([len(s["observations"]) for s in splits], dtype=np.int64)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    pairs: list[tuple[int, int]] = []
    n_ep = min(len(splits), 10)
    for e in range(n_ep):
        L = int(lengths[e])
        pairs.extend([(e, 0), (e, L // 2), (e, L - 1)])
    while len(pairs) < n_frames:
        e = int(rng.integers(0, len(splits)))
        t = int(rng.integers(0, int(lengths[e])))
        pairs.append((e, t))
    pairs = _unique(pairs)[:n_frames]
    result = rerender_pairs(
        splits,
        npy,
        offsets,
        config,
        maps,
        pairs,
        png_roundtrip=False,
        drawer_mode="one",
    )
    result["probe_shape"] = list(npy.shape)
    result["probe_path"] = str(probe_images)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate 25-map images.npy (read-only)")
    p.add_argument("--data-path", required=True, type=Path)
    p.add_argument("--images-path", required=True, type=Path)
    p.add_argument("--probe-data-path", type=Path, default=None)
    p.add_argument("--probe-images-path", type=Path, default=None)
    p.add_argument("--num-rerender-samples", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=8)
    p.add_argument("--chunk-frames", type=int, default=4096)
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--skip-rerender", action="store_true")
    p.add_argument("--skip-scan", action="store_true")
    p.add_argument("--skip-loader", action="store_true")
    p.add_argument("--skip-forward", action="store_true")
    p.add_argument("--skip-probe", action="store_true")
    p.add_argument("--png-roundtrip", action="store_true")
    p.add_argument(
        "--drawer-mode",
        choices=("cache", "one", "fresh"),
        default="one",
        help="cache keeps all maps (can go stale); one/fresh recreate the live drawer",
    )
    p.add_argument("--loader-batch-size", type=int, default=4)
    p.add_argument("--job-id", default="13071575")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t_all = time.time()
    data_dir = args.data_path.parent if args.data_path.name == "data.p" else args.data_path
    pickle_path = data_dir / "data.p"
    images_path = args.images_path
    print(f"data={pickle_path}", flush=True)
    print(f"images={images_path}", flush=True)

    splits = _load_pickle(pickle_path)
    stats = episode_stats(splits)
    lengths = stats.pop("lengths")
    offsets = stats.pop("offsets")
    print(json.dumps({"episode_stats": stats}, indent=2), flush=True)

    ranges = shard_ranges(int(stats["n_episodes"]), args.n_shards)
    coverage = verify_shard_coverage(ranges, int(stats["n_episodes"]))
    # confirm against progress files if present
    progress = []
    for w, (a, b) in enumerate(ranges):
        pf = Path(str(images_path) + f".progress.w{w}.json")
        rec = {"worker": w, "expected": [a, b], "progress_file": pf.is_file()}
        if pf.is_file():
            rec["progress"] = json.loads(pf.read_text())
            sh = rec["progress"].get("shard")
            rec["matches_progress"] = sh == [a, b]
        progress.append(rec)
    legacy_pf = Path(str(images_path) + ".progress.json")
    legacy = json.loads(legacy_pf.read_text()) if legacy_pf.is_file() else None
    coverage["progress"] = progress
    coverage["legacy_progress"] = legacy
    coverage["worker0_resumed_after_episode"] = (
        int(legacy["last_completed_episode"]) if legacy else None
    )
    print(json.dumps({"shard_coverage": {k: coverage[k] for k in coverage if k != "progress"}}, indent=2), flush=True)

    images = np.load(images_path, mmap_mode="r")
    integrity = file_integrity(images_path, images, offsets)
    print(json.dumps({"file_integrity": {k: integrity[k] for k in integrity if k != "header"}}, indent=2), flush=True)

    scan = None
    if not args.skip_scan:
        scan = scan_unwritten(images, args.chunk_frames)
        print(
            json.dumps(
                {k: scan[k] for k in scan if "head" not in k},
                indent=2,
            ),
            flush=True,
        )

    rng = np.random.default_rng(args.seed)
    samples = build_sample_sets(lengths, ranges, rng, args.num_rerender_samples)

    rerender = {}
    if not args.skip_rerender:
        config = _load_pickle(data_dir / "metadata.pt")
        maps = _load_pickle(data_dir / "train_maps.pt")
        for name, pairs in samples.items():
            print(f"=== rerender set {name} n={len(pairs)} ===", flush=True)
            rerender[name] = rerender_pairs(
                splits,
                images,
                offsets,
                config,
                maps,
                pairs,
                png_roundtrip=bool(args.png_roundtrip),
                drawer_mode=args.drawer_mode,
            )
            rerender[name]["pairs"] = [{"episode": e, "timestep": t} for e, t in pairs]
    else:
        print("skip rerender", flush=True)

    probe = None
    if not args.skip_probe and args.probe_data_path and args.probe_images_path:
        print("=== probe control parity ===", flush=True)
        probe = probe_control(
            args.probe_data_path, args.probe_images_path, 20, rng
        )

    loader = None
    if not args.skip_loader:
        print("=== loader smoke ===", flush=True)
        loader = loader_smoke(
            pickle_path,
            images_path,
            offsets,
            lengths,
            ranges,
            images,
            batch_size=args.loader_batch_size,
            do_forward=not args.skip_forward,
        )

    def _pass_rerender(name: str) -> bool:
        return bool(rerender.get(name, {}).get("pass", False)) if rerender else False

    approved = (
        bool(stats["matches_expected_frames"])
        and bool(integrity["pass"])
        and bool(coverage["covers_all_once"])
        and (scan is None or bool(scan["pass_zero_unwritten"]))
        and (args.skip_rerender or (_pass_rerender("random") and _pass_rerender("legacy_0_58") and _pass_rerender("boundaries")))
        and (loader is None or bool(loader["pass"]))
        and (probe is None or bool(probe.get("pass", False)))
    )
    verdict = "APPROVED FOR M9 TRAINING" if approved else "FAILED / NEEDS INVESTIGATION"

    report = {
        "job_id": args.job_id,
        "verdict": verdict,
        "approved": approved,
        "episode_stats": stats,
        "shard_coverage": coverage,
        "file_integrity": integrity,
        "unwritten_scan": scan,
        "samples": {k: len(v) for k, v in samples.items()},
        "rerender": rerender,
        "probe_control": probe,
        "loader_smoke": loader,
        "png_roundtrip": bool(args.png_roundtrip),
        "seed": args.seed,
        "elapsed_s": time.time() - t_all,
        "images_npy_unchanged": True,
        "training_launched": False,
    }
    text = json.dumps(report, indent=2, default=str)
    print(text, flush=True)
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(text + "\n")
        print(f"wrote {args.report_json}", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    return 0 if approved else 2


if __name__ == "__main__":
    raise SystemExit(main())
