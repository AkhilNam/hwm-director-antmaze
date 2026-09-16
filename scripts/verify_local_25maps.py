#!/usr/bin/env python3
"""Compare node-local 25-map copy to the persistent source. Read-only on source."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXPECTED = (4_540_859, 98, 98, 3)
RNG_INDICES = (0, 2_270_429, 4_540_858, 101, 44959, 1_000_000, 3_000_000)


def _load(path: Path) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    if tuple(arr.shape) != EXPECTED:
        raise SystemExit(f"{path}: shape {arr.shape} != {EXPECTED}")
    if arr.dtype != np.uint8:
        raise SystemExit(f"{path}: dtype {arr.dtype} != uint8")
    return arr


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source-images", required=True)
    p.add_argument("--local-images", required=True)
    p.add_argument("--source-data", required=True)
    p.add_argument("--local-data", required=True)
    p.add_argument("--report-json", default=None)
    args = p.parse_args()
    src_img = Path(args.source_images)
    loc_img = Path(args.local_images)
    src_d = Path(args.source_data)
    loc_d = Path(args.local_data)
    if not loc_d.is_file() or loc_d.stat().st_size != src_d.stat().st_size:
        raise SystemExit(
            f"data.p size mismatch local={loc_d.stat().st_size if loc_d.is_file() else None} "
            f"source={src_d.stat().st_size}"
        )
    a = _load(src_img)
    b = _load(loc_img)
    checked = []
    for i in RNG_INDICES:
        eq = bool(np.array_equal(a[i], b[i]))
        checked.append({"index": int(i), "equal": eq})
        if not eq:
            raise SystemExit(f"frame {i} mismatch")
    report = {
        "ok": True,
        "shape": list(EXPECTED),
        "dtype": "uint8",
        "n_frames_checked": len(checked),
        "frames": checked,
        "data_p_bytes": loc_d.stat().st_size,
        "local_images": str(loc_img),
        "source_images": str(src_img),
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
