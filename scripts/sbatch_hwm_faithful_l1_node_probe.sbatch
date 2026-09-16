#!/bin/bash
# Probe node-local disk / GPU / CPU. No training. Does not touch images.npy.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
#SBATCH -p gpu-v100
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 00:10:00
#SBATCH -J hwm-l1-probe
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-probe-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-probe-%j.err

set -euo pipefail
REPO=/storage/scratch1/2/anampally3/hwm-director-antmaze
SRC=/storage/scratch1/2/anampally3/hwm-original-repro/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps
NEED=140000000000

echo "=== NODE PROBE $(date) job=${SLURM_JOB_ID:-none} ==="
echo "hostname=$(hostname)"
echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-}"
echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "TMPDIR=${TMPDIR:-unset}"
echo "SLURM_TMPDIR=${SLURM_TMPDIR:-unset}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv || true

echo "=== mounts / candidates ==="
for d in "${TMPDIR:-}" "${SLURM_TMPDIR:-}" /tmp /dev/shm /scratch /localscratch /mnt/local; do
  [[ -z "$d" ]] && continue
  if [[ -d "$d" ]]; then
    echo "---- $d ----"
    df -hT "$d" || true
    df -B1 "$d" | tail -1 || true
    touch "$d/.hwm_probe_$$" 2>/dev/null && rm -f "$d/.hwm_probe_$$" && echo "writable=yes" || echo "writable=no"
  fi
done

python3 - <<PY
import os, json, shutil
from pathlib import Path
need = 140_000_000_000
src = Path("$SRC")
cands = []
for raw in [os.environ.get("TMPDIR"), os.environ.get("SLURM_TMPDIR"), "/tmp", "/dev/shm", "/scratch", "/localscratch"]:
    if not raw:
        continue
    p = Path(raw)
    if not p.is_dir():
        continue
    try:
        usage = shutil.disk_usage(p)
    except OSError as e:
        cands.append({"path": raw, "error": str(e)})
        continue
    writable = os.access(p, os.W_OK)
    cands.append({
        "path": raw,
        "total": usage.total,
        "free": usage.free,
        "free_gb": round(usage.free / 1e9, 1),
        "writable": writable,
        "enough_for_131gb": bool(writable and usage.free >= need),
    })
# pick best writable with enough space
ok = [c for c in cands if c.get("enough_for_131gb")]
ok.sort(key=lambda c: c["free"], reverse=True)
report = {
    "hostname": os.uname().nodename,
    "partition": os.environ.get("SLURM_JOB_PARTITION"),
    "job": os.environ.get("SLURM_JOB_ID"),
    "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
    "tmpdir": os.environ.get("TMPDIR"),
    "source_images_bytes": (src / "images.npy").stat().st_size if (src / "images.npy").is_file() else None,
    "source_data_bytes": (src / "data.p").stat().st_size if (src / "data.p").is_file() else None,
    "candidates": cands,
    "chosen_local": ok[0]["path"] if ok else None,
}
out = Path("$REPO/checkpoints/hwm_faithful/l1") / f"node_probe_{os.environ.get('SLURM_JOB_ID','na')}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
PY
echo "DONE probe $(date)"
