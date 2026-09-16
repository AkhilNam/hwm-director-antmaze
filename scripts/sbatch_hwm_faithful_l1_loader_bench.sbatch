#!/bin/bash
# DataLoader worker benchmark on the fastest available big GPU.
# Scientific config unchanged. Does not write images.npy.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
#SBATCH -p gpu-l40s,gpu-a100
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 0:45:00
#SBATCH -J hwm-l1-loader-bench
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-loader-bench-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-loader-bench-%j.err

set -euo pipefail
echo "START loader bench $(date) host=$(hostname) job=${SLURM_JOB_ID:-none} part=${SLURM_JOB_PARTITION:-}"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO=/storage/scratch1/2/anampally3/hwm-director-antmaze
ORIG=/storage/scratch1/2/anampally3/hwm-original-repro
PY=/storage/scratch1/2/anampally3/envs/hwm-repro/bin/python
DATA="$ORIG/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps/data.p"
IMAGES="$ORIG/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps/images.npy"
OUT="$REPO/checkpoints/hwm_faithful/l1_full_smoke"

export PATH="$(dirname "$PY"):$PATH"
export PYTHONPATH="$REPO/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

mkdir -p "$OUT"
nvidia-smi -L || true
echo "partition=${SLURM_JOB_PARTITION:-} gres=${SLURM_JOB_GRES:-}"

"$PY" "$REPO/scripts/benchmark_l1_dataloader.py" \
  --data-path "$DATA" \
  --images-path "$IMAGES" \
  --report-json "$OUT/loader_bench.json" \
  --train-steps 20

echo "DONE loader bench $(date)"
