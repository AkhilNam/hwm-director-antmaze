#!/bin/bash
# Confirmation rerender only: one live drawer (no multi-map cache).
# Skips the 130GB scan. Does NOT train. Does NOT write images.npy.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
#SBATCH -p gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -J hwm-25maps-rerender
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-25maps-rerender-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-25maps-rerender-%j.err

set -euo pipefail
echo "START one-drawer rerender $(date) host=$(hostname) job=${SLURM_JOB_ID:-none}"

export MUJOCO_GL=egl
export D4RL_SUPPRESS_IMPORT_ERROR=1
export MUJOCO_PY_MUJOCO_PATH="${HOME}/.mujoco/mujoco210"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${HOME}/.mujoco/mujoco210/bin:/usr/lib/nvidia"
export PYTHONUNBUFFERED=1

UNIFIED=/storage/scratch1/2/anampally3/hwm-director-antmaze
ORIG=/storage/scratch1/2/anampally3/hwm-original-repro
PY=/storage/scratch1/2/anampally3/envs/hwm-repro/bin/python
DATA="$ORIG/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps"
PROBE="$ORIG/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_probe"
SCRIPT="$UNIFIED/scripts/validate_hwm_25maps_render.py"
REPORT="$UNIFIED/artifacts/hwm_faithful_25maps_rerender_one_drawer.json"

export PATH="$(dirname "$PY"):$PATH"
export PYTHONPATH="${UNIFIED}/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

nvidia-smi -L || true
"$PY" "$SCRIPT" \
  --data-path "$DATA/data.p" \
  --images-path "$DATA/images.npy" \
  --probe-data-path "$PROBE/data.p" \
  --probe-images-path "$PROBE/images.npy" \
  --num-rerender-samples 100 \
  --seed 0 \
  --drawer-mode one \
  --skip-scan \
  --skip-loader \
  --job-id 13071575 \
  --report-json "$REPORT"

echo "DONE one-drawer rerender $(date)"
