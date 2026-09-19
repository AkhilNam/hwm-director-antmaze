#!/bin/bash
# Official medium hierarchy on pinned stored starts. No MPPI retune. No retrain.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 10:00:00
#SBATCH -J hwm-faithful-med-pin
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-med-pin-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-med-pin-%j.err

set -euo pipefail
echo "START pinned medium eval $(date) host=$(hostname) job=${SLURM_JOB_ID:-none} part=${SLURM_JOB_PARTITION:-}"

export MUJOCO_GL=egl
export D4RL_SUPPRESS_IMPORT_ERROR=1
export MUJOCO_PY_MUJOCO_PATH="${HOME}/.mujoco/mujoco210"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${HOME}/.mujoco/mujoco210/bin:/usr/lib/nvidia"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO=/storage/scratch1/2/anampally3/hwm-director-antmaze
ORIG=/storage/scratch1/2/anampally3/hwm-original-repro
ENV=/storage/scratch1/2/anampally3/envs/hwm-repro
PY="$ENV/bin/python"
ART="$REPO/artifacts/hwm_faithful/l2_eval_pinned"

export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$REPO/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

mkdir -p "$ART" "$REPO/logs"
nvidia-smi || true
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -d '\r')
echo "GPU_NAME=$GPU_NAME"
if ! echo "$GPU_NAME" | grep -qi 'A100'; then
  echo "BLOCKER: eval requested A100, got '$GPU_NAME'" >&2
  exit 6
fi

cd "$REPO"
"$PY" -m pytest tests/test_hwm_faithful_eval_start_pin.py -q --tb=short
"$PY" "$REPO/scripts/eval_hwm_faithful_l2_m10.py" \
  --mode hierarchy --difficulty medium --n-envs 40 --device cuda --output-dir "$ART"

echo "DONE pinned medium eval $(date) host=$(hostname) gpu=$GPU_NAME"
