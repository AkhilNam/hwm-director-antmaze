#!/bin/bash
# Paired original-vs-ours L1 local-control eval. Does not train.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
#SBATCH -p gpu-v100
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -J hwm-l1-local
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-local-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-local-%j.err

set -euo pipefail
export MUJOCO_GL=egl
export D4RL_SUPPRESS_IMPORT_ERROR=1
export MUJOCO_PY_MUJOCO_PATH="${HOME}/.mujoco/mujoco210"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${HOME}/.mujoco/mujoco210/bin:/usr/lib/nvidia"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

REPO=/storage/scratch1/2/anampally3/hwm-director-antmaze
ORIG=/storage/scratch1/2/anampally3/hwm-original-repro
ENV=/storage/scratch1/2/anampally3/envs/hwm-repro
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$REPO/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

echo "START L1 local-control $(date) host=$(hostname) job=${SLURM_JOB_ID:-}"
nvidia-smi --query-gpu=name --format=csv,noheader || true
cd "$REPO"
"$ENV/bin/python" "$REPO/scripts/eval_hwm_faithful_l1_local_control.py"
echo "DONE L1 local-control $(date)"
