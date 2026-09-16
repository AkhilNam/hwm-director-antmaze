#!/bin/bash
# Validate corrected L1 retrain 13207553 vs released original.
# Does not train. Does not start L2. Does not overwrite broken-run artifacts.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
#SBATCH -p gpu-v100
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -J hwm-l1-rngfix-eval
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-rngfix-eval-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-rngfix-eval-%j.err

set -euo pipefail
export MUJOCO_GL=egl
export D4RL_SUPPRESS_IMPORT_ERROR=1
export MUJOCO_PY_MUJOCO_PATH="${HOME}/.mujoco/mujoco210"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${HOME}/.mujoco/mujoco210/bin:/usr/lib/nvidia"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

REPO=/storage/scratch1/2/anampally3/hwm-director-antmaze
ORIG=/storage/scratch1/2/anampally3/hwm-original-repro
ENV=/storage/scratch1/2/anampally3/envs/hwm-repro
CKPT="$REPO/checkpoints/hwm_faithful/l1_rngfix/latest.pt"
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$REPO/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

echo "START rngfix eval $(date) host=$(hostname) job=${SLURM_JOB_ID:-}"
nvidia-smi --query-gpu=name --format=csv,noheader || true
test -f "$CKPT"
cd "$REPO"

echo "=== offline visual dynamics + checkpoint inspect ==="
"$ENV/bin/python" "$REPO/scripts/eval_hwm_faithful_l1_m9.py" \
  --checkpoint "$CKPT" \
  --art "$REPO/artifacts/hwm_faithful/l1_eval_rngfix" \
  --device cuda \
  --skip-planner

echo "=== paired local-control (128 trials, pinned protocol) ==="
"$ENV/bin/python" "$REPO/scripts/eval_hwm_faithful_l1_local_control.py" \
  --ours-ckpt "$CKPT" \
  --art "$REPO/artifacts/hwm_faithful/l1_local_control_rngfix"

echo "=== 16-trial latent diag (same selected trials as 13200647) ==="
"$ENV/bin/python" "$REPO/scripts/eval_hwm_faithful_l1_latent_diag.py" \
  --ours-ckpt "$CKPT" \
  --art "$REPO/artifacts/hwm_faithful/l1_latent_diag_rngfix" \
  --local-art "$REPO/artifacts/hwm_faithful/l1_local_control"

echo "DONE rngfix eval $(date)"
