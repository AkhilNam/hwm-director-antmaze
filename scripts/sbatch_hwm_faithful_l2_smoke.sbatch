#!/bin/bash
# Faithful L2 A100 smoke + resume on node-local 25-map data.
# Does NOT fall back to V100/L40S. Stops before training if GPU is not A100.
# Does NOT train/unfreeze L1. Does NOT modify images.npy / data.p.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 4:00:00
#SBATCH -J hwm-faithful-l2-smoke
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l2-smoke-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l2-smoke-%j.err

set -euo pipefail

echo "START faithful L2 A100 smoke $(date) host=$(hostname) job=${SLURM_JOB_ID:-none} part=${SLURM_JOB_PARTITION:-}"

export MUJOCO_GL=egl
export D4RL_SUPPRESS_IMPORT_ERROR=1
export MUJOCO_PY_MUJOCO_PATH="${HOME}/.mujoco/mujoco210"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${HOME}/.mujoco/mujoco210/bin:/usr/lib/nvidia"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

REPO=/storage/scratch1/2/anampally3/hwm-director-antmaze
ORIG=/storage/scratch1/2/anampally3/hwm-original-repro
ENV=/storage/scratch1/2/anampally3/envs/hwm-repro
PY="$ENV/bin/python"
SRC="$ORIG/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps"
L1="$REPO/checkpoints/hwm_faithful/l1_rngfix/latest.pt"
OUT="$REPO/checkpoints/hwm_faithful/l2_smoke"
WORKERS="${HWM_NUM_WORKERS:-12}"
PREFETCH="${HWM_PREFETCH:-6}"
SMOKE_STEPS="${HWM_L2_SMOKE_STEPS:-400}"
RESUME_STEPS="${HWM_L2_RESUME_STEPS:-20}"

export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$REPO/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

mkdir -p "$OUT" "$REPO/logs"

echo "hostname:            $(hostname)"
echo "partition:           ${SLURM_JOB_PARTITION:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "CPU count:           ${SLURM_CPUS_PER_TASK:-$(nproc)}"
echo "memory request:      ${SLURM_MEM_PER_NODE:-unset}"
echo "TMPDIR:              ${TMPDIR:-unset}"
echo "df -h TMPDIR:"
df -h "${TMPDIR:-/tmp}" || true
echo "free -h:"
free -h || true
nvidia-smi || true
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -d '\r')
echo "GPU_NAME=$GPU_NAME"
if ! echo "$GPU_NAME" | grep -qi 'A100'; then
  echo "BLOCKER: requested A100 on gpu-a100 but allocated '$GPU_NAME'." >&2
  echo "PACE remapped this job. Stopping BEFORE L2 training. No V100/L40S fallback." >&2
  exit 6
fi

test -x "$PY"
test -f "$SRC/data.p"
test -f "$SRC/images.npy"
test -f "$L1"
stat -c 'SRC images.npy size=%s mtime=%y' "$SRC/images.npy"
stat -c 'SRC data.p size=%s mtime=%y' "$SRC/data.p"
stat -c 'L1 latest.pt size=%s mtime=%y' "$L1"

NEED=140000000000
STAGE=""
for d in "${TMPDIR:-}" "${SLURM_TMPDIR:-}" /tmp /dev/shm; do
  [[ -z "$d" || ! -d "$d" ]] && continue
  FREE=$(df -B1 "$d" | awk 'NR==2{print $4}')
  echo "candidate $d free_bytes=$FREE"
  if [[ "${FREE:-0}" -ge "$NEED" ]] && touch "$d/.hwm_w_$$" 2>/dev/null; then
    rm -f "$d/.hwm_w_$$"
    STAGE="$d/maze2d_large_diverse_25maps"
    break
  fi
done
if [[ -z "$STAGE" ]]; then
  echo "BLOCKER: no node-local filesystem with >=140GB free. Refusing NFS-backed L2 smoke." >&2
  df -hT || true
  exit 3
fi
echo "STAGE=$STAGE"
mkdir -p "$STAGE"
COPY_T0=$(date +%s)
cp -f "$SRC/data.p" "$STAGE/data.p"
cp -f "$SRC/images.npy" "$STAGE/images.npy"
COPY_SEC=$(( $(date +%s) - COPY_T0 ))
echo "copy_sec=$COPY_SEC"
echo "$COPY_SEC" > "$OUT/copy_sec.txt"

"$PY" "$REPO/scripts/verify_local_25maps.py" \
  --source-images "$SRC/images.npy" \
  --local-images "$STAGE/images.npy" \
  --source-data "$SRC/data.p" \
  --local-data "$STAGE/data.p" \
  --report-json "$OUT/local_copy_validate.json"

cd "$REPO"
"$PY" -m hwm_faithful.training.l2_cli --mode describe-images --images-path "$STAGE/images.npy"

echo "PREFLIGHT L2 $(date)"
"$PY" "$REPO/scripts/preflight_l2.py" --output-dir "$OUT"

nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,nounits -l 5 \
  > "$OUT/nvidia_smi_loop.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

echo "=== L2 smoke $SMOKE_STEPS steps ==="
"$PY" -m hwm_faithful.training.l2_cli --mode smoke \
  --data-path "$STAGE/data.p" \
  --images-path "$STAGE/images.npy" \
  --l1-checkpoint "$L1" \
  --output-dir "$OUT" \
  --device cuda \
  --require-25maps \
  --no-resume \
  --num-workers "$WORKERS" \
  --prefetch-factor "$PREFETCH" \
  --max-steps "$SMOKE_STEPS" \
  --save-every-n-steps 200 \
  --log-every 10

echo "=== L2 resume $RESUME_STEPS steps ==="
"$PY" -m hwm_faithful.training.l2_cli --mode smoke \
  --data-path "$STAGE/data.p" \
  --images-path "$STAGE/images.npy" \
  --l1-checkpoint "$L1" \
  --output-dir "$OUT" \
  --device cuda \
  --require-25maps \
  --num-workers "$WORKERS" \
  --prefetch-factor "$PREFETCH" \
  --max-steps "$RESUME_STEPS" \
  --save-every-n-steps 200 \
  --log-every 1

kill "$SMI_PID" 2>/dev/null || true
wait "$SMI_PID" 2>/dev/null || true

"$PY" "$REPO/scripts/check_l2_smoke_health.py" \
  --output-dir "$OUT" \
  --copy-sec "$COPY_SEC" \
  --resume-ok \
  --report-json "$OUT/smoke_health.json"

stat -c 'AFTER SRC images.npy size=%s mtime=%y' "$SRC/images.npy"
stat -c 'AFTER SRC data.p size=%s mtime=%y' "$SRC/data.p"
stat -c 'AFTER L1 latest.pt size=%s mtime=%y' "$L1"
echo "DONE faithful L2 A100 smoke $(date) host=$(hostname) gpu=$GPU_NAME"
