#!/bin/bash
# Full faithful L1 on a node-local copy of 25-map images/data.
# Scientific config unchanged: B=128 FP32 Adam cosine 4 passes seed 246 no AMP no compile.
# Checkpoints/logs stay on persistent scratch. $TMPDIR is disposable input only.
# Does NOT train Level 2. Do not modify source images.npy / data.p.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
# Winner: L40S + 4 CPUs + 3 workers + node-local /tmp. Do not add gpu-v100
# here; PACE unions partitions and will remap a 4-CPU job onto V100.
#SBATCH -p gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -J hwm-faithful-l1-rngfix
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-rngfix-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-rngfix-%j.err

set -euo pipefail

echo "START faithful L1 full $(date) host=$(hostname) job=${SLURM_JOB_ID:-none} part=${SLURM_JOB_PARTITION:-}"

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
# New dir: do NOT resume collapsed 13156658 weights in checkpoints/hwm_faithful/l1.
OUT="$REPO/checkpoints/hwm_faithful/l1_rngfix"
COLLAPSED="$REPO/checkpoints/hwm_faithful/l1"
WORKERS="${HWM_NUM_WORKERS:-3}"
PREFETCH="${HWM_PREFETCH:-4}"

export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$REPO/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

if [[ "$OUT" == "$COLLAPSED" ]]; then
  echo "BLOCKER: refusing collapsed L1 checkpoint directory $COLLAPSED" >&2
  exit 4
fi

mkdir -p "$OUT" "$REPO/logs"
echo "date:      $(date)"
echo "hostname:  $(hostname)"
echo "cpus=${SLURM_CPUS_PER_TASK:-} workers=$WORKERS prefetch=$PREFETCH"
echo "OUT=$OUT"
echo "STAGE will be node-local; collapsed dir $COLLAPSED is not used"
echo "TMPDIR=${TMPDIR:-unset}"
nvidia-smi || true
df -hT "${TMPDIR:-/tmp}" || true

test -x "$PY"
test -f "$SRC/data.p"
test -f "$SRC/images.npy"
stat -c 'SRC images.npy size=%s mtime=%y' "$SRC/images.npy"
stat -c 'SRC data.p size=%s mtime=%y' "$SRC/data.p"

NEED=140000000000
STAGE=""
for d in "${TMPDIR:-}" "${SLURM_TMPDIR:-}" /tmp /dev/shm; do
  [[ -z "$d" || ! -d "$d" ]] && continue
  FREE=$(df -B1 "$d" | awk 'NR==2{print $4}')
  if [[ "${FREE:-0}" -ge "$NEED" ]] && touch "$d/.hwm_w_$$" 2>/dev/null; then
    rm -f "$d/.hwm_w_$$"
    STAGE="$d/maze2d_large_diverse_25maps"
    break
  fi
done
if [[ -z "$STAGE" ]]; then
  echo "BLOCKER: no node-local filesystem with >=140GB free. Refusing NFS-backed full run." >&2
  df -hT || true
  exit 3
fi
echo "STAGE=$STAGE"
mkdir -p "$STAGE"
COPY_T0=$(date +%s)
cp -f "$SRC/data.p" "$STAGE/data.p"
cp -f "$SRC/images.npy" "$STAGE/images.npy"
echo "copy_sec=$(( $(date +%s) - COPY_T0 ))"

"$PY" "$REPO/scripts/verify_local_25maps.py" \
  --source-images "$SRC/images.npy" \
  --local-images "$STAGE/images.npy" \
  --source-data "$SRC/data.p" \
  --local-data "$STAGE/data.p" \
  --report-json "$OUT/local_copy_validate.json"

cd "$REPO"
"$PY" -m hwm_faithful.training.cli --mode describe-images --images-path "$STAGE/images.npy"

echo "PREFLIGHT seed-246 init + config parity $(date)"
"$PY" "$REPO/scripts/preflight_l1_rngfix.py" --output-dir "$OUT"

"$PY" -m hwm_faithful.training.cli --mode train \
  --data-path "$STAGE/data.p" \
  --images-path "$STAGE/images.npy" \
  --output-dir "$OUT" \
  --device cuda \
  --require-25maps \
  --num-workers "$WORKERS" \
  --prefetch-factor "$PREFETCH" \
  --save-every-n-steps 2000

stat -c 'AFTER SRC images.npy size=%s mtime=%y' "$SRC/images.npy"
stat -c 'AFTER SRC data.p size=%s mtime=%y' "$SRC/data.p"
echo "DONE faithful L1 full $(date) host=$(hostname)"
