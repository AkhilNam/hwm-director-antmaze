#!/bin/bash
# Short wall-clock bench on node-local 25-map copy. Scientific config unchanged.
# Override partition/CPUs/workers at submit time.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
# Partition is set at submit time so L40S/V100/A100 jobs do not merge.
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -J hwm-l1-local-bench
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-local-bench-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-local-bench-%j.err

set -euo pipefail

REPO=/storage/scratch1/2/anampally3/hwm-director-antmaze
ORIG=/storage/scratch1/2/anampally3/hwm-original-repro
ENV=/storage/scratch1/2/anampally3/envs/hwm-repro
PY="$ENV/bin/python"
SRC="$ORIG/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps"
WORKERS="${HWM_BENCH_WORKERS:-8}"
PREFETCH="${HWM_BENCH_PREFETCH:-4}"
MAX_STEPS="${HWM_BENCH_STEPS:-250}"
OUT="$REPO/checkpoints/hwm_faithful/l1_local_bench_${SLURM_JOB_ID}"

export MUJOCO_GL=egl
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$REPO/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

echo "START local bench $(date) host=$(hostname) job=${SLURM_JOB_ID} part=${SLURM_JOB_PARTITION:-}"
echo "cpus=${SLURM_CPUS_PER_TASK:-} workers=$WORKERS prefetch=$PREFETCH steps=$MAX_STEPS"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "TMPDIR=${TMPDIR:-unset}"
df -hT "${TMPDIR:-/tmp}" || true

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
  echo "BLOCKER: no node-local dir with >=140GB free" >&2
  df -hT || true
  exit 3
fi
echo "STAGE=$STAGE"
mkdir -p "$STAGE" "$OUT"

echo "=== copy ==="
COPY_T0=$(date +%s)
cp -f "$SRC/data.p" "$STAGE/data.p"
cp -f "$SRC/images.npy" "$STAGE/images.npy"
COPY_T1=$(date +%s)
COPY_S=$((COPY_T1-COPY_T0))
echo "copy_sec=$COPY_S"
stat -c 'SRC images %s %y' "$SRC/images.npy"
stat -c 'DST images %s %y' "$STAGE/images.npy"

echo "=== verify ==="
"$PY" "$REPO/scripts/verify_local_25maps.py" \
  --source-images "$SRC/images.npy" \
  --local-images "$STAGE/images.npy" \
  --source-data "$SRC/data.p" \
  --local-data "$STAGE/data.p" \
  --report-json "$OUT/local_copy_validate.json"

echo "=== train $MAX_STEPS steps ==="
TRAIN_T0=$(date +%s)
"$PY" -m hwm_faithful.training.cli --mode smoke \
  --data-path "$STAGE/data.p" \
  --images-path "$STAGE/images.npy" \
  --output-dir "$OUT" \
  --device cuda \
  --require-25maps \
  --no-resume \
  --batch-size 128 \
  --num-workers "$WORKERS" \
  --prefetch-factor "$PREFETCH" \
  --max-steps "$MAX_STEPS"
TRAIN_T1=$(date +%s)
TRAIN_S=$((TRAIN_T1-TRAIN_T0))
echo "train_wall_sec=$TRAIN_S"

"$PY" - <<PY
import json, os
from pathlib import Path
out = Path("$OUT")
rows = [json.loads(l) for l in (out/"metrics.jsonl").read_text().splitlines() if l.strip()]
# skip step 0 startup
steady = [r for r in rows if r.get("step", 0) >= 20]
data = [float(r.get("data_time") or 0) for r in steady]
comp = [float(r.get("train_time") or 0) for r in steady]
n = max(int("$MAX_STEPS"), 1)
wall = float("$TRAIN_S")
report = {
    "job": os.environ.get("SLURM_JOB_ID"),
    "hostname": os.uname().nodename,
    "partition": os.environ.get("SLURM_JOB_PARTITION"),
    "gpu": os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read().strip(),
    "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
    "num_workers": int("$WORKERS"),
    "prefetch_factor": int("$PREFETCH"),
    "max_steps": n,
    "stage": "$STAGE",
    "copy_sec": int("$COPY_S"),
    "train_wall_sec": wall,
    "wall_sec_per_step": wall / n,
    "n_logged_steady": len(steady),
    "compute_sec_per_step_mean": (sum(comp)/len(comp)) if comp else None,
    "data_time_mean": (sum(data)/len(data)) if data else None,
    "data_time_max": max(data) if data else None,
    "n_data_stalls_gt_2s": sum(1 for x in data if x > 2),
    "last_loss": rows[-1]["loss"] if rows else None,
    "last_finite": bool(rows and rows[-1]["loss"] == rows[-1]["loss"]),
    "gpu_mem_reserved_mb": rows[-1].get("gpu_mem_reserved_mb") if rows else None,
}
(out/"bench_summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2), flush=True)
PY

nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used --format=csv
echo "DONE local bench $(date)"
