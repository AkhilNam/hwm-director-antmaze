#!/bin/bash
# 25-map GPU smoke + resume. Does NOT launch Level 2.
# Does NOT write images.npy / data.p.
#
#SBATCH -A gts-awu36-paid
#SBATCH -q inferno
#SBATCH -p gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 3:00:00
#SBATCH -J hwm-l1-full-smoke
#SBATCH -o /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-full-smoke-%j.out
#SBATCH -e /storage/scratch1/2/anampally3/hwm-director-antmaze/logs/hwm-faithful-l1-full-smoke-%j.err

set -euo pipefail
echo "START 25-map L1 smoke $(date) host=$(hostname) job=${SLURM_JOB_ID:-none}"

export MUJOCO_GL=egl
export D4RL_SUPPRESS_IMPORT_ERROR=1
export MUJOCO_PY_MUJOCO_PATH="${HOME}/.mujoco/mujoco210"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${HOME}/.mujoco/mujoco210/bin:/usr/lib/nvidia"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO=/storage/scratch1/2/anampally3/hwm-director-antmaze
ORIG=/storage/scratch1/2/anampally3/hwm-original-repro
ENV=/storage/scratch1/2/anampally3/envs/hwm-repro
PY="$ENV/bin/python"
DATA="$ORIG/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps/data.p"
IMAGES="$ORIG/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps/images.npy"
OUT="$REPO/checkpoints/hwm_faithful/l1_full_smoke"

export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$REPO/src:${ORIG}:${PYTHONPATH:-}"
export HWM_ORIGINAL_ROOT="$ORIG"

mkdir -p "$OUT" "$REPO/logs"
cd "$REPO"

echo "date:     $(date)"
echo "hostname: $(hostname)"
nvidia-smi || true
test -f "$DATA"
test -f "$IMAGES"
stat -c 'images.npy size=%s mtime=%y' "$IMAGES"
stat -c 'data.p size=%s mtime=%y' "$DATA"

echo "=== original IDM optimizer runtime test ==="
"$PY" "$REPO/scripts/verify_original_idm_optimizer.py" \
  --original-root "$ORIG" \
  --report-json "$OUT/original_idm_optimizer.json"

echo "=== config parity dump ==="
"$PY" - <<'PY'
from hwm_faithful.training.config import Level1TrainConfig, YAML_BASE_LR, ADAM_WEIGHT_DECAY, LR_BATCH_REF
from hwm_faithful.losses.coefficients import (
    VICREG_SIM_COEFF, VICREG_STD_COEFF, VICREG_COV_COEFF, VICREG_STD_COEFF_T,
    IDM_COEFF, PRED_PROPRIO_COEFF,
)
from hwm_faithful.data.normalizer import STATE_MEAN, STATE_STD, ACTION_MEAN, ACTION_STD, PROPRIO_VEL_MEAN, PROPRIO_VEL_STD
c = Level1TrainConfig()
rows = [
    ("encoder", "menet6/d4rl_a 3x98x98 -> [B,16,43,43]", c.encoder_arch+"/"+c.encoder_subclass),
    ("proprio", "vel 2D late id_expand fuse h=[B,18,43,43]", c.late_proprio_arch+" fuse="+str(c.late_proprio_fuse)),
    ("f_L", "conv2/d4rl_b_p residual 20->18", c.predictor_arch+"/"+c.predictor_subclass+" residual="+str(c.predictor_residual)),
    ("n_steps", 15, c.n_steps),
    ("objectives", "VICRegObs IDM PredictionProprio", " ".join(c.objectives)),
    ("vicreg_sim", 1, VICREG_SIM_COEFF),
    ("vicreg_std", 29.409481669124336, VICREG_STD_COEFF),
    ("vicreg_cov", 17.8664279184067, VICREG_COV_COEFF),
    ("vicreg_std_t", 2.9199, VICREG_STD_COEFF_T),
    ("idm_coeff", 4.810550706458433, IDM_COEFF),
    ("pred_proprio", 2.416154262252218, PRED_PROPRIO_COEFF),
    ("rgb_mean", [146.5709,120.0509,93.3956], STATE_MEAN.tolist()),
    ("rgb_std", [84.9847,45.3689,10.3962], STATE_STD.tolist()),
    ("act_mean", [0.0004,-0.0022], ACTION_MEAN.tolist()),
    ("act_std", [0.4095,0.4082], ACTION_STD.tolist()),
    ("pvel_mean", [-0.0291,-0.0461], PROPRIO_VEL_MEAN.tolist()),
    ("pvel_std", [1.4084,1.4102], PROPRIO_VEL_STD.tolist()),
    ("batch_size", 128, c.batch_size),
    ("epochs_yaml", 3, c.epochs),
    ("epoch_indices", "range(epoch, epochs+1) -> 0,1,2,3", f"epoch_end_inclusive={c.epoch_end_inclusive} n_passes={c.n_epoch_passes}"),
    ("seed", 246, c.seed),
    ("optimizer", "Adam", c.optimizer_type),
    ("weight_decay", 1e-6, c.weight_decay),
    ("base_lr", YAML_BASE_LR, c.base_lr),
    ("peak_lr", YAML_BASE_LR*128/256, c.scaled_base_lr),
    ("schedule", "cosine 10% warmup floor=peak*0.001 step0=0", c.optimizer_schedule),
    ("AMP", False, c.mixed_precision),
    ("grad_clip", None, c.grad_clip),
    ("compile", False, c.compile_model),
    ("shuffle/drop_last", "True/True", f"{c.shuffle}/{c.drop_last}"),
    ("IDM_in_Adam", False, c.include_idm_in_optimizer),
]
print(f"{'field':<22} {'original':<48} {'ours'}")
for name, orig, ours in rows:
    print(f"{name:<22} {str(orig):<48} {ours}")
print("LR_BATCH_REF", LR_BATCH_REF, "ADAM_WD", ADAM_WEIGHT_DECAY)
PY

echo "=== describe images ==="
"$PY" -m hwm_faithful.training.cli --mode describe-images --images-path "$IMAGES"

echo "=== 500-step 25-map smoke ==="
"$PY" -m hwm_faithful.training.cli --mode smoke \
  --data-path "$DATA" \
  --images-path "$IMAGES" \
  --output-dir "$OUT" \
  --device cuda \
  --no-resume \
  --require-25maps \
  --batch-size 128 \
  --num-workers 4 \
  --max-steps 500

echo "=== diagnose smoke ckpt ==="
"$PY" -m hwm_faithful.training.cli --mode diagnose \
  --data-path "$DATA" \
  --images-path "$IMAGES" \
  --output-dir "$OUT" \
  --device cuda \
  --batch-size 8 \
  --num-workers 0 \
  --max-windows 32

echo "=== resume 10 steps ==="
"$PY" -m hwm_faithful.training.cli --mode smoke \
  --data-path "$DATA" \
  --images-path "$IMAGES" \
  --output-dir "$OUT" \
  --device cuda \
  --require-25maps \
  --batch-size 128 \
  --num-workers 4 \
  --max-steps 10

stat -c 'AFTER images.npy size=%s mtime=%y' "$IMAGES"
stat -c 'AFTER data.p size=%s mtime=%y' "$DATA"
echo "SMOKE_PASS" > "$OUT/SMOKE_PASS"
echo "DONE 25-map L1 smoke $(date) host=$(hostname)"
