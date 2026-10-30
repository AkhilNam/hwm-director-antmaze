#!/bin/bash
# Build the original-D4RL environment on the instance (after setup.sh), mirroring the Modal d4rl image:
# Python 3.10, gym 0.23.1, mujoco-py 2.1.2.14 + MuJoCo 2.1.0 (CPU/OSMesa build), D4RL from GitHub, torch.
# Creates ~/unified/.venv-d4rl and ~/unified/d4rl.env; use with  PY=d4rl scripts/aws/run.sh ...
set -euo pipefail
source "$(dirname "$0")/config.sh"
ssh_cmd 'set -e; cd unified; export PATH=$HOME/.local/bin:$PATH
  sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update
  sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential patchelf libosmesa6-dev libgl1 \
       libglx-mesa0 libglew-dev libglfw3 wget git >/dev/null
  if [ ! -d $HOME/.mujoco/mujoco210 ]; then
    mkdir -p $HOME/.mujoco
    wget -q https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz -O /tmp/m.tgz
    tar -xzf /tmp/m.tgz -C $HOME/.mujoco
  fi
  # MUJOCO_PY_FORCE_CPU makes mujoco-py build its CPU (OSMesa) extension even though an NVIDIA driver is present;
  # nothing here renders, and the GPU is only used by torch.
  cat > d4rl.env <<ENV
export LD_LIBRARY_PATH=\$HOME/.mujoco/mujoco210/bin:\${LD_LIBRARY_PATH:-}
export MUJOCO_GL=osmesa
export MUJOCO_PY_FORCE_CPU=1
export D4RL_DATASET_DIR=\$HOME/d4rl_data
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
ENV
  source d4rl.env
  [ -d .venv-d4rl ] || uv venv -q -p 3.10 .venv-d4rl
  uv pip install -q -p .venv-d4rl "numpy==1.23.5" "cython<3" "gym==0.23.1" "mujoco-py==2.1.2.14" h5py termcolor \
      click tqdm imageio "torch==2.2.2" "gymnasium==0.29.1" pytest
  uv pip install -q -p .venv-d4rl --no-deps "git+https://github.com/Farama-Foundation/D4RL@master"
  .venv-d4rl/bin/python -c "import mujoco_py, torch; print(\"mujoco_py\", mujoco_py.__version__, \"cuda\", torch.cuda.is_available())"
  .venv-d4rl/bin/python -c "import gym, d4rl; e = gym.make(\"antmaze-umaze-v2\"); print(\"d4rl ok, obs\", e.reset().shape)"'
