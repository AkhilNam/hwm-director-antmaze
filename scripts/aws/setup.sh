#!/bin/bash
# Copy the code to the instance and build its Python environment.
set -euo pipefail
source "$(dirname "$0")/config.sh"
IP=$(instance_ip)
until ssh -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 "ubuntu@$IP" true 2>/dev/null; do sleep 5; done
rsync -az --delete -e "ssh -i $KEY_FILE" --exclude .venv --exclude runs --exclude .git --exclude '__pycache__' \
  --exclude "scripts/aws/.instance*" "$REPO_DIR/" "ubuntu@$IP:unified/"
ssh_cmd 'set -e; cd unified
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH=$HOME/.local/bin:$PATH
  [ -d .venv ] || uv venv -q -p 3.11 .venv
  # CPU-only machines get the much smaller CPU build of torch.
  command -v nvidia-smi >/dev/null || uv pip install -q -p .venv torch --index-url https://download.pytorch.org/whl/cpu
  uv pip install -q -p .venv -r requirements.txt
  .venv/bin/python -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())"'

# Back up runs (including checkpoints) to S3 every 10 minutes.
ssh_cmd "set -e
  export PATH=\$HOME/.local/bin:\$PATH
  command -v aws >/dev/null || uv tool install -q awscli
  echo $BUCKET > ~/unified/.bucket
  ( crontab -l 2>/dev/null | grep -v unified-s3-sync; \
    echo '*/10 * * * * \$HOME/.local/bin/aws s3 sync --only-show-errors \$HOME/unified/runs s3://$BUCKET/runs # unified-s3-sync' ) | crontab -
  echo s3 sync to s3://$BUCKET/runs every 10 minutes"
