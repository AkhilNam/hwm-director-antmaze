#!/bin/bash
# Start a training run in the background on the instance.
#   scripts/aws/run.sh umaze_s0 --seed 0 --steps 300000
set -euo pipefail
source "$(dirname "$0")/config.sh"
RUN=$1; shift
# -f backgrounds ssh once the remote command is launched, so this returns at once.
ssh -f -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new "ubuntu@$(instance_ip)" \
  "cd unified && mkdir -p runs/$RUN && setsid nohup bash -c '.venv/bin/python -m hwm_unified.train --run-dir runs/$RUN $*; \
   \$HOME/.local/bin/aws s3 sync --only-show-errors runs/$RUN s3://$BUCKET/runs/$RUN' \
   > runs/$RUN/stdout.log 2>&1 < /dev/null &"
echo "started $RUN"
