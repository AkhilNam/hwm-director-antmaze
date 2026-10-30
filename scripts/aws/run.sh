#!/bin/bash
# Start a training run in the background on the instance.
#   scripts/aws/run.sh umaze_s0 --seed 0 --steps 300000
#   PY=d4rl scripts/aws/run.sh hiql_med_s0 --preset hiql --dataset-id d4rl:antmaze-medium-diverse-v2   (after setup_d4rl.sh)
set -euo pipefail
source "$(dirname "$0")/config.sh"
RUN=$1; shift
if [ "${PY:-}" = d4rl ]; then PRE='source d4rl.env; '; BIN=.venv-d4rl/bin/python; else PRE=''; BIN=.venv/bin/python; fi
# -f backgrounds ssh once the remote command is launched, so this returns at once.
ssh -f -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new "ubuntu@$(instance_ip)" \
  "cd unified && mkdir -p runs/$RUN && setsid nohup bash -c '$PRE$BIN -m hwm_unified.train --run-dir runs/$RUN $*; \
   \$HOME/.local/bin/aws s3 sync --only-show-errors runs/$RUN s3://$BUCKET/runs/$RUN' \
   > runs/$RUN/stdout.log 2>&1 < /dev/null &"
echo "started $RUN"
