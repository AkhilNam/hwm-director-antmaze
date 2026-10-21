#!/bin/bash
# Stop (keeps disk and checkpoints; small storage cost) or, with --terminate, delete the instance.
set -euo pipefail
source "$(dirname "$0")/config.sh"
ID=$(instance_id)
if [ "${1:-}" = "--terminate" ]; then
  aws ec2 terminate-instances --instance-ids "$ID" --output table && rm -f "$STATE_FILE"
else
  aws ec2 stop-instances --instance-ids "$ID" --output table
fi
