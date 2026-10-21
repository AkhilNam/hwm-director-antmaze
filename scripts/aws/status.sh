#!/bin/bash
# Show instance state, GPU use, and the tail of each run's log.
set -euo pipefail
source "$(dirname "$0")/config.sh"
aws ec2 describe-instances --instance-ids "$(instance_id)" \
  --query 'Reservations[0].Instances[0].{State:State.Name,Type:InstanceType,Launched:LaunchTime}' --output table
ssh_cmd 'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime;
  for f in unified/runs/*/stdout.log; do echo "== $f"; grep -E "^(EVAL|train|dataset)" "$f" | tail -3; tail -1 "$f" | cut -c1-300; done' || true
