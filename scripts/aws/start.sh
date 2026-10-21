#!/bin/bash
# Restart a stopped instance and re-arm its shutdown timer.
set -euo pipefail
source "$(dirname "$0")/config.sh"
aws ec2 start-instances --instance-ids "$(instance_id)" --output table
aws ec2 wait instance-running --instance-ids "$(instance_id)"
until ssh_cmd true 2>/dev/null; do sleep 5; done
ssh_cmd "sudo shutdown -h +$((MAX_HOURS * 60))"
echo "ip: $(instance_ip)"
