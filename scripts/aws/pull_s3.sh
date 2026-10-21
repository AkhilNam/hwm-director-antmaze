#!/bin/bash
# Download run logs and metrics from S3 (works without an instance).
#   scripts/aws/pull_s3.sh            logs/metrics only
#   scripts/aws/pull_s3.sh --all      also checkpoints
set -euo pipefail
source "$(dirname "$0")/config.sh"
EXCLUDE=(--exclude '*.pt')
[ "${1:-}" = "--all" ] && EXCLUDE=()
aws s3 sync --only-show-errors "s3://$BUCKET/runs" "$REPO_DIR/runs" "${EXCLUDE[@]}"
echo "pulled s3://$BUCKET/runs into $REPO_DIR/runs"
