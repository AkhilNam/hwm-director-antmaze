#!/bin/bash
# Pull logs and metrics (not checkpoints) into runs/ locally.
set -euo pipefail
source "$(dirname "$0")/config.sh"
mkdir -p "$REPO_DIR/runs"
rsync -az -e "ssh -i $KEY_FILE" --exclude '*.pt' "ubuntu@$(instance_ip):unified/runs/" "$REPO_DIR/runs/"
echo "fetched into $REPO_DIR/runs"
