# Defaults for the AWS helpers. Override any of these in the environment.
# Use the scoped IAM user's profile (scripts/aws/iam_runner_policy.json) when it is configured; otherwise the default login.
if [ -z "${AWS_PROFILE:-}" ] && aws configure list-profiles 2>/dev/null | grep -qx hwm; then export AWS_PROFILE=hwm; fi
: "${AWS_REGION:=us-east-1}"
: "${INSTANCE_TYPE:=g4dn.xlarge}"   # 1x T4, 4 vCPU, 16 GiB; about $0.53/hr on demand.
: "${MAX_HOURS:=8}"                 # The instance powers itself off after this many hours.
: "${VOLUME_GB:=60}"
: "${NAME:=hwm-unified}"
: "${KEY_NAME:=hwm-unified}"
: "${KEY_FILE:=$HOME/.ssh/hwm-unified.pem}"
# One state file per instance NAME (the default name keeps the original .instance file).
_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$NAME" = hwm-unified ]; then STATE_FILE="$_DIR/.instance"; else STATE_FILE="$_DIR/.instance-$NAME"; fi
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"

instance_id() { [ -f "$STATE_FILE" ] && cat "$STATE_FILE" || { echo "no instance; run launch.sh" >&2; exit 1; }; }
instance_ip() {
  aws ec2 describe-instances --instance-ids "$(instance_id)" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
}
ssh_cmd() { ssh -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "ubuntu@$(instance_ip)" "$@"; }
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
: "${BUCKET:=hwm-unified-$ACCOUNT_ID}"
: "${ROLE_NAME:=hwm-unified-instance}"
