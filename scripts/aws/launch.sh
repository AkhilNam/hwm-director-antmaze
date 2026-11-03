#!/bin/bash
# Launch one GPU instance that shuts itself down after MAX_HOURS.
set -euo pipefail
source "$(dirname "$0")/config.sh"
if [ -f "$STATE_FILE" ]; then echo "instance $(cat "$STATE_FILE") already recorded in $STATE_FILE" >&2; exit 1; fi

if ! aws ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
  mkdir -p "$(dirname "$KEY_FILE")"
  aws ec2 create-key-pair --key-name "$KEY_NAME" --query KeyMaterial --output text > "$KEY_FILE"
  chmod 600 "$KEY_FILE"
fi

SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$NAME" \
      --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
if [ -z "$SG" ] || [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name "$NAME" --description "SSH for $NAME" --query GroupId --output text)
fi
MY_IP=$(curl -s https://checkip.amazonaws.com)
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MY_IP/32" 2>/dev/null || true

# GPU types get Ubuntu 22.04 with NVIDIA drivers preinstalled; CPU types plain Ubuntu 22.04.
case "$INSTANCE_TYPE" in
  g*|p*) AMI_PARAM=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id ;;
  *)     AMI_PARAM=/aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id ;;
esac
AMI=$(aws ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)
# Attach the S3 role from s3_setup.sh when it exists.
PROFILE_ARG=""
aws iam get-instance-profile --instance-profile-name "$ROLE_NAME" >/dev/null 2>&1 && PROFILE_ARG="--iam-instance-profile Name=$ROLE_NAME"
# SUBNET picks an availability zone (when the default one has no capacity for INSTANCE_TYPE).
SUBNET_ARG=""
[ -n "${SUBNET:-}" ] && SUBNET_ARG="--subnet-id $SUBNET"
# SPOT=1 launches a one-time Spot instance (about half price; can be reclaimed). Spot instances terminate instead of
# stopping when they shut down, so results must already be in S3 (queue.sh syncs after every job).
MARKET_ARG=""; SHUTDOWN_BEHAVIOR=stop
if [ "${SPOT:-0}" = 1 ]; then
  MARKET_ARG="--instance-market-options MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}"
  SHUTDOWN_BEHAVIOR=terminate
fi
USER_DATA=$(printf '#!/bin/bash\nshutdown -h +%d\n' "$((MAX_HOURS * 60))")

ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --key-name "$KEY_NAME" \
      --security-group-ids "$SG" --user-data "$USER_DATA" $PROFILE_ARG $SUBNET_ARG \
      --instance-initiated-shutdown-behavior $SHUTDOWN_BEHAVIOR $MARKET_ARG \
      --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$VOLUME_GB,VolumeType=gp3}" \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
      --query 'Instances[0].InstanceId' --output text)
echo "$ID" > "$STATE_FILE"
echo "launched $ID ($INSTANCE_TYPE, auto-shutdown after $MAX_HOURS h); waiting for it to run..."
aws ec2 wait instance-running --instance-ids "$ID"
echo "ip: $(instance_ip)"
