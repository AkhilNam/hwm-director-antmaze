#!/bin/bash
# One-time: private S3 bucket for runs, and an instance role that can only use that bucket.
# Safe to rerun. Attaches the role to the current instance if one is recorded.
set -euo pipefail
source "$(dirname "$0")/config.sh"

if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  if [ "$AWS_REGION" = us-east-1 ]; then
    aws s3api create-bucket --bucket "$BUCKET" >/dev/null
  else
    aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$AWS_REGION" >/dev/null
  fi
fi
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
echo "bucket: s3://$BUCKET"

if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]
  }' >/dev/null
fi
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name bucket-access --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [
    {\"Effect\": \"Allow\", \"Action\": [\"s3:ListBucket\"], \"Resource\": \"arn:aws:s3:::$BUCKET\"},
    {\"Effect\": \"Allow\", \"Action\": [\"s3:GetObject\", \"s3:PutObject\"], \"Resource\": \"arn:aws:s3:::$BUCKET/*\"}
  ]
}"
if ! aws iam get-instance-profile --instance-profile-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$ROLE_NAME" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE_NAME" --role-name "$ROLE_NAME"
  sleep 10  # New instance profiles take a few seconds to become usable.
fi
echo "role: $ROLE_NAME (read/write on s3://$BUCKET only; no delete)"

if [ -f "$STATE_FILE" ]; then
  ID=$(cat "$STATE_FILE")
  CURRENT=$(aws ec2 describe-iam-instance-profile-associations --filters Name=instance-id,Values="$ID" \
            --query 'IamInstanceProfileAssociations[0].IamInstanceProfile.Arn' --output text)
  if [ "$CURRENT" = None ]; then
    aws ec2 associate-iam-instance-profile --instance-id "$ID" --iam-instance-profile Name="$ROLE_NAME" >/dev/null
    echo "attached role to $ID"
  fi
fi
