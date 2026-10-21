#!/bin/bash
# Read-only checks: credentials, region, GPU quota. Launches nothing.
set -euo pipefail
source "$(dirname "$0")/config.sh"
aws sts get-caller-identity --query '{Account:Account,Arn:Arn}' --output table
echo "region: $AWS_REGION, instance type: $INSTANCE_TYPE"
# L-DB2E81BA = Running On-Demand G and VT instances (vCPUs).
aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
  --query 'Quota.{Name:QuotaName,vCPUs:Value}' --output table || true
echo "g4dn.xlarge needs 4 vCPUs of that quota. If it is 0, request an increase with:"
echo "  aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-DB2E81BA --desired-value 8"
