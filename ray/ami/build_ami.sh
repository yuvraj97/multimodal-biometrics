#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
TARGET="${1:-all}"

packer init ray-node.pkr.hcl

case "$TARGET" in
  cpu) ONLY="-only=cpu.amazon-ebs.cpu" ;;
  gpu) ONLY="-only=gpu.amazon-ebs.gpu" ;;
  all) ONLY="" ;;
  *)   echo "Usage: $0 [cpu|gpu|all]"; exit 1 ;;
esac

packer build $ONLY ray-node.pkr.hcl 2>&1 | tee /tmp/packer-build.log

CPU_AMI=$(grep 'cpu\.amazon-ebs\.cpu: AMIs were created' /tmp/packer-build.log | grep -o 'ami-[a-z0-9]*' || true)
GPU_AMI=$(grep 'gpu\.amazon-ebs\.gpu: AMIs were created' /tmp/packer-build.log | grep -o 'ami-[a-z0-9]*' || true)

[ -n "$CPU_AMI" ] && echo "CPU AMI: $CPU_AMI"
[ -n "$GPU_AMI" ] && echo "GPU AMI: $GPU_AMI"
