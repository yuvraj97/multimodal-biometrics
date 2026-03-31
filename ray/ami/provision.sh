#!/usr/bin/env bash
set -euxo pipefail

export DEBIAN_FRONTEND=noninteractive
export NEEDRESTART_MODE=a

ROLE="${NODE_ROLE:-cpu}"

sudo apt-get update -qq
sudo apt-get install -y -qq python3-pip python3-venv jq htop > /dev/null

# Lustre client
wget -qO - https://fsx-lustre-client-repo-public-keys.s3.amazonaws.com/fsx-ubuntu-public-key.asc \
  | sudo apt-key add -
echo "deb https://fsx-lustre-client-repo.s3.amazonaws.com/ubuntu jammy main" \
  | sudo tee /etc/apt/sources.list.d/fsxlustreclientrepo.list > /dev/null
sudo apt-get update -qq
sudo apt-get install -y -qq lustre-client-modules-"$(uname -r)" > /dev/null || true

pip3 install --upgrade pip setuptools wheel

if [ "$ROLE" = "cpu" ]; then
  pip3 install --no-cache-dir \
    "torch>=2.1.0" "torchvision>=0.16.0" \
    --index-url https://download.pytorch.org/whl/cpu
  pip3 install --no-cache-dir \
    "ray[train,data]==2.44.1" \
    "pyarrow>=14.0.0" "omegaconf>=2.3.0" "Pillow>=10.0.0" \
    "opencv-python-headless>=4.8.0" "pandas>=2.1.0" \
    "structlog>=23.2.0" "kagglehub>=0.3.0" "click==8.0.3"
else
  pip3 install --no-cache-dir \
    "ray[train,data]==2.44.1" \
    "torch>=2.1.0" "torchvision>=0.16.0" \
    "pyarrow>=14.0.0" "omegaconf>=2.3.0" "Pillow>=10.0.0" \
    "opencv-python-headless>=4.8.0" "pandas>=2.1.0" \
    "structlog>=23.2.0" "kagglehub>=0.3.0" "click==8.0.3"
  # shared memory for DDP / NCCL
  sudo bash -c 'echo "tmpfs /dev/shm tmpfs defaults,size=16g 0 0" >> /etc/fstab'
fi

sudo bash -c 'cat > /etc/security/limits.d/99-ray.conf << LIMITS
* soft nofile 65536
* hard nofile 65536
* soft nproc  65536
* hard nproc  65536
LIMITS'

sudo ln -sf /usr/bin/python3 /usr/bin/python

sudo apt-get clean
sudo rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

echo "$ROLE AMI provisioning complete"
