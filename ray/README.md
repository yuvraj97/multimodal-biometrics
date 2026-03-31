# Biometric MLOps (Ray)

Distributed iris + fingerprint pipeline on AWS with Ray Data and Ray Train DDP.

Prerequisites: AWS CLI, [Packer](https://developer.hashicorp.com/packer/install), Ray 2.44.1+, FSx Lustre in us-west-2.

```bash
cd ami && ./build_ami.sh        # build CPU + GPU AMIs
# fill subnet, SG, AMI IDs in cluster.yaml
ray up cluster.yaml --yes --no-config-cache
ray exec cluster.yaml "cd ~/ray && python scripts/build_manifest.py --multiply 100"
ray exec cluster.yaml "cd ~/ray && python scripts/preprocess.py"
ray exec cluster.yaml "cd ~/ray && python scripts/train.py"
ray down cluster.yaml --yes
```

Dev: `pip install -r requirements.txt`, `make test`, `make lint`
