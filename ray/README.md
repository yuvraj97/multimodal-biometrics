# Biometric MLOps - Ray (Distributed)

Distributed pipeline for multimodal iris + fingerprint biometric recognition. Preprocessing uses Ray Data with autoscaling workers; training runs Ray Train DDP across multiple GPU nodes. Data lives on FSx Lustre.

## Prerequisites

- AWS CLI configured with permissions for EC2, FSx
- [Packer](https://developer.hashicorp.com/packer/install) (for AMI builds)
- Ray 2.44+
- FSx Lustre filesystem in us-west-2

## Quick start

```bash
cd ami && ./build_ami.sh                    # build CPU + GPU AMIs
# fill subnet, SG, AMI IDs in cluster.yaml
ray up cluster.yaml --yes --no-config-cache # launch cluster
ray exec cluster.yaml "cd ~/ray && python scripts/build_manifest.py --multiply 100"
ray exec cluster.yaml "cd ~/ray && python scripts/preprocess.py"
ray exec cluster.yaml "cd ~/ray && python scripts/train.py"
ray down cluster.yaml --yes                 # tear down
```

## Pipeline stages

```bash
# 1. Download data + build Parquet manifest with train/val/test splits (--multiply replicates subjects)
python scripts/build_manifest.py --multiply 100

# 2. Resize & normalise images -> sharded Parquet tensor store (Ray Data, autoscaled)
python scripts/preprocess.py

# 3. Train the dual-backbone fusion model (Ray Train DDP, multi-GPU)
python scripts/train.py

# 4. Run inference on a single iris/fingerprint pair
python scripts/infer.py --checkpoint /mnt/fsx/checkpoints/best.pt --config /mnt/fsx/checkpoints/config.yaml --iris img.bmp
```

## Configuration

All settings live in `configs/default.yaml` (OmegaConf). Override any value from the CLI:

```bash
python scripts/train.py training.epochs=20 training.scaling.num_workers=4
```


| Section            | What it controls                                                                  |
| ------------------ | --------------------------------------------------------------------------------- |
| `paths`            | `data_dir`, `raw_dir`, `processed_dir`, `checkpoint_dir` (FSx paths)              |
| `data`             | `batch_size`, `prefetch_batches`, `split` ratios                                  |
| `preprocessing`    | `shard_size`, `cluster_cpus`, `scale_up_timeout`                                  |
| `model`            | `name` (torchvision backbone), `freeze_until`, `hidden_dim`, `dropout`            |
| `training`         | `epochs`, `optimizer`, `scheduler`, `loss`, `checkpoint`, `early_stopping`, `amp` |
| `training.scaling` | `num_workers`, `use_gpu`, `cpus_per_worker`                                       |


## Directory structure

```
ray/
├── scripts/
│   ├── build_manifest.py   # Stage 1: data download + manifest
│   ├── preprocess.py       # Stage 2: image -> tensor shards (Ray Data)
│   ├── train.py            # Stage 3: model training (Ray Train DDP)
│   └── infer.py            # Stage 4: single-sample inference
├── src/
│   ├── data.py             # Dataset download, manifest builder, label map
│   ├── preprocessing.py    # Ray Data transforms + autoscaled shard writer
│   ├── model.py            # Backbone, ConcatFusion, MultimodalModel
│   ├── trainer.py          # Ray TorchTrainer loop, checkpointing, early stopping
│   ├── inference.py        # InferencePipeline: load checkpoint -> predict top-5
│   └── utils.py            # Config loading, seeding, device resolution
├── configs/
│   └── default.yaml
├── cluster.yaml            # Ray autoscaler cluster definition (EC2 + FSx Lustre)
├── ami/
│   ├── build_ami.sh        # Build CPU + GPU AMIs via Packer
│   ├── provision.sh        # AMI provisioning script
│   └── ray-node.pkr.hcl    # Packer template
├── monitoring/
│   ├── docker-compose.yml  # Prometheus + Grafana
│   ├── prometheus.yml
│   └── grafana-dashboard.json
├── tests/
│   ├── conftest.py
│   ├── test_data.py        # Data module tests
│   ├── test_model.py       # Model tests
│   └── test_pipeline.py    # Integration tests
├── checkpoints/            # Generated at training time (best.pt, config.yaml)
├── requirements.txt
└── Makefile
```

## Useful commands


| Command           | What it does                                                        |
| ----------------- | ------------------------------------------------------------------- |
| `make pipeline`   | Full pipeline (manifest -> preprocess -> train)                       |
| `make manifest`   | Download data and build the Parquet manifest                        |
| `make preprocess` | Transform raw images into sharded tensor Parquet                    |
| `make train`      | Train the multimodal model                                          |
| `make test`       | Unit tests only                                                     |
| `make test-all`   | Unit + integration tests                                            |
| `make lint`       | Lint with ruff                                                      |
| `make clean`      | Remove `data/processed/`, `checkpoints/`, `outputs/`, `__pycache__` |


