# Biometric MLOps

Multimodal iris + fingerprint biometric recognition pipeline. Two implementations share the same model architecture and dataset but differ in how they scale compute.


|                       | `[multiprocessing/](multiprocessing/)`       | `[ray/](ray/)`                          |
| --------------------- | -------------------------------------------- | --------------------------------------- |
| **Where it runs**     | Single machine (laptop / dev box)            | AWS EC2 cluster (auto-scaled)           |
| **Data I/O**          | Local filesystem                             | FSx Lustre shared mount                 |
| **Preprocessing**     | `ProcessPoolExecutor` / `ThreadPoolExecutor` | Ray Data with autoscaling workers       |
| **Training**          | Single-GPU PyTorch loop                      | Ray Train DDP across multiple GPU nodes |
| **Fusion strategies** | concat, attention, average                   | concat                                  |


Start with `multiprocessing/` to iterate locally, then move to `ray/` when you need to scale to larger data or multi-GPU training.

## Dataset

[Kaggle: Multimodal Iris & Fingerprint Biometric Data](https://www.kaggle.com/datasets/ninadmehendale/multimodal-iris-fingerprint-biometric-data) - downloaded automatically on first run via `kagglehub`. Each subject folder contains left/right iris images and fingerprint scans (`.bmp`).

## Model

Dual-backbone ResNet-18 (ImageNet-pretrained, partially frozen) with concat fusion and a classification head. Both modalities are encoded independently, concatenated, projected through a hidden layer, and mapped to subject classes.

## Pipeline stages

Both implementations run the same four stages:

```bash
# 1. Download data + build Parquet manifest with train/val/test splits
python scripts/build_manifest.py

# 2. Resize & normalise images -> sharded Parquet tensor store
python scripts/preprocess.py

# 3. Train the dual-backbone fusion model
python scripts/train.py

# 4. Run inference on a single iris/fingerprint pair
python scripts/infer.py --checkpoint <checkpoint> --config <config> --iris img.bmp
```

## Configuration

All settings live in `configs/default.yaml` (OmegaConf). Override any value from the CLI:

```bash
python scripts/train.py training.epochs=20 model.fusion=attention
```

See each sub-README for the full list of config sections.

## Directory structure

```
.
├── multiprocessing/   # Single-machine pipeline
│   ├── scripts/       #   CLI entry-points for each pipeline stage
│   ├── src/           #   Core modules: data, preprocessing, model, trainer, inference
│   ├── configs/       #   OmegaConf YAML config (default.yaml)
│   ├── tests/         #   Unit + integration tests (pytest)
│   ├── Makefile
│   └── README.md
│
├── ray/               # Distributed pipeline on AWS
│   ├── scripts/       #   CLI entry-points (connect to Ray cluster)
│   ├── src/           #   Same modules, adapted for Ray distributed primitives
│   ├── configs/       #   Config with Ray-specific keys (scaling, FSx paths)
│   ├── cluster.yaml   #   Ray autoscaler cluster definition (EC2 + FSx Lustre)
│   ├── ami/           #   Packer templates + scripts to build CPU/GPU AMIs
│   ├── monitoring/    #   Prometheus + Grafana stack (docker-compose)
│   ├── tests/         #   Unit + integration tests
│   ├── Makefile
│   └── README.md
│
└── README.md
```

## Useful commands

Both implementations share the same `make` targets:


| Command           | What it does                                     |
| ----------------- | ------------------------------------------------ |
| `make pipeline`   | Full pipeline (manifest -> preprocess -> train)    |
| `make manifest`   | Download data and build the Parquet manifest     |
| `make preprocess` | Transform raw images into sharded tensor Parquet |
| `make train`      | Train the multimodal model                       |
| `make test`       | Unit tests only                                  |
| `make test-all`   | Unit + integration tests                         |
| `make lint`       | Lint with ruff                                   |
| `make clean`      | Remove generated data, checkpoints, and caches   |


