# Biometric MLOps - Single Machine

Single-machine pipeline for multimodal iris + fingerprint biometric recognition. Preprocessing uses Python `ProcessPoolExecutor` / `ThreadPoolExecutor`; training runs a single-GPU PyTorch loop.

## Prerequisites

- Python 3.10+
- (Optional) CUDA-capable GPU for faster training

## Quick start

```bash
cd multiprocessing
pip install -r requirements.txt   # or: make install
make pipeline                      # manifest -> preprocess -> train
```

## Pipeline stages

```bash
# 1. Download data + build Parquet manifest with train/val/test splits
python scripts/build_manifest.py

# 2. Resize & normalise images -> sharded Parquet tensor store
python scripts/preprocess.py

# 3. Train the dual-backbone fusion model
python scripts/train.py

# 4. Run inference on a single iris/fingerprint pair
python scripts/infer.py --checkpoint checkpoints/best.pt --config checkpoints/config.yaml --iris img.bmp
```

## Configuration

All settings live in `configs/default.yaml` (OmegaConf). Override any value from the CLI:

```bash
python scripts/train.py training.epochs=20 model.fusion=attention training.optimizer.lr=0.0005
```

| Section | What it controls |
|---|---|
| `paths` | `data_dir`, `raw_dir`, `processed_dir`, `checkpoint_dir` |
| `data.loader` | `batch_size`, `num_workers`, `pin_memory`, `prefetch_factor` |
| `preprocessing` | `backend` (process / thread / sequential), `num_workers`, `shard_size` |
| `model` | `name` (torchvision backbone), `fusion` (concat / attention / average), `freeze_until`, `dropout` |
| `training` | `epochs`, `optimizer`, `scheduler`, `loss`, `checkpoint`, `early_stopping`, `amp` |

## Directory structure

```
multiprocessing/
├── scripts/
│   ├── build_manifest.py   # Stage 1: data download + manifest
│   ├── preprocess.py       # Stage 2: image -> tensor shards
│   ├── train.py            # Stage 3: model training
│   └── infer.py            # Stage 4: single-sample inference
├── src/
│   ├── data.py             # Dataset download, manifest builder, BiometricDataset, DataLoader factory
│   ├── preprocessing.py    # Image transforms + parallel shard writer
│   ├── model.py            # Backbone, fusion modules (concat/attention/average), MultimodalModel
│   ├── trainer.py          # Training loop, optimizer/scheduler builders, checkpointing, early stopping
│   ├── inference.py        # InferencePipeline: load checkpoint -> predict top-5
│   └── utils.py            # Config loading, seeding, device resolution
├── configs/
│   └── default.yaml
├── tests/
│   ├── conftest.py
│   ├── test_unit.py        # Unit tests
│   └── test_pipeline.py    # Integration tests
├── checkpoints/            # Generated at training time (best.pt, epoch_NNNN.pt, config.yaml)
├── requirements.txt
└── Makefile
```

## Useful commands

| Command | What it does |
|---|---|
| `make pipeline` | Full pipeline (manifest -> preprocess -> train) |
| `make manifest` | Download data and build the Parquet manifest |
| `make preprocess` | Transform raw images into sharded tensor Parquet |
| `make train` | Train the multimodal model |
| `make test` | Unit tests only |
| `make test-all` | Unit + integration tests |
| `make lint` | Lint with ruff |
| `make clean` | Remove `data/processed/`, `checkpoints/`, `outputs/`, `__pycache__` |
