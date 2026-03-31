#!/usr/bin/env python
import argparse
import os

import pandas as pd
import ray

os.environ.setdefault("RAY_TRAIN_WORKER_GROUP_START_TIMEOUT_S", "600")
os.environ.setdefault("NCCL_SOCKET_IFNAME", "eth0")
os.environ.setdefault("NCCL_DEBUG", "WARN")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from src.data import make_label_map
from src.trainer import run_training
from src.utils import load_config, save_config, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--resume", default=None,
        help="Path to a previous TorchTrainer experiment directory to restore from",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.seed)

    ray.init(address="auto", ignore_reinit_error=True)

    try:
        manifest = pd.read_parquet(
            cfg.paths.manifest_path, columns=["subject_id"],
        )
        label_map = make_label_map(manifest)
        cfg.model.num_classes = len(label_map)

        save_config(cfg, f"{cfg.paths.checkpoint_dir}/config.yaml")

        result = run_training(cfg, resume_from=args.resume)

        best = result.metrics
        print(f"Done. Last metrics: {best}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
