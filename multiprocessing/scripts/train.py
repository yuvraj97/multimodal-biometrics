#!/usr/bin/env python

import argparse
from pathlib import Path

import pandas as pd

from src.data import BiometricDataset, build_loaders
from src.model import MultimodalModel
from src.trainer import Trainer, build_optimizer, build_scheduler
from src.utils import load_config, resolve_device, save_config, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.seed)
    device = resolve_device()

    manifest = pd.read_parquet(cfg.paths.manifest_path)
    label_map = BiometricDataset.make_label_map(manifest)

    cfg.model.num_classes = len(label_map)

    store_dir = Path(cfg.paths.processed_dir)
    has_store = store_dir.is_dir() and any(store_dir.glob("split=*/shard_*.parquet"))
    loaders = build_loaders(
        manifest, cfg.data, cfg.preprocessing,
        tensor_store=str(store_dir) if has_store else None,
    )

    model = MultimodalModel(cfg.model)
    opt = build_optimizer(cfg.training, model)
    sched = build_scheduler(cfg.training, opt)

    cfg.training.checkpoint.dir = cfg.paths.checkpoint_dir

    trainer = Trainer(model, opt, sched, cfg.training, device, label_map=label_map)
    history = trainer.fit(loaders["train"], loaders["val"])

    save_config(cfg, Path(cfg.paths.checkpoint_dir) / "config.yaml")

    best_loss = min(h["val_loss"] for h in history)
    best_acc = max(h["val_acc"] for h in history)
    print(f"Done. best val_loss={best_loss:.4f}, best val_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()
