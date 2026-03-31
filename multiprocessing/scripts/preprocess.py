#!/usr/bin/env python

import argparse

import pandas as pd
from omegaconf import OmegaConf

from src.preprocessing import preprocess
from src.utils import load_config, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.seed)
    manifest = pd.read_parquet(cfg.paths.manifest_path)

    tf_configs = OmegaConf.to_container(cfg.preprocessing.transforms, resolve=True)
    stats = preprocess(
        manifest, cfg.paths.processed_dir, tf_configs,
        backend=cfg.preprocessing.backend,
        num_workers=cfg.preprocessing.num_workers,
        shard_size=cfg.preprocessing.shard_size,
    )

    print(f"Done: {stats['ok']} ok, {stats['elapsed']:.1f}s, {stats['throughput']:.1f} img/s")


if __name__ == "__main__":
    main()
