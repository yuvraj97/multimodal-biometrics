#!/usr/bin/env python
import argparse
from pathlib import Path

import pandas as pd
import ray
from omegaconf import OmegaConf

from src.data import make_label_map
from src.preprocessing import preprocess
from src.utils import load_config, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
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
        tf_configs = OmegaConf.to_container(cfg.preprocessing.transforms, resolve=True)

        stats = preprocess(
            str(cfg.paths.manifest_path),
            Path(cfg.paths.processed_dir),
            tf_configs, label_map,
            shard_size=cfg.preprocessing.shard_size,
            cluster_cpus=cfg.preprocessing.cluster_cpus,
            scale_up_timeout=cfg.preprocessing.scale_up_timeout,
        )

        print(f"Done: {stats['ok']} ok, {stats['elapsed']:.1f}s, {stats['throughput']:.1f} img/s")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
