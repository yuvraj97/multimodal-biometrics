#!/usr/bin/env python
import argparse
from pathlib import Path

from src.data import build_manifest, download_dataset
from src.utils import load_config, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--multiply", type=int, default=1,
        help="Replicate dataset N times with synthetic subject IDs (e.g. 100 → ~450K samples)",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.seed)

    raw_dir = Path(cfg.paths.raw_dir)
    download_dataset(raw_dir)

    build_manifest(
        raw_dir=raw_dir,
        manifest_path=Path(cfg.paths.manifest_path),
        split_ratios={"train": cfg.data.split.train,
                      "val": cfg.data.split.val,
                      "test": cfg.data.split.test},
        seed=cfg.seed,
        multiply=args.multiply,
    )


if __name__ == "__main__":
    main()
