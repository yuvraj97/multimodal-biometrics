#!/usr/bin/env python

import argparse
import json
import sys

from src.inference import InferencePipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--iris", default=None)
    parser.add_argument("--fingerprint", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if not args.iris and not args.fingerprint:
        print("Need at least one of --iris or --fingerprint", file=sys.stderr)
        sys.exit(1)

    pipe = InferencePipeline.from_checkpoint(args.checkpoint, args.config, args.device)
    result = pipe.predict(args.iris, args.fingerprint)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
