"""Report masked errors with training references."""
import argparse
from pathlib import Path

from atombit.runtime.workflow import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    run(args.config, checkpoint=args.checkpoint, split=args.split)
