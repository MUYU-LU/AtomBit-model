"""Run single or dual-head FP32 training."""
import argparse
from pathlib import Path

from atombit.runtime.workflow import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-steps", type=int, help="Absolute stop without changing the schedule")
    args = parser.parse_args()
    run(args.config, checkpoint=args.resume, output_dir=args.output_dir, max_steps=args.max_steps)
