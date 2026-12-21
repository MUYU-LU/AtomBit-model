"""Prepare or verify a graph cache."""
import argparse
from pathlib import Path
import json

from atombit.datasets.cache import prepare
from atombit.datasets.config import recipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(*recipe(args.config))
    print(json.dumps(dict(identity=manifest["identity"], graph=manifest["contract"]["graph"],
                          statistics=manifest["stats"]), indent=2))
