"""Run a configured series of character CNN experiments."""

import argparse
import json
from pathlib import Path

from ml_project.config import Config
from ml_project.training import run_experiment


def main() -> None:
    """Parse paths and start a fresh experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = run_experiment(Config.load(args.config), args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
