"""Convert local CoMNIST and MNIST archives to handwriting training folders."""

import argparse
from pathlib import Path

from ml_project.config import Config
from ml_project.handwriting import prepare_handwriting


def main() -> None:
    """Prepare once using the same paths and seed as training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    cfg = Config.load(args.config)
    report = prepare_handwriting(args.raw, Path(cfg.data_dir), cfg.seed)
    print({split: sum(counts.values()) for split, counts in report["counts"].items()})
    print("Skipped:", dict(report["skipped"]))


if __name__ == "__main__":
    main()
