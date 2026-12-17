"""Compare a frozen CRNN with and without DAE on matched line images."""

import argparse
from pathlib import Path

from ml_project.experiments import compare_models


def main() -> None:
    """Evaluate on Validation or repeat its frozen protocol on Test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/archive"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed/cyrillic"))
    parser.add_argument("--crnn-checkpoint", type=Path, required=True)
    parser.add_argument("--dae-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--validated-run", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Mark output as a limited pilot comparison")
    args = parser.parse_args()
    options = vars(args).copy()
    options["device_name"] = options.pop("device")
    summary = compare_models(**options)
    print(f"{summary['kind']}, {summary['split']}: {summary['source_count']} sources x 14")
    print(args.output)


if __name__ == "__main__":
    main()
