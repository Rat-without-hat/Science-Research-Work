"""Compare complete Validation passes, with one heavy noise variant per source."""

import argparse
import csv
import sys
from pathlib import Path

import torch

from ml_project.cyrillic_benchmark import benchmark_paired


def main() -> None:
    """Print per-run CPU measurements as CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Corruptor val-full directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    writer = None
    for result in benchmark_paired(args.root):
        if writer is None:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(result), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(result)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
