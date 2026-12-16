"""Write timings and padding statistics for the six loader modes as CSV."""

import csv
import sys

import torch

from ml_project.cyrillic_benchmark import benchmark


def main() -> None:
    """Run the benchmark with one CPU thread and stream rows to stdout."""
    torch.set_num_threads(1)
    writer = None
    for result in benchmark():
        if writer is None:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(result), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(result)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
