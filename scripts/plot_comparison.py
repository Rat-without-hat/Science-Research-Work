"""Generate scientific figures and a table from a saved comparison run."""

import argparse
from pathlib import Path

from ml_project.comparison_plots import plot_comparison


def main() -> None:
    """Render one existing run into a fresh report directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot_comparison(args.run, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
