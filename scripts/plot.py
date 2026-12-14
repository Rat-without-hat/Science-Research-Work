"""Plot learning curves from an existing experiment."""

import argparse
import json
from pathlib import Path

from ml_project.visualization import plot_history


def main() -> None:
    """Write a comparison figure to the results directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    histories = {
        file.parent.name.upper(): json.loads(file.read_text(encoding="utf-8"))
        for file in sorted(run.glob("cnn*/history.json"))
    }
    if not histories:
        parser.error("No training history found")
    plot_history(histories, run / "learning.png")


if __name__ == "__main__":
    main()
