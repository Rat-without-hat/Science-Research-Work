"""Reproduce the test metrics for the selected checkpoint."""

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from ml_project.config import Config
from ml_project.data import load_split
from ml_project.evaluation import evaluate
from ml_project.inference import load_model
from ml_project.utils import select_device


def main() -> None:
    """Verify the test fingerprint and print the three aggregate scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    config = Config.load(run / "config.json")
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    test = load_split(config, "test")
    if test.fingerprint() != metadata["splits"]["test"]["sha256"]:
        parser.error("Test data changed since training")
    device = select_device(config.device)
    model = load_model(run / summary["checkpoint"], device)
    scores = evaluate(model, DataLoader(test, config.batch_size), device)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
