"""Recognize one handwritten Russian letter or digit."""

import argparse
import json
from pathlib import Path

from PIL import Image

from ml_project.inference import load_model, predict
from ml_project.utils import select_device


def main() -> None:
    """Print the most likely characters as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--kind",
        choices=("all", "digit", "letter"),
        default="all",
        help="Restrict candidates when the field type is known",
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    args = parser.parse_args()
    try:
        model = load_model(args.checkpoint, select_device(args.device))
        with Image.open(args.image) as image:
            predictions = predict(model, image, args.top_k, kind=args.kind)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(predictions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
