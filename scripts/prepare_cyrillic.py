"""Create or independently regenerate Cyrillic handwriting manifests."""

import argparse
from pathlib import Path

from ml_project.prepare_cyrillic import prepare_cyrillic


def main() -> None:
    """Prepare a fresh output directory or compare all generated files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/cyrillic"))
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild and compare without replacing files",
    )
    args = parser.parse_args()
    summary = prepare_cyrillic(
        Path("data/archive"), Path("docs"), args.output, verify=args.verify
    )
    for split, info in summary["splits"].items():
        print(
            split, info["before"]["rows"], "->", info["after"]["rows"], info["excluded"]
        )
    print("Verified" if args.verify else "Created", args.output)


if __name__ == "__main__":
    main()
