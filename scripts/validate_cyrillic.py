"""Validate train, val and test splits of the Cyrillic Handwriting Dataset."""

import argparse
from pathlib import Path

from ml_project.validate_cyrillic import validate_dataset


def main() -> int:
    """Print all validation issues and return a nonzero status on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/archive"))
    reports = validate_dataset(parser.parse_args().root)
    for split, report in reports.items():
        print(
            f"{split}: {report.readable}/{report.images} readable images, "
            f"{report.annotations} nonempty annotations, "
            f"{len(report.errors)} errors, {len(report.warnings)} warnings"
        )
        for error in report.errors:
            print(f"  {error}")
        for warning in report.warnings:
            print(f"  WARNING: {warning}")
    return int(any(report.errors for report in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())
