"""Train the clean baseline or resume from an epoch-boundary checkpoint."""

import argparse
from pathlib import Path

from ml_project.crnn_training import train_crnn
from ml_project.line_runs import training_arguments


def main() -> None:
    """Run training with an explicitly chosen epoch budget and new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    args, config = training_arguments(parser, "configs/crnn.json")
    history = train_crnn(
        config, args.output, archive=args.archive, processed=args.processed,
        resume=args.resume,
    )
    for row in history:
        print(f"Epoch {row['epoch']}: validation CER {row['val']['cer']:.4f}")
    print(args.output)


if __name__ == "__main__":
    main()
