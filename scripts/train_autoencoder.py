"""Train a single DAE and validate it through a fixed CRNN checkpoint."""

import argparse
from pathlib import Path

from ml_project.line_runs import training_arguments
from ml_project.restoration_training import train_autoencoder


def main() -> None:
    """Train on generated pairs with an explicit epoch budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crnn-checkpoint", type=Path, required=True)
    args, config = training_arguments(parser, "configs/autoencoder.json")
    history = train_autoencoder(
        config, args.output, archive=args.archive, processed=args.processed,
        crnn_checkpoint=args.crnn_checkpoint,
    )
    for row in history:
        print(f"Epoch {row['epoch']}: degraded validation CER {row['val']['degraded_cer']:.4f}")
    print(args.output)


if __name__ == "__main__":
    main()
