"""Recognize a single line or a single-column handwritten page."""

import argparse
import pickle
from dataclasses import asdict
from pathlib import Path

from ml_project.line_inference import DEFAULT_MAX_PIXELS, DEFAULT_MAX_WIDTH, LineRecognizer
from ml_project.line_runs import sha256
from ml_project.page_inference import recognize_page, save_line, save_page
from ml_project.segmentation import SegmentationConfig


def main() -> None:
    """Select the inference mode and write results into a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("line", "page"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dae-checkpoint", type=Path)
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    parser.add_argument("--polarity", choices=("auto", "dark-on-light", "light-on-dark"), default="auto")
    parser.add_argument("--threshold", type=int, help="Explicit grayscale threshold for page mode")
    parser.add_argument("--min-ink-fraction", type=float, default=0.002)
    parser.add_argument("--fragment-gap-fraction", type=float, default=0.015)
    parser.add_argument("--min-height-fraction", type=float, default=0.012)
    parser.add_argument("--padding-fraction", type=float, default=0.012)
    parser.add_argument("--smoothing-radius", type=int, default=1)
    args = parser.parse_args()
    if args.restore != (args.dae_checkpoint is not None):
        parser.error("--restore and --dae-checkpoint must be provided together")
    try:
        recognizer = LineRecognizer.from_checkpoints(
            args.checkpoint, dae_checkpoint=args.dae_checkpoint, device=args.device,
            max_width=args.max_width,
        )
        options = {"polarity": args.polarity, "max_pixels": args.max_pixels}
        metadata = {
            **options, "device": str(recognizer.device), "max_width": args.max_width,
            "checkpoint_sha256": sha256(args.checkpoint),
            "dae_sha256": sha256(args.dae_checkpoint) if args.restore else None,
        }
        if args.mode == "line":
            save_line(args.output, recognizer.recognize(args.input, **options), metadata=metadata)
        else:
            config = SegmentationConfig(
                args.threshold, args.min_ink_fraction, args.fragment_gap_fraction,
                args.min_height_fraction, args.padding_fraction, args.smoothing_radius,
            )
            page = recognize_page(args.input, recognizer, segmentation=config, **options)
            save_page(args.output, page, metadata={**metadata, "segmentation": asdict(config)})
            print(f"Detected {len(page.lines)} line(s)")
    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        parser.exit(2, f"Recognition failed: {exc}\n")
    print(args.output)


if __name__ == "__main__":
    main()
