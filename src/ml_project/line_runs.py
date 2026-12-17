"""Shared provenance, safe checkpoint I/O and settings for line experiments."""

import hashlib
import json
import math
import platform
import subprocess
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .utils import select_device


def sha256(path: Path) -> str:
    """Fingerprint a file without retaining it in memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest_hashes(processed: Path, *splits: str) -> dict[str, str]:
    """Fingerprint the alphabet and the manifests used by a run."""
    return {
        name: sha256(processed / name)
        for name in ("alphabet.json", *(f"{split}.csv" for split in splits))
    }


def provenance(device: torch.device) -> dict:
    """Record versions and both committed and working-tree code identities."""
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    digest = hashlib.sha256()
    for folder in ("src/ml_project", "scripts"):
        for path in sorted((root / folder).glob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    return {
        "git_commit": revision,
        "code_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("torch", "torchvision", "numpy", "pillow", "matplotlib")
        },
        "device": str(device),
        "threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
        "hardware": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor()
        ),
    }


def run_device(name: str) -> torch.device:
    """Resolve auto or reject an explicitly requested unavailable device."""
    if name not in ("cpu", "cuda", "mps", "auto"):
        raise ValueError(f"Unknown device: {name}")
    device = select_device(name)
    if name not in ("auto", device.type):
        raise ValueError(f"Requested device is unavailable: {name}")
    return device


def save_checkpoint(path: Path, payload: dict) -> None:
    """Replace a checkpoint atomically inside the already reserved run."""
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
        torch.save(payload, stream)
        stream.close()
        Path(stream.name).replace(path)


def read_checkpoint(path: Path, architecture: str) -> dict:
    """Load tensor and primitive state only, validating the schema marker."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != 1
        or payload.get("architecture") != architecture
        or not isinstance(payload.get("weights"), dict)
    ):
        raise ValueError(f"Expected a version 1 {architecture} checkpoint: {path}")
    return payload


@dataclass(frozen=True)
class LineTrainingConfig:
    """Settings common to separately trained line models."""

    epochs: int
    seed: int = 42
    batch_size: int = 32
    learning_rate: float = 0.001
    clip_norm: float = 5.0
    patience: int = 5
    workers: int = 0
    device: str = "auto"
    train_limit: int | None = None
    val_limit: int | None = None

    def __post_init__(self) -> None:
        for value in (self.epochs, self.batch_size, self.patience):
            if type(value) is not int or value < 1:
                raise ValueError("epochs, batch_size and patience must be positive")
        for value in (self.train_limit, self.val_limit):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Split limits must be positive")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid seed")
        if type(self.workers) is not int or self.workers < 0:
            raise ValueError("workers must be a nonnegative integer")
        for value in (self.learning_rate, self.clip_norm):
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("learning_rate and clip_norm must be finite and positive")

    @property
    def kind(self) -> str:
        """Distinguish a pipeline pilot from a limited training budget."""
        if self.val_limit is not None:
            return "pilot"
        if self.train_limit is not None:
            return "limited_train"
        return "research"


def training_arguments(
    parser: ArgumentParser, default_config: str
) -> tuple[Namespace, LineTrainingConfig]:
    """Read shared training CLI flags and merge overrides into JSON settings."""
    parser.add_argument("--config", type=Path, default=Path(default_config))
    parser.add_argument("--archive", type=Path, default=Path("data/archive"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed/cyrillic"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("epochs", "device", "train_limit", "val_limit"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if "epochs" not in config:
        parser.error("specify an epoch budget in --epochs or the configuration")
    try:
        settings = LineTrainingConfig(**config)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    return args, settings
