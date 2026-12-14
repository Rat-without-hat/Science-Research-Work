"""Train comparable architectures and select a checkpoint on validation data."""

import hashlib
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import ALPHABET, IMAGE_SIZE, Config
from .data import Characters, load_datasets
from .evaluation import evaluate
from .inference import FORMAT_VERSION, TASK, load_model
from .models import CharacterCNN
from .utils import seed_all, select_device, write_json


def _train_epoch(
    model: CharacterCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict:
    model.train()
    loss_sum = correct = count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        count += len(labels)
    return {"loss": loss_sum / count, "accuracy": correct / count}


def train(
    cfg: Config,
    depth: int,
    datasets: dict[str, Characters],
    directory: Path,
    device: torch.device,
) -> dict:
    """Train one architecture and retain the best validation macro-F1."""
    directory.mkdir()
    seed_all(cfg.seed)
    model = CharacterCNN(depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        datasets["train"], cfg.batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(datasets["val"], cfg.batch_size)
    history = []
    best = None
    for epoch in range(1, cfg.epochs + 1):
        train_scores = _train_epoch(model, train_loader, optimizer, device)
        val = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train": train_scores,
            "val": val,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(row)
        scheduler.step()
        if best is None or val["macro_f1"] > best["val"]["macro_f1"]:
            best = row
            torch.save(
                {
                    "format_version": FORMAT_VERSION,
                    "task": TASK,
                    "alphabet": ALPHABET,
                    "image_size": IMAGE_SIZE,
                    "depth": depth,
                    "epoch": epoch,
                    "val": val,
                    "state_dict": model.state_dict(),
                },
                directory / "best.pt",
            )
        write_json(directory / "history.json", history)
        print(
            f"CNN-{depth} epoch {epoch}: train loss {train_scores['loss']:.4f}, "
            f"val F1 {val['macro_f1']:.4f}",
            flush=True,
        )
    return {
        "depth": depth,
        "parameters": sum(p.numel() for p in model.parameters()),
        "epoch": best["epoch"],
        "val": best["val"],
    }


def _revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def run_experiment(cfg: Config, output: Path) -> dict:
    """Compare CNNs, reload the winner, then evaluate it on the held-out test."""
    device = select_device(cfg.device)
    if output.exists():
        raise FileExistsError(f"Choose a new experiment directory: {output}")
    datasets = load_datasets(cfg)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", asdict(cfg))
    metadata = {
        "git_commit": _revision(),
        "source_sha256": _source_hash(),
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "splits": {
            key: {"count": len(data), "sha256": data.fingerprint()}
            for key, data in datasets.items()
        },
    }
    write_json(output / "metadata.json", metadata)
    results = [
        train(cfg, depth, datasets, output / f"cnn{depth}", device)
        for depth in cfg.depths
    ]
    winner = max(results, key=lambda row: row["val"]["macro_f1"])
    path = f"cnn{winner['depth']}/best.pt"
    model = load_model(output / path, device)
    test_loader = DataLoader(datasets["test"], cfg.batch_size)
    test = evaluate(model, test_loader, device, detailed=True)
    write_json(output / "test.json", test)
    summary = {
        "experiments": results,
        "checkpoint": path,
        "test": {k: test[k] for k in ("accuracy", "macro_f1", "loss")},
    }
    write_json(output / "summary.json", summary)
    return summary
