"""Train the clean Cyrillic CRNN, choosing checkpoints using validation CER."""

from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .crnn import CRNN
from .cyrillic_data import LineBatch, TextCodec, make_loaders
from .decoding import ctc_greedy_decode
from .line_checkpoints import CRNN_ARCHITECTURE, checkpoint_codec
from .line_runs import (
    LineTrainingConfig,
    manifest_hashes,
    provenance,
    read_checkpoint,
    run_device,
    save_checkpoint,
)
from .metrics import MetricAccumulator
from .prepare_cyrillic import HEIGHT, STRIDE
from .utils import seed_all, write_json


def ctc_loss(
    logits: Tensor, batch: LineBatch, codec: TextCodec, criterion: nn.CTCLoss
) -> Tensor:
    """Validate CTC alignment including repeats, and reject non-finite losses."""
    lengths = batch.input_lengths.cpu()
    target_lengths = batch.target_lengths.cpu()
    targets = batch.targets.cpu()
    if (
        not torch.equal(lengths, batch.widths.cpu() // STRIDE)
        or lengths.shape != (logits.size(1),)
        or target_lengths.shape != lengths.shape
        or (lengths < 1).any()
        or (lengths > logits.size(0)).any()
        or (target_lengths < 1).any()
        or target_lengths.sum().item() != targets.numel()
        or ((targets <= codec.blank) | (targets >= codec.num_classes)).any()
    ):
        raise ValueError("Invalid CTC widths, lengths or target IDs")
    for name, steps, target in zip(
        batch.filenames, lengths.tolist(), targets.split(target_lengths.tolist()),
        strict=True,
    ):
        required = target.numel() + int((target[1:] == target[:-1]).sum())
        if steps < required:
            raise ValueError(f"Impossible CTC alignment for {name}: {steps} < {required}")

    # Keep lengths on CPU. MPS uses CPU CTC with autograd through the device copy.
    log_probs = logits.cpu() if logits.device.type == "mps" else logits
    loss = criterion(
        log_probs.log_softmax(dim=2), targets.to(log_probs.device), lengths, target_lengths
    )
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite CTC loss in {batch.filenames}")
    return loss


def _epoch(
    model: CRNN,
    loader: DataLoader[LineBatch],
    codec: TextCodec,
    device: torch.device,
    clip_norm: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    model.train(optimizer is not None)
    criterion = nn.CTCLoss(blank=codec.blank, zero_infinity=False)
    metrics = MetricAccumulator()
    loss_sum = 0.0
    samples = 0
    start = perf_counter()
    with torch.inference_mode(optimizer is None):
        for batch in loader:
            logits = model(batch.images.to(device), batch.input_lengths)
            loss = ctc_loss(logits, batch, codec, criterion)
            if optimizer is None:
                texts = ctc_greedy_decode(logits, batch.input_lengths, codec)
                metrics.update_batch(batch.texts, texts)
            else:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
                optimizer.step()
            samples += len(batch.texts)
            loss_sum += loss.item() * len(batch.texts)
    if not samples:
        raise ValueError("Cannot run CTC on an empty split")
    return {
        "loss": loss_sum / samples, "seconds": perf_counter() - start,
        "steps": len(loader), "samples": samples,
        **(asdict(metrics.compute()) if optimizer is None else {}),
    }


def train_crnn(
    config: LineTrainingConfig,
    output: Path,
    *,
    archive: Path,
    processed: Path,
    resume: Path | None = None,
) -> list[dict]:
    """Fit CRNN using train/val only and preserve parent runs on resume."""
    device = run_device(config.device)
    seed_all(config.seed)
    loaders = make_loaders(
        archive=archive, processed=processed, splits=("train", "val"),
        limits={"train": config.train_limit, "val": config.val_limit},
        batch_size=config.batch_size, num_workers=config.workers,
        pin_memory=device.type == "cuda", seed=config.seed,
    )
    codec = TextCodec(processed / "alphabet.json")
    model = CRNN(codec.num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    hashes = manifest_hashes(processed, "train", "val")
    environment = provenance(device)
    common = {
        "schema": 1, "architecture": CRNN_ARCHITECTURE, "height": HEIGHT,
        "stride": STRIDE, "num_classes": codec.num_classes, "alphabet": codec.mapping(),
        "manifests": hashes, "config": asdict(config), "kind": config.kind,
    }
    history = []
    best = None
    if resume is not None:
        previous = read_checkpoint(resume, CRNN_ARCHITECTURE)
        old_config = dict(previous.get("config", {}))
        old_config["epochs"] = config.epochs
        old_config["device"] = config.device
        if (
            checkpoint_codec(previous).mapping() != codec.mapping()
            or previous.get("manifests") != hashes
            or old_config != asdict(config)
            or previous.get("device") != str(device)
            or "optimizer" not in previous
            or "best" not in previous
        ):
            raise ValueError("Resume requires compatible last.pt, settings and manifests")
        history = previous["history"]
        best = previous["best"]
        model.load_state_dict(previous["weights"])
        optimizer.load_state_dict(previous["optimizer"])
    if config.epochs <= len(history):
        raise ValueError("--epochs must exceed the completed epochs")
    if best is not None and len(history) - best["epoch"] >= config.patience:
        raise ValueError("The previous run already reached its early stopping limit")

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", asdict(config))
    write_json(output / "metadata.json", {
        **environment, "seed": config.seed, "manifests": hashes, "kind": config.kind,
        "resume": str(resume) if resume is not None else None,
    })
    if best is not None:
        save_checkpoint(output / "best.pt", {**common, **best})
    for index in range(len(history), config.epochs):
        seed_all((config.seed + index) % 2**32)
        loaders["train"].batch_sampler.set_epoch(index)
        train = _epoch(model, loaders["train"], codec, device, config.clip_norm, optimizer)
        val = _epoch(model, loaders["val"], codec, device, config.clip_norm)
        cer = val["cer"]
        if cer is None or not isfinite(cer):
            raise ValueError("Validation CER is undefined")
        epoch = index + 1
        history.append({
            "epoch": epoch, "train": train, "val": val,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if best is None or cer < best["val_cer"]:
            best = {
                "weights": {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()},
                "epoch": epoch, "val_cer": cer,
            }
            save_checkpoint(output / "best.pt", {**common, **best})
        save_checkpoint(output / "last.pt", {
            **common, "weights": model.state_dict(), "epoch": epoch,
            "history": history, "best": best, "optimizer": optimizer.state_dict(),
            "device": str(device),
        })
        write_json(output / "history.json", history)
        if epoch - best["epoch"] >= config.patience:
            break
    return history
