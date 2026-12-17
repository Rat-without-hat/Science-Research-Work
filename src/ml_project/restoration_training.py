"""Train a single restoration model, selecting by frozen CRNN validation CER."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from .autoencoder import DAE_ARCHITECTURE, LineAutoencoder, squared_error_sums
from .crnn import CRNN
from .cyrillic_data import LineBatch, TextCodec, make_loaders
from .decoding import ctc_greedy_decode
from .degradations import CONDITIONS, count_conditions, degrade_batch, protocol
from .line_checkpoints import load_crnn
from .line_runs import (
    LineTrainingConfig, manifest_hashes, provenance, run_device, save_checkpoint, sha256,
)
from .metrics import MetricAccumulator, score_line
from .prepare_cyrillic import HEIGHT
from .recognition import source_index
from .restoration_examples import save_example
from .utils import seed_all, write_json


def _train_epoch(
    model: LineAutoencoder,
    loader: DataLoader[LineBatch],
    source_ids: dict[str, str],
    optimizer: torch.optim.Optimizer,
    config: LineTrainingConfig,
    device: torch.device,
    epoch: int,
) -> dict:
    model.train()
    start = perf_counter()
    counts = Counter()
    total_error, total_pixels = 0.0, 0
    for batch in loader:
        pairs = degrade_batch(batch, source_ids, split="train", seed=config.seed, epoch=epoch)
        original = batch.images.to(device)
        restored = model(pairs.images.to(device), batch.widths)
        errors, pixels = squared_error_sums(restored, original, batch.widths)
        size = pixels.sum().item()
        loss = errors.sum() / size
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite masked restoration loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        total_error += errors.detach().sum().item()
        total_pixels += size
        counts.update(count_conditions(pairs.records))
    return {
        "mse": total_error / total_pixels, "pixels": total_pixels,
        "conditions": dict(counts), "steps": len(loader), "seconds": perf_counter() - start,
    }


@torch.inference_mode()
def _validation(
    model: LineAutoencoder,
    recognizer: CRNN,
    codec: TextCodec,
    loader: DataLoader[LineBatch],
    source_ids: dict[str, str],
    device: torch.device,
    seed: int,
) -> tuple[dict, list]:
    model.eval()
    metrics = {condition.id: MetricAccumulator() for condition in CONDITIONS}
    degraded_metrics = MetricAccumulator()
    restored_error = Counter()
    input_error = Counter()
    pixels = Counter()
    sample_ids = set(sorted(source_ids.values())[:3])
    examples = []
    start = perf_counter()
    for batch in loader:
        original = batch.images.to(device)
        for condition in CONDITIONS:
            key = condition.id
            pairs = degrade_batch(batch, source_ids, split="val", seed=seed, condition=condition)
            inputs = pairs.images.to(device)
            restored = model(inputs, batch.widths)
            predictions = ctc_greedy_decode(
                recognizer(restored, batch.input_lengths), batch.input_lengths, codec
            )
            restored_sse, valid = squared_error_sums(restored, original, batch.widths)
            degraded_sse, _ = squared_error_sums(inputs, original, batch.widths)
            restored_error[key] += restored_sse.sum().item()
            input_error[key] += degraded_sse.sum().item()
            pixels[key] += valid.sum().item()
            for i, (record, prediction) in enumerate(zip(pairs.records, predictions, strict=True)):
                score = score_line(record.reference, prediction)
                metrics[key].add_score(score)
                if key != "clean":
                    degraded_metrics.add_score(score)
                if record.source_id in sample_ids:
                    width = int(batch.widths[i])
                    images = tuple(tensor[i, ..., :width].cpu().clone()
                                   for tensor in (original, inputs, restored))
                    examples.append((images, {**asdict(record), "prediction": prediction}))
    report = {
        "seconds": perf_counter() - start,
        "degraded_cer": degraded_metrics.compute().cer,
        "conditions": {
            key: {
                **asdict(accumulator.compute()), "pixels": pixels[key],
                "restored_mse": restored_error[key] / pixels[key],
                "degraded_mse": input_error[key] / pixels[key],
            }
            for key, accumulator in metrics.items()
        },
    }
    return report, examples


def train_autoencoder(
    config: LineTrainingConfig,
    output: Path,
    *,
    archive: Path,
    processed: Path,
    crnn_checkpoint: Path,
) -> list[dict]:
    """Fit on train pairs and select a checkpoint by CER over degraded val pairs."""
    device = run_device(config.device)
    seed_all(config.seed)
    loaders = make_loaders(
        archive=archive, processed=processed, splits=("train", "val"),
        limits={"train": config.train_limit, "val": config.val_limit},
        batch_size=config.batch_size, num_workers=config.workers,
        pin_memory=device.type == "cuda", seed=config.seed,
    )
    if any(len(loader.dataset) == 0 for loader in loaders.values()):
        raise ValueError("Cannot train on empty train or validation splits")
    sources = {split: source_index(loader.dataset) for split, loader in loaders.items()}
    hashes = manifest_hashes(processed, "train", "val")
    recognizer, codec, crnn = load_crnn(crnn_checkpoint, device)
    if crnn.get("manifests") != hashes or codec.mapping() != TextCodec(
        processed / "alphabet.json"
    ).mapping():
        raise ValueError("CRNN checkpoint and training manifests differ")
    if any(crnn["config"][key] != getattr(config, key) for key in ("seed", "train_limit")):
        raise ValueError("DAE and CRNN must use the same seeded training sources")
    crnn_hash = sha256(crnn_checkpoint)
    model = LineAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    kind = "pilot" if crnn.get("kind") == "pilot" else config.kind
    settings = {**asdict(config), "degradations": protocol()}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", settings)
    write_json(output / "metadata.json", {
        **provenance(device), "manifests": hashes, "seed": config.seed, "kind": kind,
        "crnn_checkpoint": str(crnn_checkpoint), "crnn_sha256": crnn_hash,
        "selection_rule": "minimum pooled CER on the six degraded validation conditions",
    })
    history = []
    best_cer, best_epoch = float("inf"), 0
    for index in range(config.epochs):
        loaders["train"].batch_sampler.set_epoch(index)
        train = _train_epoch(
            model, loaders["train"], sources["train"], optimizer, config, device, index
        )
        val, examples = _validation(
            model, recognizer, codec, loaders["val"], sources["val"], device, config.seed
        )
        epoch = index + 1
        history.append({"epoch": epoch, "train": train, "val": val})
        cer = val["degraded_cer"]
        if cer is None:
            raise ValueError("Undefined degraded validation CER")
        checkpoint = {
            "schema": 1, "architecture": DAE_ARCHITECTURE, "height": HEIGHT,
            "white": 1.0, "weights": model.state_dict(), "config": settings,
            "manifests": hashes, "epoch": epoch, "val_cer": cer, "kind": kind,
            "crnn_sha256": crnn_hash,
        }
        if cer < best_cer:
            best_cer, best_epoch = cer, epoch
            save_checkpoint(output / "best.pt", checkpoint)
            for images, record in examples:
                directory = output / "examples" / f"epoch-{epoch}"
                save_example(
                    directory / record["source_id"] / record["condition_id"], images, record
                )
        save_checkpoint(output / "last.pt", checkpoint)
        write_json(output / "history.json", history)
        if epoch - best_epoch >= config.patience:
            break
    return history
