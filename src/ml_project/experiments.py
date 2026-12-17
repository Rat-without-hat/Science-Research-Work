"""Paired evaluation of one frozen CRNN with and without line restoration."""

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .autoencoder import load_dae, squared_error_sums
from .cyrillic_data import make_loaders
from .decoding import ctc_greedy_decode
from .degradations import CONDITIONS, degrade_batch, protocol
from .line_checkpoints import load_crnn
from .line_runs import manifest_hashes, provenance, run_device, sha256
from .metrics import MetricAccumulator
from .recognition import RecognitionRecord, recognition_records, source_index, write_jsonl
from .restoration_examples import save_example
from .utils import write_json

MODES = ("baseline", "restoration")
RATES = ("cer", "wer", "exact_match_accuracy")


@dataclass(frozen=True, slots=True)
class ComparisonRecord(RecognitionRecord):
    """Scored line extended with the comparison protocol and geometry."""

    split: str
    condition_id: str
    mode: str
    seed: int
    sigma: float
    divisor: int
    reduced_width: int
    reduced_height: int
    width: int
    input_length: int
    valid_pixels: int
    squared_error: float


def _difference(left: float | None, right: float | None, direction: int) -> float | None:
    if left is None or right is None:
        return None
    return direction * (left - right)


def _table(groups: dict, distortion: Counter, pixels: Counter) -> list[dict]:
    rates = {key: asdict(acc.compute()) for key, acc in groups.items()}
    clean = rates["clean", "baseline"]
    rows = []
    for condition in CONDITIONS:
        key = condition.id
        baseline = rates[key, "baseline"]
        restored = rates[key, "restoration"]
        for mode in MODES:
            pair = key, mode
            row = {
                "condition_id": key, "mode": mode, "sigma": condition.sigma,
                "relative_resolution": 1 / condition.divisor, **rates[pair],
                "valid_pixels": pixels[pair], "squared_error": distortion[pair],
                "mse": distortion[pair] / pixels[pair],
            }
            for rate in RATES:
                sign = -1 if rate == "exact_match_accuracy" else 1
                row[f"degradation_cost_{rate}"] = _difference(baseline[rate], clean[rate], sign)
                row[f"restoration_gain_{rate}"] = _difference(baseline[rate], restored[rate], sign)
            rows.append(row)
    return rows


def _confirm_protocol(validation: Path | None, definition: dict, environment: dict) -> None:
    if validation is None:
        raise ValueError("Test requires --validated-run from a completed validation comparison")
    path = validation / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    summary = json.loads((validation / "summary.json").read_text(encoding="utf-8"))
    recorded = json.loads((validation / "metadata.json").read_text(encoding="utf-8"))
    match = ("code_sha256", "python", "device", "packages", "threads", "cuda")
    if (
        config != {"split": "val", "protocol": definition}
        or summary.get("config_sha256") != sha256(path)
        or len(summary.get("rows", [])) != len(CONDITIONS) * len(MODES)
        or any(recorded.get(key) != environment[key] for key in match)
    ):
        raise ValueError("Test settings, checkpoints or environment differ from Validation")


def compare_models(
    *,
    archive: Path,
    processed: Path,
    crnn_checkpoint: Path,
    dae_checkpoint: Path,
    output: Path,
    split: str = "val",
    seed: int = 42,
    device_name: str = "auto",
    batch_size: int = 32,
    workers: int = 0,
    limit: int | None = None,
    validated_run: Path | None = None,
) -> dict:
    """Publish the matched 7×2 experiment, freezing the protocol on Validation."""
    if split not in ("val", "test"):
        raise ValueError("Comparison requires val or test")
    if limit is not None and limit < 1:
        raise ValueError("Split limit must be positive")
    device = run_device(device_name)
    recognizer, codec, crnn = load_crnn(crnn_checkpoint, device)
    dae, restoration = load_dae(dae_checkpoint, device)
    crnn_hash = sha256(crnn_checkpoint)
    hashes = manifest_hashes(processed, "train", "val")
    if (
        crnn.get("manifests") != hashes or restoration.get("manifests") != hashes
        or restoration.get("crnn_sha256") != crnn_hash
        or restoration.get("config", {}).get("degradations") != protocol()
    ):
        raise ValueError("Checkpoints, manifests or degradation recipes do not match")
    training_kinds = {crnn.get("kind"), restoration.get("kind")}
    if limit is not None or training_kinds - {"limited_train", "research"}:
        kind = "pilot"
    elif "limited_train" in training_kinds:
        kind = "limited_train"
    else:
        kind = "research"
    dataset_summary = json.loads((processed / "summary.json").read_text(encoding="utf-8"))
    prepared = dataset_summary["sha256"]
    if any(prepared.get(name) != digest for name, digest in hashes.items()):
        raise ValueError("Prepared manifest checksums differ from the dataset summary")
    definition = {
        "seed": seed, "batch_size": batch_size, "workers": workers, "limit": limit,
        "device": str(device), "crnn_sha256": crnn_hash,
        "dae_sha256": sha256(dae_checkpoint), "kind": kind,
        "manifests": {**hashes, "test.csv": prepared["test.csv"]},
        "degradations": protocol(),
    }
    environment = provenance(device)
    if split == "test":
        _confirm_protocol(validated_run, definition, environment)
        if sha256(processed / "test.csv") != prepared["test.csv"]:
            raise ValueError("Test manifest changed after preparation")
    loader = make_loaders(
        archive=archive, processed=processed, splits=(split,), limits={split: limit},
        batch_size=batch_size, num_workers=workers, seed=seed,
    )[split]
    sources = source_index(loader.dataset)
    expected = set(sources.values())
    if not expected:
        raise ValueError(f"Empty {split} split")
    example_ids = set(sorted(
        expected, key=lambda uid: hashlib.sha256(f"{seed}:{uid}".encode()).digest()
    )[:3])
    groups = {(c.id, mode): MetricAccumulator() for c in CONDITIONS for mode in MODES}
    coverage = {key: set() for key in groups}
    distortion, pixels = Counter(), Counter()
    val_examples = {}

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", {"split": split, "protocol": definition})
    write_json(output / "metadata.json", {
        **environment, "kind": kind, "crnn_checkpoint": str(crnn_checkpoint),
        "dae_checkpoint": str(dae_checkpoint), "seed": seed,
        "checkpoint_hashes": {"crnn": crnn_hash, "dae": definition["dae_sha256"]},
        "manifests": definition["manifests"],
        "validated_run": str(validated_run) if validated_run is not None else None,
    })

    def predictions():
        with torch.inference_mode():
            for batch in loader:
                original = batch.images.to(device)
                for condition in CONDITIONS:
                    pairs = degrade_batch(
                        batch, sources, seed=seed, split=split, condition=condition
                    )
                    inputs = pairs.images.to(device)
                    restored = dae(inputs, batch.widths)
                    branch_records = {}
                    for mode, images in zip(MODES, (inputs, restored), strict=True):
                        key = condition.id, mode
                        texts = ctc_greedy_decode(
                            recognizer(images, batch.input_lengths), batch.input_lengths, codec
                        )
                        records = recognition_records(batch, texts, source_ids=sources)
                        errors, counts = squared_error_sums(images, original, batch.widths)
                        branch_records[mode] = records
                        for i, (record, pair, error, count) in enumerate(zip(
                            records, pairs.records, errors.tolist(), counts.tolist(), strict=True
                        )):
                            uid = record.source_id
                            if uid != pair.source_id or record.reference != pair.reference:
                                raise ValueError("Comparison pair lost source or reference alignment")
                            if uid not in expected or uid in coverage[key]:
                                raise ValueError(f"Unexpected or duplicate source {uid} for {key}")
                            coverage[key].add(uid)
                            groups[key].add_score(record)
                            distortion[key] += error
                            pixels[key] += count
                            yield ComparisonRecord(
                                **asdict(record), split=split, condition_id=condition.id,
                                mode=mode, seed=pair.seed, sigma=pair.sigma, divisor=pair.divisor,
                                reduced_width=pair.reduced_width, reduced_height=pair.reduced_height,
                                width=int(batch.widths[i]), input_length=int(batch.input_lengths[i]),
                                valid_pixels=count, squared_error=error,
                            )
                    for i, pair in enumerate(pairs.records):
                        raw = branch_records["baseline"][i]
                        fixed = branch_records["restoration"][i]
                        gain = raw.char_errors - fixed.char_errors
                        selected = pair.source_id in example_ids
                        label = "improvement" if gain > 0 else "regression"
                        extreme = split == "val" and gain != 0 and (
                            label not in val_examples or abs(gain) > val_examples[label][0]
                        )
                        if selected or extreme:
                            width = int(batch.widths[i])
                            triplet = tuple(image[i, ..., :width].cpu().clone()
                                            for image in (original, inputs, restored))
                            details = {
                                **asdict(pair), "baseline": raw.prediction,
                                "restoration": fixed.prediction, "char_error_gain": gain,
                            }
                            if selected:
                                save_example(output / "examples" / pair.source_id / pair.condition_id,
                                             triplet, details)
                            if extreme:
                                val_examples[label] = abs(gain), triplet, details
            if any(seen != expected for seen in coverage.values()):
                raise ValueError("Incomplete paired comparison coverage")

    write_jsonl(output / "predictions.jsonl", predictions())
    for label, (_, images, info) in val_examples.items():
        save_example(output / "examples" / f"val-{label}", images, info)
    rows = _table(groups, distortion, pixels)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "kind": kind, "split": split, "source_count": len(expected), "rows": rows,
        "config_sha256": sha256(output / "config.json"),
        "dae_on_clean_delta": {
            rate: _difference(rows[1][rate], rows[0][rate], 1) for rate in RATES
        },
    }
    write_json(output / "summary.json", summary)
    return summary
