import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


import pytest

from ml_project.experiments import compare_models


def test_train_checkpoint_paired_comparison(tmp_path, line_manifests, trained_lines):
    archive, processed = line_manifests
    crnn, dae, _ = trained_lines
    options = {
        "archive": archive, "processed": processed, "crnn_checkpoint": crnn / "best.pt",
        "dae_checkpoint": dae / "best.pt", "device_name": "cpu", "batch_size": 2,
    }
    val = tmp_path / "val"
    summary = compare_models(output=val, **options)
    assert len(summary["rows"]) == 14
    assert all(row["num_samples"] == 2 for row in summary["rows"])
    assert summary["rows"][0]["mse"] == 0
    first = (val / "predictions.jsonl").read_text(encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    repeat = tmp_path / "repeat"
    result = subprocess.run(
        [
            sys.executable, str(root / "scripts" / "compare_models.py"),
            "--archive", str(archive), "--processed", str(processed),
            "--crnn-checkpoint", str(crnn / "best.pt"), "--dae-checkpoint", str(dae / "best.pt"),
            "--output", str(repeat), "--batch-size", "2", "--device", "cpu",
        ],
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True, text=True, check=True,
    )
    assert "2 sources x 14" in result.stdout
    assert first == (repeat / "predictions.jsonl").read_text(encoding="utf-8")
    keys = Counter()
    pairs = defaultdict(list)
    for row in map(json.loads, first.splitlines()):
        key = row["source_id"], row["condition_id"]
        keys[key + (row["mode"],)] += 1
        pairs[key].append((row["reference"], row["seed"], row["width"]))
    assert len(keys) == 28 and all(count == 1 for count in keys.values())
    assert all(left == right for left, right in pairs.values())
    with pytest.raises(ValueError, match="completed validation"):
        compare_models(output=tmp_path / "rejected", split="test", **options)
    with pytest.raises(ValueError, match="differ from Validation"):
        compare_models(output=tmp_path / "rejected", split="test",
                       seed=999, validated_run=val, **options)
    test = compare_models(output=tmp_path / "test", split="test", validated_run=val, **options)
    assert test["split"] == "test" and test["source_count"] == 2
