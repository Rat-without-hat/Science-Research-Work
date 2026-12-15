"""Offline regression tests for handwriting audits and review decisions."""

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image, ImageFilter

from ml_project import cyrillic_audit as audit
from ml_project import cyrillic_audit_plots as plots


def test_alpha_compositing_and_actual_file_type(tmp_path):
    rgba, white, jpeg = [tmp_path / f"{n}.png" for n in ("rgba", "white", "jpeg")]
    Image.new("RGBA", (4, 3), (0, 0, 0, 0)).save(rgba)
    Image.new("RGB", (4, 3), "white").save(white)
    Image.new("RGB", (4, 3), "white").save(jpeg, format="JPEG")
    a, b, c = map(audit.image_metrics, (rgba, white, jpeg))
    assert a["alpha_info"] and a["transparent"]
    assert a["pixel_sha256"] == b["pixel_sha256"]
    assert a["brightness"] == 255 and a["contrast"] == 0
    assert a["noise"] == b["laplacian_var"] == 0
    assert not c["alpha_info"] and c["format"] == "JPEG"


def test_resolution_and_texture(tmp_path):
    path = tmp_path / "img1.png"
    Image.new("L", (2, 4)).save(path)
    with pytest.raises(ValueError, match="3x3"):
        audit.image_metrics(path)
    pixels = np.random.default_rng(42).integers(0, 256, (32, 32), dtype=np.uint8)
    image = Image.fromarray(pixels)
    image.save(path)
    sharp = audit.image_metrics(path)
    image.filter(ImageFilter.GaussianBlur(radius=2)).save(path)
    smooth = audit.image_metrics(path)
    assert sharp["laplacian_var"] > smooth["laplacian_var"]
    assert sharp["noise"] > smooth["noise"]


def test_weighted_pixel_moments():
    values = [[0, 2], [4, 4, 4, 4]]
    images = [
        dict(width=len(x), height=1, brightness=np.mean(x), contrast=np.std(x))
        for x in values
    ]
    all_pixels = np.concatenate(values)
    assert audit.pixel_moments(images) == pytest.approx(
        (all_pixels.mean(), all_pixels.std())
    )


def test_case_space_and_unseen_counts():
    alphabet = {"А", "Б", " "}
    rows = audit.character_counts([{"text": "АА "}, {"text": "а А"}], alphabet)
    counts = {r["char"]: r for r in rows}
    assert counts["А"]["count"] == 3 and counts["А"]["lines"] == 2
    assert counts["Б"]["count"] == 0
    assert counts[" "]["count"] == 2
    assert not counts["а"]["in_train"] and counts["а"]["in_project"]
    assert sum(r["share"] for r in rows) == pytest.approx(1)


def test_duplicate_labels_and_shapes(tmp_path):
    images = [
        dict(filename=f"item{i}", width=w, height=h, pixel_sha256="same")
        for i, (w, h) in enumerate([(3, 4)] * 3 + [(4, 3)] * 2)
    ]
    rows = [
        dict(**image, text=t) for image, t in zip(images, ["а", "а", "а ", "б", "б"])
    ]
    summary = audit.duplicate_report(rows, images, tmp_path)
    assert summary == dict(
        unique=2,
        duplicate_groups=2,
        duplicate_rows=5,
        extra_rows=3,
        conflict_groups=1,
        conflict_rows=3,
    )
    conflicts = audit.read_csv(tmp_path / "conflicts.csv")
    assert [r["text"] for r in conflicts] == ["а", "а", "а "]
    assert sum(float(r["group_weight"]) for r in conflicts) == pytest.approx(1)
    with pytest.raises(ValueError, match="Mismatched"):
        audit.duplicate_report(rows, images[::-1], tmp_path)
    audit.duplicate_report(rows[:1], images[:1], tmp_path)
    assert audit.read_csv(tmp_path / "conflicts.csv") == []


def test_orientation_is_selective_and_hash_bound(tmp_path):
    records, review = [], []
    for i, action in enumerate(("cw", "ccw", "keep", "uncertain")):
        path = tmp_path / f"{i}.png"
        Image.new("L", (4, 32)).save(path)
        records.append(
            dict(filename=path.name, width=4, height=32, ctc_min=3, text="аа")
        )
        review.append(
            dict(
                filename=path.name,
                split=tmp_path.name,
                rotation=action,
                check_text=0,
                file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    summary = audit.orientation_report(tmp_path, records, review, 32, 2, tmp_path)
    assert [r["failed"] for r in summary] == [4, 0, 2]
    assert [r["rotated"] for r in summary] == [0, 4, 2]
    with pytest.raises(ValueError, match="inventory"):
        audit.orientation_report(tmp_path, records, review[:3], 32, 2, tmp_path)
    review[0]["file_sha256"] = "stale"
    with pytest.raises(ValueError, match="out of date"):
        audit.orientation_report(tmp_path, records, review, 32, 2, tmp_path)


def test_check_inputs(tmp_path):
    folder = tmp_path / "artifacts/cyrillic-eda"
    tsv = tmp_path / "data/archive/train.tsv"
    tsv.parent.mkdir(parents=True)
    tsv.write_text("a.png\tА", encoding="utf-8")
    path = folder / "train/samples.csv"
    audit.save_csv(path, [{"filename": "a.png"}])
    info = {
        "tsv_sha256": hashlib.sha256(tsv.read_bytes()).hexdigest(),
        "samples_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (folder / "manifest.json").write_text(json.dumps({"splits": {"train": info}}))
    assert audit.samples(tmp_path, "train") == [{"filename": "a.png"}]
    tsv.write_text("a.png\tБ", encoding="utf-8")
    with pytest.raises(ValueError, match="rerun"):
        audit.samples(tmp_path, "train")


def test_quality_report_and_plots(tmp_path):
    path = tmp_path / "abc123.png"
    Image.new("L", (8, 4), "white").save(path)
    rows = [dict(filename=path.name, width=8, height=4, chars=1, margin=3, text="а")]
    images = audit.quality_report(tmp_path, rows, tmp_path)
    sources = audit.read_csv(tmp_path / "sources.csv")
    assert sources[0]["prefix"] == "abc"
    assert sources[0]["count"] == "1"
    for fig in (
        plots.quality_distributions(images, sources, "train"),
        plots.frequencies(audit.character_counts(rows, {"а"}), "train"),
        plots.contact_sheet(tmp_path, [(path.name, "Тест", "cw")], "Test"),
    ):
        fig.canvas.draw()
        plt.close(fig)
    with pytest.raises(ValueError, match="size changed"):
        audit.measure_split(tmp_path, [dict(rows[0], height=6)])
