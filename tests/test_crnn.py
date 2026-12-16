"""CRNN shape, sequence, CTC and local manifest integration checks."""

import os
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from ml_project.crnn import CRNN
from ml_project.cyrillic_data import (
    LineBatch,
    LineSample,
    TextCodec,
    collate_fn,
    make_loaders,
)
from ml_project.utils import write_json


@pytest.fixture
def codec(tmp_path: Path) -> TextCodec:
    path = tmp_path / "alphabet.json"
    write_json(path, dict(source="train", blank=0, char_to_id={"а": 1, "б": 2}))
    return TextCodec(path)


@pytest.fixture
def batch(codec: TextCodec) -> LineBatch:
    # Unsorted lengths, a tie and a repeated target at the exact CTC limit.
    lines = [(11, "ааа"), (18, "аб"), (6, "б"), (10, "ба")]
    return collate_fn(
        [
            LineSample(
                torch.rand(1, 32, width),
                torch.tensor(codec.encode(text)),
                text,
                f"{width}.png",
            )
            for width, text in lines
        ]
    )


@pytest.mark.parametrize("width", [2, 3, 32, 33, 95, 480])
@torch.inference_mode()
def test_single_line_shapes(width: int) -> None:
    model = CRNN(num_classes=7).eval()
    images = torch.rand(1, 1, 32, width)
    lengths = model.output_lengths(torch.tensor([width]))
    steps = width // 2
    assert lengths.tolist() == [steps]
    features = images
    for block, channels, height in zip(
        model.cnn.blocks, (32, 64, 128, 256, 256), (16, 8, 4, 2, 1), strict=True
    ):
        conv, norm, relu, pool = block
        assert isinstance(conv, nn.Conv2d) and conv.kernel_size == (3, 3)
        assert conv.padding == (1, 1)
        assert isinstance(norm, nn.BatchNorm2d)
        assert isinstance(relu, nn.ReLU)
        assert isinstance(pool, nn.MaxPool2d)
        features = block(features)
        assert features.shape == (1, channels, height, steps)

    sequence = model.map_to_sequence(features)
    assert sequence.shape == (1, steps, 256)
    torch.testing.assert_close(sequence[0], features[0, :, 0].T)
    encoded = model.encode(sequence, lengths)
    assert encoded.shape == (1, steps, 256)
    logits = model(images, lengths)
    assert logits.shape == (steps, 1, 7)
    torch.testing.assert_close(logits, model.classifier(encoded).transpose(0, 1))


@torch.inference_mode()
def test_packed_order_and_padding(batch: LineBatch) -> None:
    model = CRNN(3).eval()
    assert model.lstm.num_layers == 2 and model.lstm.hidden_size == 128
    assert model.lstm.bidirectional and model.lstm.batch_first
    assert model.lstm.dropout == 0.1
    assert batch.input_lengths.tolist() == [5, 9, 3, 5]
    assert torch.equal(model.output_lengths(batch.widths), batch.input_lengths)
    # Extra columns force total_length to exceed every valid sequence length.
    images = nn.functional.pad(batch.images, (0, 4), value=1.0)
    sequence = model.map_to_sequence(model.cnn(images))
    encoded = model.encode(sequence, batch.input_lengths)
    logits = model(images, batch.input_lengths)
    assert encoded.shape == (4, 11, 256)
    assert logits.shape == (11, 4, 3)
    for i, length in enumerate(batch.input_lengths.tolist()):
        # Compare with an independent, unpadded BiLSTM pass for the same features.
        expected, _ = model.lstm(sequence[i : i + 1, :length])
        torch.testing.assert_close(encoded[i, :length], expected[0])
        torch.testing.assert_close(logits[:length, i], model.classifier(expected[0]))
        assert torch.count_nonzero(encoded[i, length:]) == 0


@pytest.mark.parametrize("lengths", [[0], [-1], [6], [3, 4], [[3]], [3.5]])
def test_invalid_lengths(lengths: list) -> None:
    with pytest.raises(ValueError, match="length"):
        CRNN(3)(torch.rand(1, 1, 32, 10), torch.tensor(lengths))


@pytest.mark.parametrize(
    "shape", [(1, 32, 8), (1, 3, 32, 8), (1, 1, 64, 8), (1, 1, 32, 1)]
)
def test_invalid_image_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="images"):
        CRNN(3)(torch.rand(shape), torch.tensor([1]))


def test_blank_only_alphabet() -> None:
    with pytest.raises(ValueError, match="blank"):
        CRNN(1)


def _ctc_losses(logits: Tensor, batch: LineBatch, codec: TextCodec) -> Tensor:
    assert logits.shape == (
        batch.images.size(-1) // 2,
        len(batch.texts),
        codec.num_classes,
    )
    assert torch.isfinite(logits).all()
    criterion = nn.CTCLoss(blank=codec.blank, reduction="none", zero_infinity=False)
    losses = criterion(
        logits.log_softmax(2), batch.targets, batch.input_lengths, batch.target_lengths
    )
    assert losses.shape == (len(batch.texts),)
    assert torch.isfinite(losses).all()
    return losses


def _check_step(model: CRNN, batch: LineBatch, codec: TextCodec) -> None:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    logits = model(batch.images, batch.input_lengths)
    logits.retain_grad()
    losses = _ctc_losses(logits, batch, codec)
    loss = (losses / batch.target_lengths).mean()
    loss.backward()
    padding = torch.arange(logits.size(0))[:, None] >= batch.input_lengths
    assert padding.any() and torch.count_nonzero(logits.grad[padding]) == 0
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    weights = [
        model.cnn.blocks[0][0].weight,
        model.lstm.weight_ih_l0,
        model.classifier.weight,
    ]
    before = [w.detach().clone() for w in weights]
    optimizer.step()
    for previous, current in zip(before, weights, strict=True):
        assert torch.isfinite(current).all() and not torch.equal(previous, current)
    print(f"train: logits={tuple(logits.shape)}, CTC mean={loss.item():.6f}")


def test_step_and_weight_round_trip(
    batch: LineBatch, codec: TextCodec, tmp_path: Path
) -> None:
    model = CRNN(codec.num_classes)
    _check_step(model, batch, codec)
    path = tmp_path / "crnn.pt"
    torch.save(model.state_dict(), path)
    restored = CRNN(codec.num_classes)
    restored.load_state_dict(torch.load(path, weights_only=True))
    with torch.inference_mode():
        expected = model.eval()(batch.images, batch.input_lengths)
        actual = restored.eval()(batch.images, batch.input_lengths)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("RUN_CYRILLIC_FULL") != "1",
    reason="Requires local Cyrillic manifests and images",
)
def test_real_buckets_and_manifest_widths() -> None:
    torch.manual_seed(42)
    loaders = make_loaders(batch_size=32, seed=42)
    codec = loaders["train"].dataset.codec
    model = CRNN(codec.num_classes)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"classes={codec.num_classes}, trainable parameters={count}")
    train = next(
        b for b in loaders["train"] if b.input_lengths.min() < b.input_lengths.max()
    )
    _check_step(model, train, codec)

    model.eval()
    with torch.inference_mode():
        checked = set()
        for split, loader in loaders.items():
            rows = loader.dataset.rows
            widths = torch.tensor([int(row["input_width"]) for row in rows])
            assert model.output_lengths(widths).tolist() == [
                int(r["steps"]) for r in rows
            ]
            for index, width in enumerate(widths.tolist()):
                if width not in checked:
                    image = loader.dataset[index].image.unsqueeze(0)
                    assert model.cnn(image).size(-1) == int(rows[index]["steps"])
                    checked.add(width)

            # Use the sampler's actual short batch without reading an entire epoch.
            indices = next(ids for ids in loader.batch_sampler if len(ids) < 32)
            short = collate_fn([loader.dataset[i] for i in indices])
            for data in (next(iter(loader)), short):
                assert torch.equal(
                    model.output_lengths(data.widths), data.input_lengths
                )
                logits = model(data.images, data.input_lengths)
                _ctc_losses(logits, data, codec)
                print(
                    f"{split}: images={tuple(data.images.shape)}, logits={tuple(logits.shape)}"
                )
        print(f"verified {len(checked)} distinct CNN widths")
