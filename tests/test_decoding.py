"""Known CTC best paths, padding and CRNN input contracts."""

from pathlib import Path

import pytest
import torch

from ml_project.cyrillic_data import TextCodec
from ml_project.decoding import ctc_greedy_decode
from ml_project.utils import write_json

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")


@pytest.fixture
def codec(tmp_path: Path) -> TextCodec:
    alphabet = "АБМКСаё 17,!"
    path = tmp_path / "alphabet.json"
    mapping = {c: i for i, c in enumerate(alphabet, start=1)}
    write_json(path, dict(source="train", blank=0, char_to_id=mapping))
    return TextCodec(path)


def logits_for(codec: TextCodec, *paths: str) -> torch.Tensor:
    # '_' denotes blank. Fill all unused time steps with a non-blank prediction.
    logits = torch.full((max(map(len, paths)), len(paths), codec.num_classes), -5.0)
    for i, path in enumerate(paths):
        for t, c in enumerate(path.ljust(len(logits), "!")):
            label = codec.blank if c == "_" else codec.encode(c)[0]
            logits[t, i, label] = -1.0
    return logits


@pytest.mark.parametrize(
    "path, expected",
    [
        ("АБ", "АБ"),
        ("АААББ", "АБ"),
        ("АА_А", "АА"),
        ("_А_Б_", "АБ"),
        ("___", ""),
        ("ММААММА", "МАМА"),
        ("КАС_СА", "КАССА"),
        (" Ааё  _ 17,! ", " Ааё  17,! "),
        ("А", "А"),
    ],
)
def test_ctc_paths(codec, path, expected):
    logits = logits_for(codec, path)
    lengths = torch.tensor([len(path)])
    assert ctc_greedy_decode(logits, lengths, codec) == [expected]


@pytest.mark.parametrize("device", DEVICES)
def test_batch_order_lengths_and_padding(codec, device):
    paths = ["Б", "КАС_СА", "_", "ББ_А", "ММ"]
    lengths = torch.tensor(list(map(len, paths)), dtype=torch.int32)
    logits = logits_for(codec, *paths).to(device)
    expected = ["Б", "КАССА", "", "БА", "М"]
    assert ctc_greedy_decode(logits, lengths, codec) == expected
    extra = torch.randn(4, len(paths), codec.num_classes, device=device)
    extended = torch.cat((logits, extra))
    assert ctc_greedy_decode(extended, lengths.to(device), codec) == expected


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("step", [0, 2])
def test_nonfinite_valid_step(codec, device, value, step):
    logits = logits_for(codec, "АБ", "А_А", "КАС_СА").to(device)
    lengths = torch.tensor([2, 3, 6])
    # Even a losing class must be finite, including on the last valid step.
    logits[step, 1, -1] = value
    before = logits.clone(), lengths.clone()
    with pytest.raises(
        ValueError, match=rf"Non-finite.*batch index 1.*time step {step}"
    ):
        ctc_greedy_decode(logits, lengths, codec)
    torch.testing.assert_close(logits, before[0], equal_nan=True, rtol=0, atol=0)
    assert torch.equal(lengths, before[1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_padding_is_ignored(codec, device, value):
    logits = logits_for(codec, "АБ", "А_А", "КАС_СА").to(device)
    lengths = torch.tensor([2, 3, 6], dtype=torch.int32, device=device)
    logits[2:, 0] = value
    logits[3, 1, 0] = value
    before = logits.clone(), lengths.clone()
    assert ctc_greedy_decode(logits, lengths, codec) == ["АБ", "АА", "КАССА"]
    torch.testing.assert_close(logits, before[0], equal_nan=True, rtol=0, atol=0)
    assert torch.equal(lengths, before[1])


def test_finite_logits_match_best_path_without_mutation(codec):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(32, 5, codec.num_classes, generator=generator)
    lengths = torch.tensor([32, 1, 25, 4, 17])
    before = logits.clone(), lengths.clone()
    expected = []
    for i, length in enumerate(lengths.tolist()):
        path = logits[:length, i].argmax(dim=-1).unique_consecutive()
        expected.append(codec.decode(path[path != codec.blank]))
    assert ctc_greedy_decode(logits, lengths, codec) == expected
    assert torch.equal(logits, before[0]) and torch.equal(lengths, before[1])


@pytest.mark.parametrize(
    "lengths", [[0], [-1], [3], [1, 2], [], [[2]], [1.5], [True], 2]
)
def test_bad_lengths(codec, lengths):
    with pytest.raises(ValueError, match="length"):
        ctc_greedy_decode(logits_for(codec, "АБ"), torch.tensor(lengths), codec)


@pytest.mark.parametrize(
    "shape", [(2, 1), (2, 1, 13, 1), (0, 1, 13), (2, 0, 13), (2, 1, 12)]
)
def test_bad_logits(codec, shape):
    with pytest.raises(ValueError, match="logits"):
        ctc_greedy_decode(torch.zeros(shape), torch.tensor([1]), codec)
