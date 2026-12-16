"""Known CTC best paths, padding and CRNN input contracts."""

from pathlib import Path

import pytest
import torch

from ml_project.cyrillic_data import TextCodec
from ml_project.decoding import ctc_greedy_decode
from ml_project.utils import write_json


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


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (["cuda"] if torch.cuda.is_available() else [])
    + (["mps"] if torch.backends.mps.is_available() else []),
)
def test_batch_order_lengths_and_padding(codec, device):
    paths = ["Б", "КАС_СА", "_", "ББ_А", "ММ"]
    lengths = torch.tensor(list(map(len, paths)), dtype=torch.int32)
    logits = logits_for(codec, *paths).to(device)
    expected = ["Б", "КАССА", "", "БА", "М"]
    assert ctc_greedy_decode(logits, lengths, codec) == expected
    extra = torch.randn(4, len(paths), codec.num_classes, device=device)
    extended = torch.cat((logits, extra))
    assert ctc_greedy_decode(extended, lengths.to(device), codec) == expected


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
