import pytest
import torch
from torch import nn

from ml_project.crnn import CRNN
from ml_project.crnn_training import ctc_loss, train_crnn
from ml_project.cyrillic_data import LineSample, TextCodec, collate_fn
from ml_project.decoding import ctc_greedy_decode
from ml_project.line_checkpoints import load_crnn
from ml_project.line_runs import LineTrainingConfig
from ml_project.metrics import MetricAccumulator


def test_ctc_rejects_impossible_repeats_and_nonfinite():
    codec = TextCodec.from_mapping({"Ё": 1})
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)
    target = torch.tensor([1, 1])
    too_short = collate_fn([LineSample(torch.ones(1, 32, 5), target, "ЁЁ", "a.png")])
    with pytest.raises(ValueError, match="Impossible CTC alignment.*a.png"):
        ctc_loss(torch.zeros(2, 1, 2), too_short, codec, criterion)
    fits = collate_fn([LineSample(torch.ones(1, 32, 7), target, "ЁЁ", "a.png")])
    with pytest.raises(FloatingPointError):
        ctc_loss(torch.full((3, 1, 2), torch.nan), fits, codec, criterion)


def test_train_resume_and_load_without_test(tmp_path, line_manifests, single_thread):
    archive, processed = line_manifests
    (processed / "test.csv").unlink()
    options = {"archive": archive, "processed": processed}
    first = tmp_path / "first"
    history = train_crnn(
        LineTrainingConfig(epochs=1, batch_size=2, device="cpu"), first, **options
    )
    assert history[0]["val"]["num_samples"] == 2
    model, codec, metadata = load_crnn(first / "best.pt", torch.device("cpu"))
    assert not model.training
    assert codec.decode([1]) == "Ё"
    assert metadata["epoch"] == 1
    last = first / "last.pt"
    initial = last.read_bytes()
    resumed = train_crnn(
        LineTrainingConfig(epochs=2, batch_size=2, device="cpu"),
        tmp_path / "second", resume=last, **options,
    )
    direct = tmp_path / "direct"
    train_crnn(LineTrainingConfig(epochs=2, batch_size=2, device="cpu"), direct, **options)
    left = torch.load(tmp_path / "second" / "last.pt", weights_only=True)
    right = torch.load(direct / "last.pt", weights_only=True)
    assert all(torch.equal(value, right["weights"][name])
               for name, value in left["weights"].items())
    assert [row["epoch"] for row in resumed] == [1, 2]
    assert last.read_bytes() == initial
    with pytest.raises(FileExistsError):
        train_crnn(LineTrainingConfig(epochs=1), first, **options)


def test_small_fixed_training_set_can_be_overfit(single_thread):
    torch.manual_seed(42)
    codec = TextCodec.from_mapping({"Ё": 1})
    model = CRNN(codec.num_classes)
    with torch.no_grad():
        model.classifier.bias.copy_(torch.tensor([1.0, -1.0]))
    batch = collate_fn([
        LineSample(torch.rand(1, 32, 2), torch.tensor([1]), "Ё", name)
        for name in ("a", "b")
    ])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    criterion = nn.CTCLoss(blank=codec.blank, zero_infinity=False)

    def cer():
        model.eval()
        with torch.inference_mode():
            metrics = MetricAccumulator()
            metrics.update_batch(batch.texts, ctc_greedy_decode(
                model(batch.images, batch.input_lengths), batch.input_lengths, codec
            ))
        return metrics.compute().cer

    initial_cer = cer()
    model.train()
    losses = []
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        loss = ctc_loss(model(batch.images, batch.input_lengths), batch, codec, criterion)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    assert cer() < initial_cer
