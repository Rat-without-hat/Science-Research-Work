import pytest
import torch

from ml_project.autoencoder import LineAutoencoder, load_dae, squared_error_sums


@pytest.mark.parametrize("widths", [(1,), (411,), (11, 29)])
def test_dae_geometry_and_backpropagation(widths, single_thread):
    model = LineAutoencoder()
    widths = torch.tensor(widths)
    images = torch.rand(len(widths), 1, 32, int(widths.max()), requires_grad=True)
    output = model(images, widths)
    assert output.shape == images.shape
    assert torch.all((0 <= output) & (output <= 1))
    for i, width in enumerate(widths):
        assert torch.all(output[i, ..., width:] == 1)
    errors, pixels = squared_error_sums(output, images.detach(), widths)
    (errors.sum() / pixels.sum()).backward()
    assert torch.isfinite(images.grad).all()
    for i, width in enumerate(widths):
        assert torch.all(images.grad[i, ..., width:] == 0)


def test_mse_only_counts_real_pixels():
    restored = torch.zeros(2, 1, 32, 9)
    target = restored.clone()
    target[0, ..., 3:] = torch.nan
    target[1] = 1
    errors, pixels = squared_error_sums(restored, target, torch.tensor([3, 9]))
    assert errors.tolist() == [0, 32 * 9]
    assert pixels.tolist() == [32 * 3, 32 * 9]


def test_train_restore_checkpoints(trained_lines):
    _, dae, history = trained_lines
    assert sum(history[0]["train"]["conditions"].values()) == 2
    assert len(history[0]["val"]["conditions"]) == 7
    model, checkpoint = load_dae(dae / "best.pt", torch.device("cpu"))
    assert not model.training
    assert checkpoint["epoch"] == 1
    assert len(list((dae / "examples").rglob("restored.png"))) == 14
