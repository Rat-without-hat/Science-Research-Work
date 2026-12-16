"""Baseline CRNN for variable-width handwritten lines."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class CNNFeatureExtractor(nn.Module):
    """Reduce 32-pixel grayscale lines to one feature vector per two columns."""

    _WIDTH_STRIDE = 2

    def __init__(self) -> None:
        super().__init__()
        blocks = []
        in_channels = 1
        for index, out_channels in enumerate((32, 64, 128, 256, 256)):
            pool_width = self._WIDTH_STRIDE if index == 0 else 1
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool2d((2, pool_width)),
                )
            )
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)

    @classmethod
    def output_lengths(cls, widths: Tensor) -> Tensor:
        """Return time steps for each unpadded pixel width, rounding down."""
        return widths // cls._WIDTH_STRIDE

    def forward(self, images: Tensor) -> Tensor:
        """Map [B, 1, 32, W] to [B, 256, 1, W // 2]."""
        if (
            images.ndim != 4
            or images.shape[1:3] != (1, 32)
            or images.size(0) == 0
            or images.size(3) < self._WIDTH_STRIDE
        ):
            raise ValueError("Expected images [B, 1, 32, W] with B >= 1 and W >= 2")
        return self.blocks(images)


class CRNN(nn.Module):
    """Predict per-step logits for a line alphabet including the CTC blank."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("Expected at least one character and a blank class")
        self.cnn = CNNFeatureExtractor()
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=True,
        )
        self.classifier = nn.Linear(2 * self.lstm.hidden_size, num_classes)

    def output_lengths(self, widths: Tensor) -> Tensor:
        """Convert pre-padding image widths to the input lengths used by CTC."""
        return self.cnn.output_lengths(widths)

    @staticmethod
    def map_to_sequence(features: Tensor) -> Tensor:
        """Convert [B, 256, 1, T] to [B, T, 256] without squeezing B or T."""
        return features.squeeze(2).transpose(1, 2)

    def encode(self, sequence: Tensor, input_lengths: Tensor) -> Tensor:
        """Run BiLSTM on valid prefixes and restore batch order and padded time."""
        batch_size, steps, _ = sequence.shape
        if input_lengths.shape != (batch_size,) or input_lengths.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Expected one integer input length per image")
        lengths = input_lengths.cpu()
        if (lengths < 1).any() or (lengths > steps).any():
            raise ValueError("Input lengths must be between 1 and the CNN time size")

        packed = pack_padded_sequence(
            sequence, lengths, batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(encoded, batch_first=True, total_length=steps)
        return output

    def forward(self, images: Tensor, input_lengths: Tensor) -> Tensor:
        """Return raw [T, B, C] logits given images and lengths already in steps."""
        sequence = self.map_to_sequence(self.cnn(images))
        encoded = self.encode(sequence, input_lengths)
        return self.classifier(encoded).transpose(0, 1).contiguous()
