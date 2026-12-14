"""Convolutional classifiers for individual glyphs."""

from torch import Tensor, nn

from .config import ALPHABET, IMAGE_SIZE


class CharacterCNN(nn.Module):
    """Classify N x 1 x 32 x 32 crops into unnormalized alphabet logits."""

    def __init__(self, depth: int):
        super().__init__()
        if depth not in (2, 3):
            raise ValueError("Expected two or three convolutional blocks")
        self.depth = depth
        layers = []
        channels = 1
        for width in (16, 32, 64)[:depth]:
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            channels = width
        self.features = nn.Sequential(*layers)
        side = IMAGE_SIZE // 2**depth
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * side**2, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, len(ALPHABET)),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Return one logit per character class."""
        return self.classifier(self.features(inputs))
