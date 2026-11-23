"""Neural network models.

MultiBranchCNN takes several features of the same segment (e.g. log-mel and
MFCC), runs each through its own small CNN branch, concatenates the branch
outputs and classifies them together:

    logmel (64, 101)  -> 2-D CNN branch -> 64 values ┐
    mfcc   (20, 101)  -> 2-D CNN branch -> 64 values ├─ concatenate -> classifier -> logits
    zscore (16000,)   -> 1-D CNN branch -> 64 values ┘   (any subset of branches)

Input is the dict that MultiFeatureDataset batches produce: {"logmel": tensor, "mfcc": tensor}.
"""

from collections.abc import Sequence

import torch
from torch import nn

WAVEFORM_FEATURES = {"zscore"}


def _branch_2d(channels: Sequence[int]) -> nn.Sequential:
    """Spectrogram-like input (batch, bands, frames) -> (batch, channels[-1])."""
    layers: list[nn.Module] = []
    in_ch = 1
    for out_ch in channels:
        layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(), nn.MaxPool2d(2)]
        in_ch = out_ch
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
    return nn.Sequential(*layers)


def _branch_1d(channels: Sequence[int]) -> nn.Sequential:
    """Waveform input (batch, samples) -> (batch, channels[-1]). The first layer acts as a learned filterbank."""
    layers: list[nn.Module] = [nn.Conv1d(1, channels[0], 64, stride=8, padding=28), nn.BatchNorm1d(channels[0]), nn.ReLU()]
    in_ch = channels[0]
    for out_ch in channels:
        layers += [nn.Conv1d(in_ch, out_ch, 9, padding=4), nn.BatchNorm1d(out_ch), nn.ReLU(), nn.MaxPool1d(4)]
        in_ch = out_ch
    layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten()]
    return nn.Sequential(*layers)


class MultiBranchCNN(nn.Module):
    def __init__(
        self,
        features: Sequence[str] = ("logmel", "mfcc"),
        n_outputs: int = 1,
        channels: Sequence[int] = (16, 32, 64),
        hidden: int = 64,
        dropout: float = 0.3,
    ):
        """features: one branch per entry, in any combination of "logmel", "mfcc" and "zscore".
        n_outputs: 1 for binary detection (use BCEWithLogitsLoss), number of classes otherwise.
        """
        super().__init__()
        self.features = list(features)
        self.branches = nn.ModuleDict(
            {f: _branch_1d(channels) if f in WAVEFORM_FEATURES else _branch_2d(channels) for f in self.features}
        )
        self.head = nn.Sequential(
            nn.Linear(channels[-1] * len(self.features), hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        embeddings = [self.branches[f](inputs[f].unsqueeze(1)) for f in self.features]
        logits = self.head(torch.cat(embeddings, dim=1))
        return logits.squeeze(1) if logits.shape[1] == 1 else logits
