"""Loading a train / val / test split as model input.

Three inputs are available for the same segments, in the same order:

    "logmel"   log-mel spectrogram, (n_mels, n_frames)    from logmel.npy
    "mfcc"     MFCCs, (n_mfcc, n_frames)                  from mfcc.npy
    "zscore"   z-score normalized waveform, (n_samples,)  from segments_zscore.npy

Example:

    train = SegmentDataset("data/processed/detection/segments_1.0s_pad", "train", feature="logmel")
    x, y = train[0]               # one segment, read lazily from disk
    X, y = train.to_arrays()      # everything in memory, e.g. for scikit-learn

    both = MultiFeatureDataset("data/processed/detection/segments_1.0s_pad", "train", ["logmel", "mfcc"])
    xs, y = both[0]               # xs = {"logmel": array, "mfcc": array}, for multi-branch models

Both classes implement __len__, __getitem__ and __getitems__, so they can be
passed straight to torch.utils.data.DataLoader, which then reads a whole batch
from disk in one go.
"""

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from drone_detection.splits import default_splits_dir

Feature = Literal["logmel", "mfcc", "zscore"]
FEATURE_FILES = {"logmel": "logmel.npy", "mfcc": "mfcc.npy", "zscore": "segments_zscore.npy"}
CHUNK_ROWS = 2048


def default_label_map(labels: set[str]) -> dict[str, int]:
    """Sorted labels to 0..n-1, except that "no_drone" is always 0 so "drone" is the positive class."""
    ordered = sorted(labels, key=lambda label: (label != "no_drone", label))
    return {label: i for i, label in enumerate(ordered)}


def _read_split(splits_dir: Path, split: str) -> tuple[np.ndarray, list[str]]:
    with (splits_dir / f"{split}.csv").open() as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r["index"]) for r in rows], dtype=np.int64), [r["label"] for r in rows]


def band_stats(data: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std per band (axis 1) over all given segments and time frames."""
    if len(indices) == 0:
        raise ValueError("cannot compute standardization stats from an empty train split")
    total = np.zeros(data.shape[1], dtype=np.float64)
    total_sq = np.zeros(data.shape[1], dtype=np.float64)
    for start in range(0, len(indices), CHUNK_ROWS):
        chunk = np.asarray(data[np.sort(indices[start : start + CHUNK_ROWS])], dtype=np.float64)
        total += chunk.sum(axis=(0, 2))
        total_sq += (chunk**2).sum(axis=(0, 2))
    count = len(indices) * data.shape[2]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0))
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


class SegmentDataset:
    def __init__(
        self,
        segments_dir: str | Path,
        split: str,
        feature: Feature = "logmel",
        splits_dir: str | Path | None = None,
        standardize: bool = True,
        label_map: dict[str, int] | None = None,
    ):
        """One split of one feature.

        standardize: for "logmel" and "mfcc", scale every band to mean 0 / std 1 using statistics
        computed on the train split only (cached in the splits folder). Ignored for "zscore",
        which is already normalized per segment.
        """
        if feature not in FEATURE_FILES:
            raise ValueError(f"feature must be one of {list(FEATURE_FILES)}, got {feature!r}")
        self.segments_dir = Path(segments_dir)
        self.splits_dir = Path(splits_dir) if splits_dir else default_splits_dir(self.segments_dir)
        self.split = split
        self.feature = feature

        self.data = np.load(self.segments_dir / FEATURE_FILES[feature], mmap_mode="r")
        self.indices, labels = _read_split(self.splits_dir, split)
        if label_map is None:
            all_labels = set()
            for name in ("train", "val", "test"):
                all_labels.update(_read_split(self.splits_dir, name)[1])
            label_map = default_label_map(all_labels)
        self.label_map = label_map
        self.labels = np.array([label_map[label] for label in labels], dtype=np.int64)

        self.mean = self.std = None
        if standardize and feature != "zscore":
            self.mean, self.std = self._train_stats()

    def _train_stats(self) -> tuple[np.ndarray, np.ndarray]:
        path = self.splits_dir / f"stats_{self.feature}.npz"
        if path.exists():
            stats = np.load(path)
            return stats["mean"], stats["std"]
        train_indices, _ = _read_split(self.splits_dir, "train")
        mean, std = band_stats(self.data, train_indices)
        np.savez(path, mean=mean, std=std)
        return mean, std

    def _transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.mean is not None:
            x = (x - self.mean[:, None]) / self.std[:, None]
        return x

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
        return self._transform(self.data[self.indices[i]]), int(self.labels[i])

    def read_batch(self, positions: Sequence[int]) -> np.ndarray:
        """Inputs for several positions in this split, read from disk in one sorted pass."""
        pos = np.asarray(positions, dtype=np.int64)
        if len(pos) == 0:
            return np.empty((0, *self.data.shape[1:]), dtype=np.float32)
        rows = self.indices[pos]
        order = np.argsort(rows)
        batch = np.empty((len(rows), *self.data.shape[1:]), dtype=np.float32)
        batch[order] = self._transform(self.data[rows[order]])
        return batch

    def __getitems__(self, positions: Sequence[int]) -> list[tuple[np.ndarray, int]]:
        batch = self.read_batch(positions)
        return [(x, int(self.labels[p])) for x, p in zip(batch, positions)]

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Load the whole split into memory. Check the size first: (len(self), *self.data.shape[1:]) float32."""
        out = np.empty((len(self), *self.data.shape[1:]), dtype=np.float32)
        order = np.argsort(self.indices)
        for start in range(0, len(order), CHUNK_ROWS):
            positions = order[start : start + CHUNK_ROWS]
            out[positions] = self._transform(self.data[self.indices[positions]])
        return out, self.labels.copy()


class MultiFeatureDataset:
    """Several features of the same segments at once, e.g. for a multi-branch model.

    Items are ({feature: x}, y). PyTorch's default collate turns a batch of these
    into ({feature: tensor of shape (batch, ...)}, labels).
    """

    def __init__(
        self,
        segments_dir: str | Path,
        split: str,
        features: Sequence[Feature],
        splits_dir: str | Path | None = None,
        standardize: bool = True,
        label_map: dict[str, int] | None = None,
    ):
        if isinstance(features, str) or len(features) == 0:
            raise ValueError("features must be a non-empty list, e.g. ['logmel', 'mfcc']")
        self.features = list(features)
        self.datasets = {
            f: SegmentDataset(segments_dir, split, f, splits_dir, standardize, label_map) for f in self.features
        }
        first = self.datasets[self.features[0]]
        self.split = split
        self.labels = first.labels
        self.label_map = first.label_map
        self.indices = first.indices

    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Input shape per segment for each feature."""
        return {f: ds.data.shape[1:] for f, ds in self.datasets.items()}

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[dict[str, np.ndarray], int]:
        return {f: ds[i][0] for f, ds in self.datasets.items()}, int(self.labels[i])

    def __getitems__(self, positions: Sequence[int]) -> list[tuple[dict[str, np.ndarray], int]]:
        batches = {f: ds.read_batch(positions) for f, ds in self.datasets.items()}
        return [({f: batches[f][j] for f in self.features}, int(self.labels[p])) for j, p in enumerate(positions)]

    def to_arrays(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Load the whole split into memory: ({feature: array}, labels)."""
        return {f: ds.to_arrays()[0] for f, ds in self.datasets.items()}, self.labels.copy()


def load_dataset(
    segments_dir: str | Path,
    split: str,
    feature: Feature | Sequence[Feature],
    splits_dir: str | Path | None = None,
    standardize: bool = True,
) -> SegmentDataset | MultiFeatureDataset:
    """SegmentDataset for one feature name, MultiFeatureDataset for a list of them."""
    if isinstance(feature, str):
        return SegmentDataset(segments_dir, split, feature, splits_dir, standardize)
    return MultiFeatureDataset(segments_dir, split, feature, splits_dir, standardize)
