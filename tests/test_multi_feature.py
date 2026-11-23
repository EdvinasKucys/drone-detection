import csv

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from drone_detection.dataset import MultiFeatureDataset, SegmentDataset
from drone_detection.models import MultiBranchCNN
from drone_detection.splits import split_dataset


@pytest.fixture
def splits(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    np.save(tmp_path / "logmel.npy", rng.normal(size=(n, 64, 101)).astype(np.float32))
    np.save(tmp_path / "mfcc.npy", rng.normal(size=(n, 20, 101)).astype(np.float32))
    np.save(tmp_path / "segments_zscore.npy", rng.normal(size=(n, 16000)).astype(np.float32))
    with (tmp_path / "segments.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "label", "start_s", "fill", "valid_samples"])
        for i in range(n):
            label = "drone" if i % 2 else "no_drone"
            writer.writerow([i, f"{label}/f{i}.wav", label, 0, "none", 16000])
    splits_dir = split_dataset(tmp_path, {"train": 0.5, "val": 0.25, "test": 0.25}, splits_dir=tmp_path / "splits")
    return tmp_path, splits_dir


def test_multi_feature_items_match_single_feature(splits):
    segments_dir, splits_dir = splits
    multi = MultiFeatureDataset(segments_dir, "train", ["logmel", "mfcc", "zscore"], splits_dir)
    logmel = SegmentDataset(segments_dir, "train", "logmel", splits_dir)

    xs, y = multi[3]
    assert set(xs) == {"logmel", "mfcc", "zscore"}
    np.testing.assert_array_equal(xs["logmel"], logmel[3][0])
    assert y == logmel[3][1]
    assert multi.shapes() == {"logmel": (64, 101), "mfcc": (20, 101), "zscore": (16000,)}

    batch = multi.__getitems__([5, 0, 3])
    np.testing.assert_array_equal(batch[2][0]["logmel"], xs["logmel"])

    arrays, labels = multi.to_arrays()
    assert arrays["mfcc"].shape == (len(multi), 20, 101) and len(labels) == len(multi)


@pytest.mark.parametrize("features", [["logmel", "mfcc"], ["logmel", "mfcc", "zscore"]])
def test_model_runs_on_dataloader_batches(splits, features):
    segments_dir, splits_dir = splits
    loader = DataLoader(MultiFeatureDataset(segments_dir, "train", features, splits_dir), batch_size=8, shuffle=True)
    xs, y = next(iter(loader))
    assert xs["logmel"].shape == (8, 64, 101) and y.shape == (8,)

    model = MultiBranchCNN(features)
    logits = model(xs)
    assert logits.shape == (8,)
    torch.nn.functional.binary_cross_entropy_with_logits(logits, y.float()).backward()

    assert MultiBranchCNN(features, n_outputs=5)(xs).shape == (8, 5)
