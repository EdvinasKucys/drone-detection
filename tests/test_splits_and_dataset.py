import csv

import numpy as np
import pytest

from drone_detection.dataset import SegmentDataset
from drone_detection.splits import assign_splits, split_dataset


def _rows(n_files, segments_per_file, label, start_index=0):
    rows, index = [], start_index
    for f in range(n_files):
        for s in range(segments_per_file):
            rows.append({"index": str(index), "path": f"{label}/f{f}.wav", "label": label, "start_s": str(s)})
            index += 1
    return rows


def test_recordings_never_cross_splits_and_ratios_hold():
    rows = _rows(200, 3, "no_drone") + _rows(400, 1, "drone", start_index=600)
    result = assign_splits(rows, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)

    paths = {name: {r["path"] for r in split_rows} for name, split_rows in result.items()}
    assert not paths["train"] & paths["val"] and not paths["train"] & paths["test"] and not paths["val"] & paths["test"]
    assert sum(len(v) for v in result.values()) == len(rows)
    for label, n in (("no_drone", 600), ("drone", 400)):
        shares = [sum(r["label"] == label for r in result[name]) / n for name in ("train", "val", "test")]
        np.testing.assert_allclose(shares, [0.6, 0.2, 0.2], atol=0.02)


def test_same_seed_same_split():
    rows = _rows(50, 2, "drone")
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    assert assign_splits(rows, ratios, seed=1) == assign_splits(rows, ratios, seed=1)


def test_ratios_must_sum_to_one():
    with pytest.raises(ValueError):
        assign_splits(_rows(5, 1, "drone"), {"train": 0.7, "val": 0.2, "test": 0.2})


@pytest.mark.parametrize("dataset_size", [20, 101, 200, 500])
def test_dataset_size_int_exact_count_balanced_classes_and_no_leakage(dataset_size):
    rows = _rows(200, 3, "no_drone") + _rows(400, 1, "drone", start_index=600)
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    result = assign_splits(rows, ratios, seed=0, dataset_size=dataset_size)

    # Exact total count and zero recording leakage across splits.
    assert sum(len(v) for v in result.values()) == dataset_size
    paths = {name: {r["path"] for r in split_rows} for name, split_rows in result.items()}
    assert not (paths["train"] & paths["val"])
    assert not (paths["train"] & paths["test"])
    assert not (paths["val"] & paths["test"])

    # Class sizes are balanced globally and within each split.
    all_kept = [r for split_rows in result.values() for r in split_rows]
    global_counts = [sum(r["label"] == label for r in all_kept) for label in ("drone", "no_drone")]
    assert abs(global_counts[0] - global_counts[1]) <= 1
    for split_rows in result.values():
        split_counts = [sum(r["label"] == label for r in split_rows) for label in ("drone", "no_drone")]
        assert abs(split_counts[0] - split_counts[1]) <= 1

    # Deterministic with the same seed.
    assert result == assign_splits(rows, ratios, seed=0, dataset_size=dataset_size)


@pytest.mark.parametrize("fraction", [0.05, 0.1, 0.5, 1.0])
def test_dataset_size_float_proportion_and_balanced_classes(fraction):
    rows = _rows(200, 3, "no_drone") + _rows(400, 1, "drone", start_index=600)  # 1000 total
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    result = assign_splits(rows, ratios, seed=1, dataset_size=fraction)

    expected_total = round(fraction * len(rows))
    assert sum(len(v) for v in result.values()) == expected_total
    paths = {name: {r["path"] for r in split_rows} for name, split_rows in result.items()}
    assert not (paths["train"] & paths["val"]) and not (paths["train"] & paths["test"]) and not (paths["val"] & paths["test"])

    if fraction <= 0.8:
        all_kept = [r for split_rows in result.values() for r in split_rows]
        c_drone = sum(r["label"] == "drone" for r in all_kept)
        c_nd = sum(r["label"] == "no_drone" for r in all_kept)
        assert abs(c_drone - c_nd) <= 1


def test_dataset_size_multiclass_and_capacity_capping():
    rows = (
        _rows(60, 1, "a", start_index=0)
        + _rows(100, 2, "b", start_index=60)
        + _rows(100, 3, "c", start_index=260)
    )
    ratios = {"train": 0.6, "val": 0.2, "test": 0.2}

    # Within every class's capacity: exact equal counts across all 3 classes.
    res_small = assign_splits(rows, ratios, seed=2, dataset_size=120)
    kept_small = [r for v in res_small.values() for r in v]
    assert len(kept_small) == 120
    counts_small = {lbl: sum(r["label"] == lbl for r in kept_small) for lbl in ("a", "b", "c")}
    assert counts_small == {"a": 40, "b": 40, "c": 40}

    # Exceeds 3 * len(a): class a uses all 60, b and c split the remainder equally (120 each).
    res_large = assign_splits(rows, ratios, seed=2, dataset_size=300)
    kept_large = [r for v in res_large.values() for r in v]
    assert len(kept_large) == 300
    counts_large = {lbl: sum(r["label"] == lbl for r in kept_large) for lbl in ("a", "b", "c")}
    assert counts_large == {"a": 60, "b": 120, "c": 120}


@pytest.mark.parametrize("bad", [0, -5, 100, 0.0, -0.1, 1.5, float("nan"), True, False, "10"])
def test_dataset_size_validation(bad):
    rows = _rows(10, 1, "drone") + _rows(10, 1, "no_drone", start_index=10)
    with pytest.raises(ValueError):
        assign_splits(rows, {"train": 0.7, "val": 0.15, "test": 0.15}, dataset_size=bad)


@pytest.fixture
def segments_dir(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    np.save(tmp_path / "logmel.npy", (rng.normal(size=(n, 4, 6)) * 10 - 30).astype(np.float32))
    np.save(tmp_path / "mfcc.npy", rng.normal(size=(n, 3, 6)).astype(np.float32))
    np.save(tmp_path / "segments_zscore.npy", rng.normal(size=(n, 50)).astype(np.float32))
    with (tmp_path / "segments.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "label", "start_s", "fill", "valid_samples"])
        for i in range(n):
            label = "drone" if i % 2 else "no_drone"
            writer.writerow([i, f"{label}/f{i // 4}.wav", label, 0, "none", 50])
    return tmp_path


@pytest.mark.parametrize("feature, shape", [("logmel", (4, 6)), ("mfcc", (3, 6)), ("zscore", (50,))])
def test_dataset_features(segments_dir, tmp_path, feature, shape):
    splits_dir = split_dataset(segments_dir, {"train": 0.5, "val": 0.25, "test": 0.25}, splits_dir=tmp_path / "splits")
    train = SegmentDataset(segments_dir, "train", feature=feature, splits_dir=splits_dir)
    test = SegmentDataset(segments_dir, "test", feature=feature, splits_dir=splits_dir)

    x, y = train[0]
    assert x.shape == shape and x.dtype == np.float32 and y in (0, 1)
    assert train.label_map == {"no_drone": 0, "drone": 1}

    X, labels = train.to_arrays()
    assert X.shape == (len(train), *shape)
    np.testing.assert_array_equal(X[0], x)
    if feature != "zscore":
        np.testing.assert_allclose(X.mean(axis=(0, 2)), 0, atol=1e-4)
        np.testing.assert_allclose(X.std(axis=(0, 2)), 1, atol=1e-3)
        np.testing.assert_array_equal(test.mean, train.mean)
    assert len(train) + len(test) + len(SegmentDataset(segments_dir, "val", feature, splits_dir)) == 40
