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


def _source_rows(n_files, segments_per_file, label, prefix, start_index=0):
    rows, index = [], start_index
    for f in range(n_files):
        for s in range(segments_per_file):
            rows.append({"index": str(index), "path": f"{label}/{prefix}{f}.wav", "label": label, "start_s": str(s)})
            index += 1
    return rows


def test_source_weights_50_50_split_and_no_leakage():
    rows = (
        _source_rows(200, 2, "drone", "dads_", start_index=0)  # 400
        + _source_rows(300, 2, "no_drone", "dads_", start_index=400)  # 600
        + _source_rows(60, 2, "no_drone", "aerial/mad_helicopter/m", start_index=1000)  # 120
        + _source_rows(40, 2, "no_drone", "aerial/aerosonic_turboprop/a", start_index=1120)  # 80
    )
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    sw = {"no_drone": {"aerial": 0.5, "*": 0.5}}

    result = assign_splits(rows, ratios, seed=0, dataset_size=200, source_weights=sw)
    assert sum(len(v) for v in result.values()) == 200

    # Zero recording leakage across splits.
    paths = {name: {r["path"] for r in split_rows} for name, split_rows in result.items()}
    assert not (paths["train"] & paths["val"])
    assert not (paths["train"] & paths["test"])
    assert not (paths["val"] & paths["test"])

    # Global class balance: 100 drone, 100 no_drone; inside no_drone: 50 aerial, 50 DADS (*).
    all_kept = [r for split_rows in result.values() for r in split_rows]
    assert sum(r["label"] == "drone" for r in all_kept) == 100
    nd = [r for r in all_kept if r["label"] == "no_drone"]
    assert len(nd) == 100
    n_aerial = sum(r["path"].startswith("no_drone/aerial/") for r in nd)
    n_dads = sum(r["path"].startswith("no_drone/dads_") for r in nd)
    assert n_aerial == 50 and n_dads == 50

    # Within each split, aerial and DADS stay balanced within 1.
    for split_rows in result.values():
        s_nd = [r for r in split_rows if r["label"] == "no_drone"]
        s_aerial = sum(r["path"].startswith("no_drone/aerial/") for r in s_nd)
        s_dads = sum(r["path"].startswith("no_drone/dads_") for r in s_nd)
        assert abs(s_aerial - s_dads) <= 1

    # Deterministic for same seed.
    assert result == assign_splits(rows, ratios, seed=0, dataset_size=200, source_weights=sw)


def test_source_weights_nested_prefix_precedence_and_capacity_capping():
    rows = (
        _source_rows(200, 1, "drone", "dads_", start_index=0)  # 200
        + _source_rows(200, 1, "no_drone", "dads_", start_index=200)  # 200
        + _source_rows(20, 1, "no_drone", "aerial/mad_helicopter/h", start_index=400)  # 20 (small cap)
        + _source_rows(100, 1, "no_drone", "aerial/aerosonic_turboprop/t", start_index=420)  # 100
    )
    ratios = {"train": 0.6, "val": 0.2, "test": 0.2}
    # Specific prefix aerial/mad_helicopter takes precedence over broader prefix aerial.
    sw = {"no_drone": {"aerial/mad_helicopter": 0.25, "aerial": 0.25, "*": 0.5}}

    # Request 200 total -> 100 no_drone -> ideal 25 heli (capped at 20), rest redistributed to aerial & *.
    result = assign_splits(rows, ratios, seed=3, dataset_size=200, source_weights=sw)
    nd = [r for split_rows in result.values() for r in split_rows if r["label"] == "no_drone"]
    assert len(nd) == 100
    n_heli = sum("mad_helicopter" in r["path"] for r in nd)
    n_aero = sum("aerosonic_turboprop" in r["path"] for r in nd)
    n_dads = sum("dads_" in r["path"] for r in nd)
    assert n_heli == 20
    assert n_aero + n_dads == 80
    assert n_dads > n_aero  # 0.5 weight gets 2x the remaining budget of 0.25


def test_source_weights_zero_weight_excludes_source():
    rows = (
        _source_rows(100, 1, "drone", "dads_", start_index=0)
        + _source_rows(100, 1, "no_drone", "dads_", start_index=100)
        + _source_rows(100, 1, "no_drone", "aerial/mad_helicopter/h", start_index=200)
    )
    ratios = {"train": 0.6, "val": 0.2, "test": 0.2}
    result = assign_splits(
        rows, ratios, seed=0, dataset_size=100, source_weights={"no_drone": {"aerial": 1.0, "*": 0.0}}
    )
    nd = [r for split_rows in result.values() for r in split_rows if r["label"] == "no_drone"]
    assert len(nd) == 50
    assert all(r["path"].startswith("no_drone/aerial/") for r in nd)


def test_source_weights_validation_and_unmatched_errors():
    rows = (
        _source_rows(10, 1, "drone", "dads_", start_index=0)
        + _source_rows(10, 1, "no_drone", "dads_", start_index=10)
        + _source_rows(10, 1, "no_drone", "aerial/h", start_index=20)
    )
    ratios = {"train": 0.6, "val": 0.2, "test": 0.2}

    # Missing '*' when unmatched files exist raises a clear error.
    with pytest.raises(ValueError, match="not matched"):
        assign_splits(rows, ratios, dataset_size=10, source_weights={"no_drone": {"aerial": 1.0}})

    # Unknown label raises ValueError.
    with pytest.raises(ValueError, match="unknown label"):
        assign_splits(rows, ratios, dataset_size=10, source_weights={"no-drone": {"aerial": 0.5, "*": 0.5}})

    # Invalid weight values.
    for bad in [
        {"no_drone": {}},
        {"no_drone": {"aerial": -1.0, "*": 1.0}},
        {"no_drone": {"aerial": 0.0, "*": 0.0}},
        {"no_drone": {"aerial": True}},
        {"no_drone": {"": 1.0}},
        "invalid",
    ]:
        with pytest.raises(ValueError):
            assign_splits(rows, ratios, dataset_size=10, source_weights=bad)


def test_summarize_includes_source_breakdown(tmp_path):
    from drone_detection.splits import summarize

    rows = (
        _source_rows(20, 1, "drone", "dads_", start_index=0)
        + _source_rows(40, 1, "no_drone", "dads_", start_index=20)
        + _source_rows(20, 1, "no_drone", "aerial/h", start_index=60)
    )
    with (tmp_path / "segments.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "path", "label", "start_s"])
        writer.writeheader()
        writer.writerows(rows)

    splits_dir = split_dataset(
        tmp_path,
        {"train": 0.6, "val": 0.2, "test": 0.2},
        seed=0,
        splits_dir=tmp_path / "splits",
        dataset_size=40,
        source_weights={"no_drone": {"aerial": 0.5, "*": 0.5}},
    )
    summary = summarize(splits_dir)
    assert "no_drone sources:" in summary
    assert "aerial" in summary and "*" in summary


def test_source_weights_zero_weight_excludes_without_dataset_size():
    rows = (
        _source_rows(20, 1, "drone", "dads_", start_index=0)
        + _source_rows(20, 1, "no_drone", "dads_", start_index=20)
        + _source_rows(20, 1, "no_drone", "aerial/h", start_index=40)
    )
    ratios = {"train": 0.6, "val": 0.2, "test": 0.2}
    result = assign_splits(rows, ratios, seed=0, dataset_size=None, source_weights={"no_drone": {"aerial": 1.0, "*": 0.0}})
    nd = [r for split_rows in result.values() for r in split_rows if r["label"] == "no_drone"]
    assert len(nd) == 20
    assert all(r["path"].startswith("no_drone/aerial/") for r in nd)


def test_source_weights_missing_positive_source_raises_but_missing_zero_weight_ok():
    rows = _source_rows(10, 1, "drone", "dads_", start_index=0) + _source_rows(10, 1, "no_drone", "dads_", start_index=10)
    ratios = {"train": 0.6, "val": 0.2, "test": 0.2}

    with pytest.raises(ValueError, match="matching no files"):
        assign_splits(rows, ratios, dataset_size=10, source_weights={"no_drone": {"aerial": 0.5, "*": 0.5}})

    # A zero-weight pattern that matches 0 files is allowed.
    res = assign_splits(rows, ratios, dataset_size=10, source_weights={"no_drone": {"aerial": 0.0, "*": 1.0}})
    assert sum(len(v) for v in res.values()) == 10


def test_negative_split_ratios_rejected():
    rows = _rows(10, 1, "drone")
    with pytest.raises(ValueError, match="non-negative"):
        assign_splits(rows, {"train": 1.2, "val": -0.1, "test": -0.1})


def test_read_batch_empty_and_empty_train_stats(segments_dir, tmp_path):
    splits_dir = split_dataset(segments_dir, {"train": 0.5, "val": 0.25, "test": 0.25}, splits_dir=tmp_path / "splits")
    ds = SegmentDataset(segments_dir, "train", feature="logmel", splits_dir=splits_dir)
    empty_batch = ds.read_batch([])
    assert empty_batch.shape == (0, 4, 6) and empty_batch.dtype == np.float32

    empty_train_splits = split_dataset(
        segments_dir, {"train": 0.0, "val": 0.5, "test": 0.5}, splits_dir=tmp_path / "empty_train"
    )
    with pytest.raises(ValueError, match="empty train split"):
        SegmentDataset(segments_dir, "val", feature="logmel", splits_dir=empty_train_splits, standardize=True)


