import csv

import numpy as np

from drone_detection.preprocessing.normalization import normalize_dataset, zscore


def test_single_segment_has_zero_mean_unit_std():
    x = np.random.default_rng(0).integers(-5000, 5000, 1000, dtype=np.int16) + 300
    out = zscore(x)
    assert out.dtype == np.float32
    assert abs(out.mean()) < 1e-5
    assert abs(out.std() - 1) < 1e-4


def test_loudness_is_removed():
    x = np.random.default_rng(1).normal(size=(1, 1000)).astype(np.float32)
    np.testing.assert_allclose(zscore(x), zscore(x * 50), atol=1e-5)


def test_padding_excluded_from_stats_and_kept_zero():
    x = np.zeros(1000, dtype=np.int16)
    x[:400] = np.random.default_rng(2).integers(-3000, 3000, 400)
    out = zscore(x, valid_samples=400)
    assert abs(out[:400].mean()) < 1e-5
    assert abs(out[:400].std() - 1) < 1e-4
    assert not out[400:].any()


def test_silence_becomes_zeros():
    x = np.zeros((2, 100), dtype=np.int16)
    x[1, ::2] = 1
    assert not zscore(x).any()


def test_normalize_dataset(tmp_path):
    rng = np.random.default_rng(3)
    segments = rng.integers(-3000, 3000, (3, 100), dtype=np.int16)
    segments[1, 60:] = 0
    np.save(tmp_path / "segments.npy", segments)
    with (tmp_path / "segments.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "label", "start_s", "fill", "valid_samples"])
        writer.writerows([[0, "a", "drone", 0, "none", 100], [1, "b", "drone", 0, "pad", 60], [2, "c", "no_drone", 0, "none", 100]])

    out_path, silenced = normalize_dataset(tmp_path)

    out = np.load(out_path)
    assert out.shape == (3, 100) and out.dtype == np.float32
    assert silenced == 0
    np.testing.assert_allclose(out[1, :60], zscore(segments[1, :60]), atol=1e-5)
    assert not out[1, 60:].any()


def test_valid_samples_clamped_to_length():
    x = np.random.default_rng(4).integers(-3000, 3000, 100, dtype=np.int16)
    np.testing.assert_allclose(zscore(x, valid_samples=500), zscore(x), atol=1e-6)

