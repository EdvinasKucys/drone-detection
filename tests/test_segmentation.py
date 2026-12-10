import csv

import numpy as np
import pytest
import soundfile as sf

from drone_detection.preprocessing.segmentation import (
    balanced_chunks,
    segment,
    segment_dataset,
    segments_dir_name,
)

SR = 10


def test_long_clip_drops_tail():
    windows, fill = segment(np.arange(25), SR, window_s=1.0)
    assert fill == "none"
    np.testing.assert_array_equal(windows, [np.arange(10), np.arange(10, 20)])


def test_overlap():
    windows, _ = segment(np.arange(20), SR, window_s=1.0, hop_s=0.5)
    assert [w[0] for w in windows] == [0, 5, 10]


def test_short_pad():
    windows, fill = segment(np.array([1, 2, 3, 4]), SR, window_s=1.0)
    assert fill == "pad"
    np.testing.assert_array_equal(windows, [[1, 2, 3, 4, 0, 0, 0, 0, 0, 0]])


def test_short_loop():
    windows, fill = segment(np.array([1, 2, 3, 4]), SR, window_s=1.0, short="loop")
    assert fill == "loop"
    np.testing.assert_array_equal(windows, [[1, 2, 3, 4, 1, 2, 3, 4, 1, 2]])


def test_short_drop():
    windows, _ = segment(np.array([1, 2, 3, 4]), SR, window_s=1.0, short="drop")
    assert windows.shape == (0, 10)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        segment(np.zeros((10, 2)), SR)
    with pytest.raises(ValueError):
        segment(np.zeros(5), SR, short="stretch")


def test_segments_dir_name():
    assert segments_dir_name(1.0, None, "pad") == "segments_1.0s_pad"
    assert segments_dir_name(1.0, None, "pad", balance_padding=True) == "segments_1.0s_pad_balanced"
    assert segments_dir_name(1.0, 0.5, "pad", balance_padding=True) == "segments_1.0s_hop0.5s_pad_balanced"
    assert segments_dir_name(1.0, None, "loop", balance_padding=True) == "segments_1.0s_loop"
    assert segments_dir_name(1.0, None, "drop", balance_padding=True) == "segments_1.0s_drop"


@pytest.mark.parametrize("short, expected", [("pad", 4), ("loop", 4), ("drop", 3)])
def test_segment_dataset(tmp_path, short, expected):
    raw = tmp_path / "raw"
    sr = 16000
    (raw / "drone").mkdir(parents=True)
    sf.write(raw / "drone/short.wav", np.full(sr // 2, 100, dtype=np.int16), sr, subtype="PCM_16")
    sf.write(raw / "drone/long.wav", np.full(int(sr * 3.5), 200, dtype=np.int16), sr, subtype="PCM_16")
    kept = tmp_path / "kept.csv"
    with kept.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "duration_s", "sample_rate", "hash"])
        writer.writerow(["drone/short.wav", "drone", 0.5, sr, "a"])
        writer.writerow(["drone/long.wav", "drone", 3.5, sr, "b"])

    out = segment_dataset(kept, raw, tmp_path / "out", window_s=1.0, short=short)

    segments = np.load(out / "segments.npy", mmap_mode="r")
    with (out / "segments.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert segments.shape == (expected, sr)
    assert len(rows) == expected
    assert [r["start_s"] for r in rows if r["path"] == "drone/long.wav"] == ["0.0", "1.0", "2.0"]
    if short == "pad":
        assert rows[0]["fill"] == "pad"
        assert rows[0]["valid_samples"] == str(sr // 2)
        assert rows[1]["valid_samples"] == str(sr)
        assert segments[0, : sr // 2].tolist() == [100] * (sr // 2)
        assert not segments[0, sr // 2 :].any()


@pytest.mark.parametrize("clip_s", [1.0, 1.3, 1.5, 2.7, 4.0, 10.0])
def test_balanced_chunks_unbiased_across_clip_lengths(clip_s):
    window = 100
    target = np.array([50] * 70 + [80] * 20 + [100] * 10)
    rng = np.random.default_rng(0)
    n_samples = round(clip_s * window)

    emitted = []
    for _ in range(2000):
        spans = balanced_chunks(n_samples, window, window, target, rng)
        assert len(spans) >= 1
        prev_end = 0
        for start, valid in spans:
            assert start == prev_end
            assert start + valid <= n_samples
            assert valid in (50, 80, 100)
            prev_end = start + valid
            emitted.append(valid)

    emitted_arr = np.array(emitted)
    probs = [(emitted_arr == v).mean() for v in (50, 80, 100)]
    np.testing.assert_allclose(probs, [0.7, 0.2, 0.1], atol=0.02)


def test_balanced_chunks_with_overlap():
    window = 100
    hop = 50
    target = np.array([60, 100])
    spans = balanced_chunks(300, window, hop, target, np.random.default_rng(1))
    assert len(spans) >= 3
    for (s0, v0), (s1, _) in zip(spans, spans[1:]):
        assert s1 - s0 == round(v0 * hop / window)
    for start, valid in spans:
        assert start + valid <= 300


def _write_kept_dataset(tmp_path, spec, sr=1600):
    """Create WAV files and kept.csv from spec: list of (label, name, duration_s, fill_value)."""
    raw = tmp_path / "raw"
    kept = tmp_path / "kept.csv"
    with kept.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "duration_s", "sample_rate", "hash"])
        for idx, (label, name, duration_s, value) in enumerate(spec):
            (raw / label).mkdir(parents=True, exist_ok=True)
            rel = f"{label}/{name}.wav"
            n = round(duration_s * sr)
            # Ramp + offset so each sample position has a distinguishable non-zero value.
            audio = (np.arange(n, dtype=np.int32) % 500 + value).astype(np.int16)
            sf.write(raw / rel, audio, sr, subtype="PCM_16")
            writer.writerow([rel, label, duration_s, sr, f"h{idx}"])
    return raw, kept


def test_segment_dataset_balance_padding_matches_distribution(tmp_path):
    sr = 1600
    spec = []
    # drone: 60% at 0.5s, 20% at 0.75s, 20% full 1.0s (via 10 x 2.0s clips = 20 segments)
    for i in range(60):
        spec.append(("drone", f"short50_{i}", 0.5, 100))
    for i in range(20):
        spec.append(("drone", f"short75_{i}", 0.75, 200))
    for i in range(10):
        spec.append(("drone", f"long_{i}", 2.0, 300))
    # no_drone: varied clip lengths (short, exact 1s, fractional, multi-second)
    no_drone_durations = [0.6, 1.0, 1.4, 2.3, 3.7, 5.0]
    for i in range(180):
        dur = no_drone_durations[i % len(no_drone_durations)]
        spec.append(("no_drone", f"clip_{i}", dur, 1000))

    raw, kept = _write_kept_dataset(tmp_path, spec, sr=sr)

    out_bal = segment_dataset(kept, raw, tmp_path / "bal", window_s=1.0, short="pad", balance_padding=True, seed=0)
    out_raw = segment_dataset(kept, raw, tmp_path / "unbal", window_s=1.0, short="pad", balance_padding=False, seed=0)

    segs_bal = np.load(out_bal / "segments.npy", mmap_mode="r")
    with (out_bal / "segments.csv").open() as f:
        rows_bal = list(csv.DictReader(f))
    with (out_raw / "segments.csv").open() as f:
        rows_raw = list(csv.DictReader(f))

    # Drone segments are untouched by balancing.
    drone_bal = [r for r in rows_bal if r["label"] == "drone"]
    drone_raw = [r for r in rows_raw if r["label"] == "drone"]
    assert [(r["path"], r["start_s"], r["fill"], r["valid_samples"]) for r in drone_bal] == [
        (r["path"], r["start_s"], r["fill"], r["valid_samples"]) for r in drone_raw
    ]

    # Balanced no_drone matches drone's padding rate and valid_samples distribution closely.
    nd_bal = [r for r in rows_bal if r["label"] == "no_drone"]
    nd_raw = [r for r in rows_raw if r["label"] == "no_drone"]
    assert sum(r["fill"] == "pad" for r in nd_raw) == 30  # only the 30 naturally short 0.6s clips
    assert len(nd_bal) > len(nd_raw)  # cutting long clips into shorter intervals produces more segments

    drone_valids = np.array([int(r["valid_samples"]) for r in drone_bal])
    nd_valids = np.array([int(r["valid_samples"]) for r in nd_bal])
    nd_long_valids = np.array([int(r["valid_samples"]) for r in nd_bal if int(r["valid_samples"]) != round(0.6 * sr)])
    assert abs((drone_valids < sr).mean() - (nd_valids < sr).mean()) < 0.05
    for v in (round(0.5 * sr), round(0.75 * sr), sr):
        assert abs((drone_valids == v).mean() - (nd_long_valids == v).mean()) < 0.05

    # Check actual audio slices and zero-padding for every no_drone segment.
    for row in nd_bal:
        idx = int(row["index"])
        valid = int(row["valid_samples"])
        start = round(float(row["start_s"]) * sr)
        src, _ = sf.read(raw / row["path"], dtype="int16")
        np.testing.assert_array_equal(segs_bal[idx, :valid], src[start : start + valid])
        if valid < sr:
            assert row["fill"] == "pad"
            assert not segs_bal[idx, valid:].any()
        else:
            assert row["fill"] == "none"


def test_segment_dataset_balance_padding_noop_when_no_class_padded(tmp_path):
    sr = 1600
    spec = [("drone", "a", 2.0, 100), ("no_drone", "b", 3.0, 200)]
    raw, kept = _write_kept_dataset(tmp_path, spec, sr=sr)

    out = segment_dataset(kept, raw, tmp_path / "out", window_s=1.0, short="pad", balance_padding=True)
    with (out / "segments.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    assert all(r["fill"] == "none" and int(r["valid_samples"]) == sr for r in rows)


def test_segment_dataset_balance_padding_multiclass_and_deterministic(tmp_path):
    sr = 1600
    spec = (
        [("class_a", f"a{i}", 0.5, 100) for i in range(10)]
        + [("class_b", f"b{i}", 3.0, 200) for i in range(5)]
        + [("class_c", f"c{i}", 2.5, 300) for i in range(5)]
    )
    raw, kept = _write_kept_dataset(tmp_path, spec, sr=sr)

    out1 = segment_dataset(kept, raw, tmp_path / "out1", window_s=1.0, short="pad", balance_padding=True, seed=123)
    out2 = segment_dataset(kept, raw, tmp_path / "out2", window_s=1.0, short="pad", balance_padding=True, seed=123)

    np.testing.assert_array_equal(np.load(out1 / "segments.npy"), np.load(out2 / "segments.npy"))
    assert (out1 / "segments.csv").read_text() == (out2 / "segments.csv").read_text()

    with (out1 / "segments.csv").open() as f:
        rows = list(csv.DictReader(f))
    for label in ("class_a", "class_b", "class_c"):
        lrows = [r for r in rows if r["label"] == label]
        assert len(lrows) > 0
        assert all(r["fill"] == "pad" and int(r["valid_samples"]) == sr // 2 for r in lrows)
