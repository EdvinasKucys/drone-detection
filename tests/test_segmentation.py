import csv

import numpy as np
import pytest
import soundfile as sf

from drone_detection.preprocessing.segmentation import segment, segment_dataset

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
