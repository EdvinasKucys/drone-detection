import numpy as np
import soundfile as sf

from drone_detection.preprocessing.cleaning import clean_dataset

SR = 16000


def _write(path, seconds, seed=0, silent=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * SR)
    audio = np.zeros(n, dtype=np.int16) if silent else np.random.default_rng(seed).integers(-3000, 3000, n, dtype=np.int16)
    sf.write(path, audio, SR, subtype="PCM_16")


def test_clean_dataset(tmp_path):
    _write(tmp_path / "drone/ok.wav", 1.0, seed=1)
    _write(tmp_path / "drone/ok_copy.wav", 1.0, seed=1)
    _write(tmp_path / "drone/short.wav", 0.3, seed=2)
    _write(tmp_path / "drone/exactly_min.wav", 0.5, seed=3)
    _write(tmp_path / "drone/conflict.wav", 1.0, seed=4)
    _write(tmp_path / "no_drone/conflict.wav", 1.0, seed=4)
    _write(tmp_path / "no_drone/silent.wav", 2.0, silent=True)
    _write(tmp_path / "no_drone/ok.wav", 2.0, seed=5)
    (tmp_path / "no_drone/broken.wav").write_bytes(b"not audio")
    (tmp_path / "no_drone/zero_length.wav").write_bytes(b"")

    kept, removed = clean_dataset(tmp_path, min_duration_s=0.5, workers=1)

    assert sorted(i.path for i in kept) == ["drone/exactly_min.wav", "drone/ok.wav", "no_drone/ok.wav"]
    assert {i.path: i.reason for i in removed} == {
        "drone/ok_copy.wav": "duplicate",
        "drone/short.wav": "too_short",
        "drone/conflict.wav": "label_conflict",
        "no_drone/conflict.wav": "label_conflict",
        "no_drone/silent.wav": "empty",
        "no_drone/broken.wav": "unreadable",
        "no_drone/zero_length.wav": "unreadable",
    }
    assert next(i for i in removed if i.path == "drone/ok_copy.wav").duplicate_of == "drone/ok.wav"


def test_too_short_not_masked_by_rounding(tmp_path):
    from drone_detection.preprocessing.cleaning import inspect_file

    (tmp_path / "drone").mkdir()
    # 23,999 samples @ 48 kHz = 0.499979s (< 0.5s), which rounds to 0.5000 at 4 decimals.
    sf.write(tmp_path / "drone" / "almost.wav", np.full(23999, 100, dtype=np.int16), 48000, subtype="PCM_16")
    info = inspect_file(tmp_path, "drone/almost.wav", "drone", min_duration_s=0.5)
    assert info.reason == "too_short"

