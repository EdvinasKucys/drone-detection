import csv
import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

import drone_detection.prepare as prepare_module
from drone_detection import prepare_data
from drone_detection.preprocessing.features import FeatureConfig

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "ingest_aerial_negatives.py"
_SPEC = importlib.util.spec_from_file_location("ingest_aerial_negatives", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ingest = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ingest
_SPEC.loader.exec_module(ingest)


def _tone(sr: int, duration_s: float, freq: float = 440.0, channels: int = 1) -> np.ndarray:
    t = np.arange(int(round(sr * duration_s)), dtype=np.float32) / sr
    wave = 0.25 * np.sin(2.0 * np.pi * freq * t)
    if channels == 1:
        return wave
    return np.stack([wave, wave * 0.5], axis=1)


def _make_fake_aerosonic(root: Path) -> Path:
    sr = 22_050
    (root / "audio" / "0").mkdir(parents=True)
    (root / "audio" / "1").mkdir(parents=True)

    # Silence clip (class=0) -> should be ignored.
    sf.write(root / "audio" / "0" / "000000_silence.wav", _tone(sr, 5.0), sr, subtype="PCM_16")
    # Turboprop train clip: 6s total, offset=1s, duration=3s -> trimmed output should be 3s at 16 kHz.
    sf.write(root / "audio" / "1" / "TP1.wav", _tone(sr, 6.0, 300.0), sr, subtype="PCM_16")
    # Piston test clip -> goes to holdout when split="train".
    sf.write(root / "audio" / "1" / "P1_test.wav", _tone(sr, 4.0, 220.0), sr, subtype="PCM_16")
    # Four 2s turbofan train clips -> test max_turbofan_minutes capping.
    for i in range(4):
        sf.write(root / "audio" / "1" / f"TF{i}.wav", _tone(sr, 2.0, 500.0 + i * 20), sr, subtype="PCM_16")

    rows = [
        {"train-test": "train", "fold": "1", "filename": "000000_silence.wav", "class": "0", "subclass": "0", "offset": "0", "duration": "5", "file_length": "5"},
        {"train-test": "train", "fold": "1", "filename": "TP1.wav", "class": "1", "subclass": "2", "offset": "1", "duration": "3", "file_length": "6"},
        {"train-test": "test", "fold": "test", "filename": "P1_test.wav", "class": "1", "subclass": "1", "offset": "0.5", "duration": "2.5", "file_length": "4"},
        *[
            {"train-test": "train", "fold": "2", "filename": f"TF{i}.wav", "class": "1", "subclass": "3", "offset": "0", "duration": "2", "file_length": "2"}
            for i in range(4)
        ],
    ]
    with (root / "sample_meta.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return root


def _make_fake_mad(root: Path) -> Path:
    sr = 48_000
    (root / "training" / "001").mkdir(parents=True)
    (root / "training" / "002").mkdir(parents=True)
    (root / "test" / "003").mkdir(parents=True)

    # Stereo 48 kHz helicopter + mono fighter + gunshot (ignored) + test helicopter (holdout).
    sf.write(root / "training" / "001" / "1.wav", _tone(sr, 2.0, 120.0, channels=2), sr, subtype="PCM_16")
    sf.write(root / "training" / "002" / "1.wav", _tone(sr, 2.5, 600.0, channels=1), sr, subtype="PCM_16")
    sf.write(root / "training" / "002" / "2.wav", _tone(sr, 2.0, 900.0, channels=1), sr, subtype="PCM_16")
    sf.write(root / "test" / "003" / "9.wav", _tone(sr, 1.5, 130.0, channels=1), sr, subtype="PCM_16")

    with (root / "training.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label"])
        writer.writeheader()
        writer.writerow({"path": "training/001/1.wav", "label": "5"})  # helicopter
        writer.writerow({"path": "training/002/1.wav", "label": "6"})  # fighter (same filename 1.wav in different video dir)
        writer.writerow({"path": "training/002/2.wav", "label": "1"})  # shooting -> excluded by default

    with (root / "test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label"])
        writer.writeheader()
        writer.writerow({"path": "test/003/9.wav", "label": "5"})  # helicopter test
    return root


def test_ingest_aerosonic_trim_cap_holdout_and_zip(tmp_path):
    aero_dir = _make_fake_aerosonic(tmp_path / "aero_src")
    zip_path = tmp_path / "aero.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in aero_dir.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(aero_dir))

    out_dir = tmp_path / "no_drone"
    holdout_dir = tmp_path / "holdout"
    stats = ingest.ingest_aerosonicdb(
        zip_path,
        out_dir,
        split="train",
        holdout_dir=holdout_dir,
        trim=True,
        max_turbofan_minutes=4.0 / 60.0,  # 4 seconds cap -> keeps 2 of the 4 2s turbofan clips
        seed=0,
    )

    assert stats.written_files["aerosonic_turboprop"] == 1
    assert stats.written_files["aerosonic_turbofan"] == 2
    assert "aerosonic_piston" not in stats.written_files
    assert stats.holdout_files["aerosonic_piston"] == 1

    tp_wav = out_dir / "aerial" / "aerosonic_turboprop" / "aerosonic_TP1.wav"
    info = sf.info(tp_wav)
    assert info.samplerate == 16_000 and info.channels == 1 and info.subtype == "PCM_16"
    assert abs(info.duration - 3.0) < 0.01

    holdout_wav = holdout_dir / "aerosonic_piston" / "aerosonic_P1_test.wav"
    assert abs(sf.info(holdout_wav).duration - 2.5) < 0.01


def test_ingest_mad_resampling_and_end_to_end_prepare_data(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_module, "PROJECT_ROOT", tmp_path)
    raw = tmp_path / "data" / "raw" / "detection"
    (raw / "drone").mkdir(parents=True)
    (raw / "no_drone").mkdir(parents=True)

    # Create DADS-like 16 kHz drone & no_drone files.
    rng = np.random.default_rng(0)
    for i in range(12):
        sf.write(raw / "drone" / f"dads_{i}.wav", rng.integers(-3000, 3000, 2 * 16_000, dtype=np.int16), 16_000, subtype="PCM_16")
        sf.write(raw / "no_drone" / f"dads_{i}.wav", rng.integers(-3000, 3000, 2 * 16_000, dtype=np.int16), 16_000, subtype="PCM_16")

    mad_dir = _make_fake_mad(tmp_path / "mad_src")
    aero_dir = _make_fake_aerosonic(tmp_path / "aero_src")
    holdout_dir = tmp_path / "holdout"

    mad_stats = ingest.ingest_mad(mad_dir, raw / "no_drone", split="train", holdout_dir=holdout_dir)
    aero_stats = ingest.ingest_aerosonicdb(aero_dir, raw / "no_drone", split="train", max_turbofan_minutes=None)

    assert mad_stats.written_files["mad_helicopter"] == 1
    assert mad_stats.written_files["mad_fighter"] == 1
    assert "mad_shooting" not in mad_stats.written_files
    assert mad_stats.holdout_files["mad_helicopter"] == 1
    assert aero_stats.written_files["aerosonic_turboprop"] == 1

    # Verify stereo 48 kHz MAD file was converted cleanly to mono 16 kHz PCM_16.
    heli_wav = raw / "no_drone" / "aerial" / "mad_helicopter" / "mad_train_001_1.wav"
    info = sf.info(heli_wav)
    assert info.samplerate == 16_000 and info.channels == 1 and info.subtype == "PCM_16"
    assert abs(info.duration - 2.0) < 0.01

    # End-to-end: prepare_data cleans, segments (short="drop"), and balances 50/50 aerial vs DADS inside no_drone!
    data = prepare_data(
        feature="logmel",
        raw_dir=raw,
        window_s=1.0,
        short="drop",
        dataset_size=24,
        source_weights={"no_drone": {"aerial": 0.5, "*": 0.5}},
        feature_config=FeatureConfig(n_mels=16, n_mfcc=8),
        workers=1,
        verbose=False,
    )
    assert len(data.train) + len(data.val) + len(data.test) == 24
    nd_rows = []
    for name in ("train", "val", "test"):
        with (data.splits_dir / f"{name}.csv").open() as f:
            nd_rows.extend(r for r in csv.DictReader(f) if r["label"] == "no_drone")
    assert len(nd_rows) == 12
    assert sum(r["path"].startswith("no_drone/aerial/") for r in nd_rows) == 6
    assert sum(r["path"].startswith("no_drone/dads_") for r in nd_rows) == 6


def test_convert_rejects_underflow_silence_and_notrim_cap_uses_file_length(tmp_path):
    # Float audio below 0.5 / 32767 rounds to all-zero int16 -> must be skipped.
    tiny = np.full(16_000, 1e-6, dtype=np.float32)
    src = tmp_path / "tiny.wav"
    dst = tmp_path / "out.wav"
    sf.write(src, tiny, 16_000, subtype="FLOAT")
    assert ingest.convert_and_write_wav(src, dst) is None
    assert not dst.exists()

    # With trim=False, turbofan cap should use file_length (6s), not trimmed duration (1s).
    aero = tmp_path / "aero_notrim"
    (aero / "audio" / "1").mkdir(parents=True)
    rows = []
    for i in range(4):
        sf.write(aero / "audio" / "1" / f"TF{i}.wav", _tone(16_000, 6.0, 400.0 + i * 10), 16_000, subtype="PCM_16")
        rows.append(
            {"train-test": "train", "fold": "1", "filename": f"TF{i}.wav", "class": "1", "subclass": "3", "offset": "1", "duration": "1", "file_length": "6"}
        )
    with (aero / "sample_meta.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    stats = ingest.ingest_aerosonicdb(
        aero,
        tmp_path / "no_drone",
        split="train",
        trim=False,
        max_turbofan_minutes=12.0 / 60.0,  # 12s cap -> keeps 2 x 6s files, not all 4
        seed=0,
    )
    assert stats.written_files["aerosonic_turbofan"] == 2

