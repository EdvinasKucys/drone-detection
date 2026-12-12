import json

import librosa
import numpy as np

from drone_detection.preprocessing.features import FeatureConfig, extract_dataset, extract_features

CONFIG = FeatureConfig()


def _reference(x):
    mel = librosa.feature.melspectrogram(
        y=x, sr=CONFIG.sample_rate, n_fft=CONFIG.n_fft, hop_length=CONFIG.hop_length, n_mels=CONFIG.n_mels,
        fmin=CONFIG.fmin, fmax=CONFIG.fmax, center=True, pad_mode="constant", power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=CONFIG.top_db)
    return log_mel, librosa.feature.mfcc(S=log_mel, n_mfcc=CONFIG.n_mfcc)


def test_matches_librosa():
    x = np.random.default_rng(0).normal(size=16000).astype(np.float32)
    log_mel, mfcc = extract_features(x)
    ref_log_mel, ref_mfcc = _reference(x)
    assert log_mel.shape == (64, 101) and mfcc.shape == (20, 101)
    np.testing.assert_allclose(log_mel, ref_log_mel, atol=1e-3)
    np.testing.assert_allclose(mfcc, ref_mfcc, atol=1e-2)


def test_batch_equals_single():
    x = np.random.default_rng(1).normal(size=(3, 8000)).astype(np.float32)
    x[1] *= 0.01
    log_mel, mfcc = extract_features(x)
    for i in range(3):
        single_log_mel, single_mfcc = extract_features(x[i])
        np.testing.assert_allclose(log_mel[i], single_log_mel, atol=1e-4)
        np.testing.assert_allclose(mfcc[i], single_mfcc, atol=1e-3)


def test_silence_is_finite():
    log_mel, mfcc = extract_features(np.zeros(16000, dtype=np.float32))
    assert np.isfinite(log_mel).all() and np.isfinite(mfcc).all()


def test_extract_dataset(tmp_path):
    np.save(tmp_path / "segments_zscore.npy", np.random.default_rng(2).normal(size=(5, 16000)).astype(np.float32))
    extract_dataset(tmp_path)
    assert np.load(tmp_path / "logmel.npy").shape == (5, 64, 101)
    assert np.load(tmp_path / "mfcc.npy").shape == (5, 20, 101)
    assert json.loads((tmp_path / "features.json").read_text())["n_mels"] == 64


def test_odd_n_fft_n_frames_matches_output_and_config_validation(tmp_path):
    import pytest

    cfg = FeatureConfig(n_fft=401, n_mels=16, n_mfcc=8)
    x = np.random.default_rng(3).normal(size=(2, 16000)).astype(np.float32)
    lm, mfcc = extract_features(x, cfg)
    assert lm.shape == (2, 16, cfg.n_frames(16000))
    assert mfcc.shape == (2, 8, cfg.n_frames(16000))

    np.save(tmp_path / "segments_zscore.npy", x)
    extract_dataset(tmp_path, cfg)
    assert np.load(tmp_path / "logmel.npy").shape == (2, 16, 100)

    with pytest.raises(ValueError, match="n_mfcc"):
        FeatureConfig(n_mels=10, n_mfcc=20)
    with pytest.raises(ValueError, match="fmax"):
        FeatureConfig(sample_rate=8000, fmax=8000.0)
    with pytest.raises(ValueError, match="n_fft"):
        FeatureConfig(n_fft=0)

