import numpy as np
import pytest
import soundfile as sf

import drone_detection.prepare as prepare_module
from drone_detection import prepare_data
from drone_detection.preprocessing import cleaning, features, normalization, segmentation
from drone_detection.preprocessing.features import FeatureConfig

SR = 16000


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_module, "PROJECT_ROOT", tmp_path)
    rng = np.random.default_rng(0)
    raw = tmp_path / "data" / "raw" / "detection"
    for label, n, seconds in (("drone", 20, 0.6), ("no_drone", 10, 3.0)):
        (raw / label).mkdir(parents=True)
        for i in range(n):
            audio = rng.integers(-3000, 3000, int(seconds * SR), dtype=np.int16)
            sf.write(raw / label / f"{i}.wav", audio, SR, subtype="PCM_16")
    return raw


def test_end_to_end_lazy_features_and_caching(project, capsys):
    cfg = FeatureConfig(n_mels=16, n_mfcc=8)
    data = prepare_data(raw_dir=project, workers=1, verbose=True, feature_config=cfg)
    assert data.label_map == {"no_drone": 0, "drone": 1}
    assert len(data.train) + len(data.val) + len(data.test) == 20 + 10 * 3
    x, y = data.train[0]
    assert x.shape == (16, 101) and x.dtype == np.float32

    # Only the requested feature is written on disk (as float16 by default), with no intermediates.
    assert (data.segments_dir / "logmel.npy").exists()
    assert np.load(data.segments_dir / "logmel.npy", mmap_mode="r").dtype == np.float16
    assert not (data.segments_dir / "segments.npy").exists()
    assert not (data.segments_dir / "segments_zscore.npy").exists()
    assert not (data.segments_dir / "mfcc.npy").exists()

    # Requesting other features via data.load(...) computes them on demand without segments.npy.
    mfcc_train, _, _ = data.load("mfcc")
    assert (data.segments_dir / "mfcc.npy").exists()
    assert not (data.segments_dir / "segments_zscore.npy").exists()
    assert not (data.segments_dir / "segments.npy").exists()

    zscore_train, _, _ = data.load("zscore")
    assert (data.segments_dir / "segments_zscore.npy").exists()
    assert not (data.segments_dir / "segments.npy").exists()
    assert mfcc_train[0][0].shape == (8, 101) and mfcc_train[0][0].dtype == np.float32
    assert zscore_train[0][0].shape == (SR,) and zscore_train[0][0].dtype == np.float32
    np.testing.assert_array_equal(mfcc_train.indices, data.train.indices)

    capsys.readouterr()
    prepare_data(raw_dir=project, workers=1, feature_config=cfg)
    assert capsys.readouterr().out.count("up to date") == 3

    prepare_data(raw_dir=project, workers=1, feature_config=cfg, seed=7)
    out = capsys.readouterr().out
    assert out.count("up to date") == 2 and "[split] running" in out


def test_multi_feature_single_pass_and_small_chunk_buffer(project, monkeypatch):
    monkeypatch.setattr(prepare_module, "STREAM_CHUNK_ROWS", 4)
    cfg = FeatureConfig(n_mels=16, n_mfcc=8)
    data = prepare_data(feature=["logmel", "mfcc"], raw_dir=project, workers=1, verbose=False, feature_config=cfg)

    assert (data.segments_dir / "logmel.npy").exists()
    assert (data.segments_dir / "mfcc.npy").exists()
    assert not (data.segments_dir / "segments.npy").exists()
    assert not (data.segments_dir / "segments_zscore.npy").exists()

    xs, y = data.train[0]
    assert xs["logmel"].shape == (16, 101) and xs["logmel"].dtype == np.float32
    assert xs["mfcc"].shape == (8, 101) and xs["mfcc"].dtype == np.float32
    assert y in (0, 1)


def test_streaming_matches_step_by_step_pipeline_and_float16_halves_size(project, tmp_path):
    cfg = FeatureConfig(n_mels=16, n_mfcc=8)

    # Reference step-by-step pipeline
    ref_clean = tmp_path / "ref_clean"
    ref_seg = tmp_path / "ref_seg"
    cleaning.run_cleaning(project, ref_clean, workers=1)
    segmentation.segment_dataset(ref_clean / "kept.csv", project, ref_seg)
    normalization.normalize_dataset(ref_seg)
    features.extract_dataset(ref_seg, cfg)

    ref_logmel = np.load(ref_seg / "logmel.npy")
    ref_mfcc = np.load(ref_seg / "mfcc.npy")
    ref_zscore = np.load(ref_seg / "segments_zscore.npy")

    # Streaming float32 matches bit-for-bit / within float32 tolerance
    data32 = prepare_data(
        feature=["logmel", "mfcc", "zscore"],
        raw_dir=project,
        workers=1,
        verbose=False,
        feature_config=cfg,
        dtype="float32",
    )
    np.testing.assert_allclose(np.load(data32.segments_dir / "segments_zscore.npy"), ref_zscore, atol=1e-6)
    np.testing.assert_allclose(np.load(data32.segments_dir / "logmel.npy"), ref_logmel, atol=1e-5)
    np.testing.assert_allclose(np.load(data32.segments_dir / "mfcc.npy"), ref_mfcc, atol=1e-5)
    size32 = (data32.segments_dir / "logmel.npy").stat().st_size

    # Switching to float16 halves file size and preserves values closely
    data16 = prepare_data(
        feature="logmel",
        raw_dir=project,
        workers=1,
        verbose=False,
        feature_config=cfg,
        dtype="float16",
    )
    assert not (data16.segments_dir / "segments_zscore.npy").exists()
    assert not (data16.segments_dir / "mfcc.npy").exists()
    size16 = (data16.segments_dir / "logmel.npy").stat().st_size
    assert size16 < size32 * 0.55
    np.testing.assert_allclose(np.load(data16.segments_dir / "logmel.npy").astype(np.float32), ref_logmel, atol=0.1)

    # Lazy mfcc computed from float16 logmel.npy also matches closely
    data16.load("mfcc")
    np.testing.assert_allclose(np.load(data16.segments_dir / "mfcc.npy").astype(np.float32), ref_mfcc, atol=0.25)


def test_cleans_up_legacy_segments_npy_and_invalidates_stats(project):
    cfg1 = FeatureConfig(n_mels=16, n_mfcc=8)
    data = prepare_data(feature="logmel", raw_dir=project, workers=1, verbose=False, feature_config=cfg1)
    assert (data.splits_dir / "stats_logmel.npz").exists()

    # Simulate legacy segments.npy left over from older pipeline version
    legacy_seg = data.segments_dir / "segments.npy"
    legacy_seg.write_bytes(b"legacy")
    assert legacy_seg.exists()

    # Changing feature_config removes legacy segments.npy and rebuilds logmel + stats cleanly
    cfg2 = FeatureConfig(n_mels=32, n_mfcc=8)
    data2 = prepare_data(feature="logmel", raw_dir=project, workers=1, verbose=False, feature_config=cfg2)
    assert not legacy_seg.exists()
    assert data2.train[0][0].shape == (32, 101)
    assert np.load(data2.splits_dir / "stats_logmel.npz")["mean"].shape == (32,)


def test_validation_errors(project, tmp_path):
    with pytest.raises(ValueError, match="feature"):
        prepare_data(feature="invalid", raw_dir=project)
    with pytest.raises(ValueError, match="dtype"):
        prepare_data(dtype="int8", raw_dir=project)
    with pytest.raises(ValueError, match="sum to 1"):
        prepare_data(train=0.5, val=0.5, test=0.5, raw_dir=project)

    empty = tmp_path / "empty_raw"
    (empty / "drone").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="download"):
        prepare_data(raw_dir=empty)
