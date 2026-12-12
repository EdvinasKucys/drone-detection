import csv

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
    assert data.segments_dir.name == "segments_1.0s_pad_balanced"
    # With balance_padding=True, 3.0s no_drone clips are cut into 0.6s chunks (5 per clip) to match drone.
    assert len(data.train) + len(data.val) + len(data.test) == 20 + 10 * 5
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

    # Disabling balance_padding uses a separate segments folder and keeps the unbalanced counts.
    unbal = prepare_data(
        raw_dir=project, workers=1, balance_padding=False, feature_config=FeatureConfig(n_mels=16, n_mfcc=8)
    )
    assert unbal.segments_dir.name == "segments_1.0s_pad"
    assert len(unbal.train) + len(unbal.val) + len(unbal.test) == 20 + 10 * 3

    # Re-running the balanced version with the last balanced seed is still fully cached.
    capsys.readouterr()
    prepare_data(raw_dir=project, workers=1, feature_config=cfg, seed=7)
    assert capsys.readouterr().out.count("up to date") == 3


def test_prepare_data_balances_padding_across_varied_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_module, "PROJECT_ROOT", tmp_path)
    rng = np.random.default_rng(1)
    raw = tmp_path / "data" / "raw" / "detection"
    (raw / "drone").mkdir(parents=True)
    (raw / "no_drone").mkdir(parents=True)

    # Drone: mostly short clips (0.5s, 0.75s) plus some full-length clips (2.0s).
    for i in range(40):
        sf.write(raw / "drone" / f"s50_{i}.wav", rng.integers(-3000, 3000, int(0.5 * SR), dtype=np.int16), SR, subtype="PCM_16")
    for i in range(15):
        sf.write(raw / "drone" / f"s75_{i}.wav", rng.integers(-3000, 3000, int(0.75 * SR), dtype=np.int16), SR, subtype="PCM_16")
    for i in range(10):
        sf.write(raw / "drone" / f"long_{i}.wav", rng.integers(-3000, 3000, int(2.0 * SR), dtype=np.int16), SR, subtype="PCM_16")

    # No-drone: all >= 1.0s with varied clip lengths.
    for i, dur in enumerate([1.0, 1.3, 1.8, 2.5, 3.4, 4.0, 5.2] * 5):
        sf.write(raw / "no_drone" / f"nd_{i}.wav", rng.integers(-3000, 3000, int(dur * SR), dtype=np.int16), SR, subtype="PCM_16")

    cfg = FeatureConfig(n_mels=16, n_mfcc=8)
    data = prepare_data(feature="zscore", raw_dir=raw, workers=1, verbose=False, feature_config=cfg, dtype="float32")

    with (data.segments_dir / "segments.csv").open() as f:
        rows = list(csv.DictReader(f))
    drone_rows = [r for r in rows if r["label"] == "drone"]
    nd_rows = [r for r in rows if r["label"] == "no_drone"]

    drone_pad_rate = sum(r["fill"] == "pad" for r in drone_rows) / len(drone_rows)
    nd_pad_rate = sum(r["fill"] == "pad" for r in nd_rows) / len(nd_rows)
    assert abs(drone_pad_rate - nd_pad_rate) < 0.1

    # Verify z-score normalization respects valid_samples on newly padded no_drone segments.
    zscore_all = np.load(data.segments_dir / "segments_zscore.npy", mmap_mode="r")
    padded_nd = [r for r in nd_rows if r["fill"] == "pad"]
    unpadded_nd = [r for r in nd_rows if r["fill"] == "none"]
    assert len(padded_nd) > 0 and len(unpadded_nd) > 0
    for r in padded_nd[:10]:
        seg = zscore_all[int(r["index"])]
        valid = int(r["valid_samples"])
        assert abs(seg[:valid].mean()) < 1e-4
        assert abs(seg[:valid].std() - 1.0) < 1e-3
        assert not seg[valid:].any()

    # Recordings still stay grouped within one split.
    split_paths = {}
    for name in ("train", "val", "test"):
        with (data.splits_dir / f"{name}.csv").open() as f:
            split_paths[name] = {r["path"] for r in csv.DictReader(f)}
    assert not (split_paths["train"] & split_paths["val"])
    assert not (split_paths["train"] & split_paths["test"])
    assert not (split_paths["val"] & split_paths["test"])


def test_prepare_data_dataset_size_int_and_float(project, capsys):
    cfg = FeatureConfig(n_mels=16, n_mfcc=8)
    # Full balanced dataset has 20 drone + 50 no_drone = 70 segments.
    full = prepare_data(raw_dir=project, workers=1, verbose=False, feature_config=cfg)
    full_total = len(full.train) + len(full.val) + len(full.test)
    assert full_total == 70

    # Integer dataset_size: exact count, balanced classes, only [split] re-runs.
    capsys.readouterr()
    sub_int = prepare_data(raw_dir=project, workers=1, verbose=True, feature_config=cfg, dataset_size=30)
    out = capsys.readouterr().out
    assert out.count("up to date") == 2 and "[split] running" in out
    assert len(sub_int.train) + len(sub_int.val) + len(sub_int.test) == 30
    all_labels = np.concatenate([sub_int.train.labels, sub_int.val.labels, sub_int.test.labels])
    assert abs(int((all_labels == 0).sum()) - int((all_labels == 1).sum())) <= 1

    # Float dataset_size: proportion of total, balanced classes, only [split] re-runs.
    capsys.readouterr()
    sub_float = prepare_data(raw_dir=project, workers=1, verbose=True, feature_config=cfg, dataset_size=0.4)
    out = capsys.readouterr().out
    assert out.count("up to date") == 2 and "[split] running" in out
    assert len(sub_float.train) + len(sub_float.val) + len(sub_float.test) == round(0.4 * full_total)
    all_labels = np.concatenate([sub_float.train.labels, sub_float.val.labels, sub_float.test.labels])
    assert abs(int((all_labels == 0).sum()) - int((all_labels == 1).sum())) <= 1

    # Re-calling with same dataset_size is fully cached (3/3 up to date).
    capsys.readouterr()
    prepare_data(raw_dir=project, workers=1, verbose=True, feature_config=cfg, dataset_size=0.4)
    assert capsys.readouterr().out.count("up to date") == 3

    # Cache distinguishes float 1.0 (100% of data) from int 1 (1 observation).
    as_frac = prepare_data(raw_dir=project, workers=1, verbose=False, feature_config=cfg, dataset_size=1.0)
    assert len(as_frac.train) + len(as_frac.val) + len(as_frac.test) == full_total
    as_count = prepare_data(raw_dir=project, workers=1, verbose=False, feature_config=cfg, dataset_size=1)
    assert len(as_count.train) + len(as_count.val) + len(as_count.test) == 1

    # Invalid dataset_size fails immediately.
    with pytest.raises(ValueError):
        prepare_data(raw_dir=project, workers=1, verbose=False, dataset_size=1.5)
    with pytest.raises(ValueError):
        prepare_data(raw_dir=project, workers=1, verbose=False, dataset_size=True)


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


def test_prepare_data_source_weights_and_caching(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(prepare_module, "PROJECT_ROOT", tmp_path)
    rng = np.random.default_rng(7)
    raw = tmp_path / "data" / "raw" / "detection"
    (raw / "drone").mkdir(parents=True)
    (raw / "no_drone").mkdir(parents=True)
    (raw / "no_drone" / "aerial" / "mad_helicopter").mkdir(parents=True)

    # 30 drone (2s each = 60 segs), 40 DADS no_drone (2s = 80 segs), 10 aerial no_drone (2s = 20 segs).
    for i in range(30):
        sf.write(raw / "drone" / f"dads_{i}.wav", rng.integers(-3000, 3000, 2 * SR, dtype=np.int16), SR, subtype="PCM_16")
    for i in range(40):
        sf.write(raw / "no_drone" / f"dads_{i}.wav", rng.integers(-3000, 3000, 2 * SR, dtype=np.int16), SR, subtype="PCM_16")
    for i in range(10):
        sf.write(
            raw / "no_drone" / "aerial" / "mad_helicopter" / f"h_{i}.wav",
            rng.integers(-3000, 3000, 2 * SR, dtype=np.int16),
            SR,
            subtype="PCM_16",
        )

    cfg = FeatureConfig(n_mels=16, n_mfcc=8)
    sw = {"no_drone": {"aerial": 0.5, "*": 0.5}}
    data = prepare_data(
        raw_dir=raw,
        window_s=1.0,
        short="drop",
        dataset_size=40,
        source_weights=sw,
        workers=1,
        verbose=True,
        feature_config=cfg,
    )
    assert len(data.train) + len(data.val) + len(data.test) == 40

    # Check exact 50/50 split between aerial and DADS inside no_drone across all splits.
    nd_rows = []
    for name in ("train", "val", "test"):
        with (data.splits_dir / f"{name}.csv").open() as f:
            nd_rows.extend(r for r in csv.DictReader(f) if r["label"] == "no_drone")
    assert len(nd_rows) == 20
    assert sum(r["path"].startswith("no_drone/aerial/") for r in nd_rows) == 10
    assert sum(r["path"].startswith("no_drone/dads_") for r in nd_rows) == 10

    # Re-calling with same source_weights is fully cached (3/3 up to date).
    capsys.readouterr()
    prepare_data(
        raw_dir=raw,
        window_s=1.0,
        short="drop",
        dataset_size=40,
        source_weights=sw,
        workers=1,
        verbose=True,
        feature_config=cfg,
    )
    assert capsys.readouterr().out.count("up to date") == 3

    # Changing source_weights only re-runs [split].
    prepare_data(
        raw_dir=raw,
        window_s=1.0,
        short="drop",
        dataset_size=40,
        source_weights={"no_drone": {"aerial": 0.25, "*": 0.75}},
        workers=1,
        verbose=True,
        feature_config=cfg,
    )
    out = capsys.readouterr().out
    assert out.count("up to date") == 2 and "[split] running" in out


def test_gitkeep_only_raw_dir_raises_without_poisoning_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_module, "PROJECT_ROOT", tmp_path)
    raw = tmp_path / "data" / "raw" / "detection"
    (raw / "drone").mkdir(parents=True)
    (raw / "no_drone").mkdir(parents=True)
    (raw / "drone" / ".gitkeep").touch()
    (raw / "no_drone" / ".gitkeep").touch()

    with pytest.raises(FileNotFoundError, match="download"):
        prepare_data(raw_dir=raw, workers=1, verbose=False)
    assert not (tmp_path / "data" / "processed" / "detection" / "cleaning" / "_stage_cleaning.json").exists()


def test_sample_rate_mismatch_with_feature_config_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_module, "PROJECT_ROOT", tmp_path)
    raw = tmp_path / "data" / "raw" / "cls"
    rng = np.random.default_rng(0)
    for lbl in ("a", "b"):
        (raw / lbl).mkdir(parents=True)
        for i in range(4):
            sf.write(raw / lbl / f"{i}.wav", rng.integers(-3000, 3000, 22050, dtype=np.int16), 22050, subtype="PCM_16")

    # Default FeatureConfig assumes 16000 Hz -> must fail fast.
    with pytest.raises(ValueError, match="sample rate"):
        prepare_data(feature="logmel", raw_dir=raw, workers=1, verbose=False)

    # zscore works, and lazy load("logmel") with mismatched FeatureConfig also fails fast.
    zdata = prepare_data(feature="zscore", raw_dir=raw, workers=1, verbose=False, dtype="float32")
    with pytest.raises(ValueError, match="sample rate"):
        zdata.load("logmel")

    # Matching FeatureConfig succeeds cleanly.
    cfg_22k = FeatureConfig(sample_rate=22050, fmax=11025.0, n_mels=16, n_mfcc=8)
    data = prepare_data(feature="logmel", raw_dir=raw, workers=1, verbose=False, feature_config=cfg_22k)
    assert data.train[0][0].shape[0] == 16


def test_negative_ratios_and_duplicate_features(project):
    with pytest.raises(ValueError, match="non-negative"):
        prepare_data(train=1.2, val=-0.1, test=-0.1, raw_dir=project)

    cfg = FeatureConfig(n_mels=16, n_mfcc=8)
    data = prepare_data(feature=["logmel", "logmel"], raw_dir=project, workers=1, verbose=False, feature_config=cfg)
    assert data.feature == ["logmel"]
    assert data.train.features == ["logmel"]


