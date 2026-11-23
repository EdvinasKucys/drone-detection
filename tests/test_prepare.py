import numpy as np
import pytest
import soundfile as sf

import drone_detection.prepare as prepare_module
from drone_detection import prepare_data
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


def test_end_to_end_and_caching(project, capsys):
    data = prepare_data(raw_dir=project, workers=1, verbose=True, feature_config=FeatureConfig(n_mels=16, n_mfcc=8))
    assert data.label_map == {"no_drone": 0, "drone": 1}
    assert len(data.train) + len(data.val) + len(data.test) == 20 + 10 * 3
    x, y = data.train[0]
    assert x.shape == (16, 101)

    mfcc_train, _, _ = data.load("mfcc")
    zscore_train, _, _ = data.load("zscore")
    assert mfcc_train[0][0].shape == (8, 101)
    assert zscore_train[0][0].shape == (SR,)
    np.testing.assert_array_equal(mfcc_train.indices, data.train.indices)

    capsys.readouterr()
    prepare_data(raw_dir=project, workers=1, feature_config=FeatureConfig(n_mels=16, n_mfcc=8))
    assert capsys.readouterr().out.count("up to date") == 5

    prepare_data(raw_dir=project, workers=1, feature_config=FeatureConfig(n_mels=16, n_mfcc=8), seed=7)
    out = capsys.readouterr().out
    assert out.count("up to date") == 4 and "[split] running" in out


def test_missing_data_has_helpful_error(tmp_path):
    (tmp_path / "drone").mkdir()
    with pytest.raises(FileNotFoundError, match="download"):
        prepare_data(raw_dir=tmp_path)
