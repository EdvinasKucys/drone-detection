"""One call that runs the whole data preparation and returns ready-to-train datasets.

    from drone_detection import prepare_data

    data = prepare_data(feature="logmel", window_s=1.0, short="pad")
    data.train, data.val, data.test      # SegmentDataset objects
    mfcc_train, mfcc_val, mfcc_test = data.load("mfcc")
    both_train, both_val, both_test = data.load(["logmel", "mfcc"])   # MultiFeatureDataset objects

Steps: cleaning -> streaming segmentation / z-score / feature extraction -> split.
Only the requested feature(s) are written to disk (as float16 by default), with no
intermediate segments.npy or unused waveform arrays kept on disk. Calling data.load(...)
for another feature computes just that feature on demand. Each step stores the settings
it ran with so re-running a notebook skips up-to-date work.
"""

import csv
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal, Sequence

import numpy as np
import soundfile as sf
from tqdm import tqdm

from drone_detection.dataset import FEATURE_FILES, Feature, MultiFeatureDataset, SegmentDataset, load_dataset
from drone_detection.preprocessing import cleaning, features, normalization, segmentation
from drone_detection.preprocessing.features import FeatureConfig
from drone_detection.preprocessing.segmentation import ShortMode
from drone_detection.splits import split_dataset, summarize, validate_dataset_size, validate_source_weights

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE_FILE = "_stage_{}.json"
LEGACY_STAGE_NAMES = ("segmentation", "normalization", "features")
STREAM_CHUNK_ROWS = 1024

StorageDtype = Literal["float16", "float32"]
STORAGE_DTYPES: dict[StorageDtype, np.dtype] = {
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
}


@dataclass
class PreparedData:
    """Output of prepare_data: the datasets for the chosen feature(s), plus where everything is on disk."""

    feature: Feature | list[Feature]
    train: SegmentDataset | MultiFeatureDataset
    val: SegmentDataset | MultiFeatureDataset
    test: SegmentDataset | MultiFeatureDataset
    segments_dir: Path
    splits_dir: Path
    settings: dict = field(repr=False)
    _ensure_features: Callable[[Sequence[Feature]], None] | None = field(default=None, repr=False)

    @property
    def label_map(self) -> dict[str, int]:
        return self.train.label_map

    def load(self, feature: Feature | Sequence[Feature], standardize: bool = True) -> tuple:
        """(train, val, test) for another feature, or a list of features for multi-branch models.

        "logmel", "mfcc" or "zscore" gives SegmentDatasets; e.g. ["logmel", "mfcc"] gives
        MultiFeatureDatasets whose items are ({"logmel": x1, "mfcc": x2}, y). Same segments, same order.
        Missing features are computed on demand.
        """
        requested = _normalize_features(feature)
        if self._ensure_features is not None:
            self._ensure_features(requested)
        feature_out: Feature | list[Feature] = feature if isinstance(feature, str) else requested
        return tuple(
            load_dataset(self.segments_dir, split, feature_out, self.splits_dir, standardize)
            for split in ("train", "val", "test")
        )

    def summary(self) -> str:
        if isinstance(self.train, MultiFeatureDataset):
            shape = self.train.shapes()
        else:
            shape = self.train.data.shape[1:]
        return f"feature: {self.feature}, input shape per segment: {shape}, labels: {self.label_map}\n" + summarize(self.splits_dir)


def _normalize_features(feature: Feature | Sequence[Feature]) -> list[Feature]:
    if isinstance(feature, str):
        feats: list[Feature] = [feature]
    else:
        feats = list(feature)
    if not feats:
        raise ValueError("feature must be a feature name or a non-empty list, e.g. ['logmel', 'mfcc']")
    for f in feats:
        if f not in FEATURE_FILES:
            raise ValueError(f"feature must be one of {list(FEATURE_FILES)}, got {f!r}")
    return list(dict.fromkeys(feats))


def _marker_path(out_dir: Path, name: str) -> Path:
    return out_dir / STAGE_FILE.format(name)


def _marker_matches(out_dir: Path, name: str, settings: dict) -> bool:
    marker = _marker_path(out_dir, name)
    return marker.exists() and json.loads(marker.read_text()) == settings


def _write_marker(out_dir: Path, name: str, settings: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _marker_path(out_dir, name).write_text(json.dumps(settings, indent=2) + "\n")


def _run_stage(name: str, out_dir: Path, settings: dict, fn: Callable[[], object], force: bool, verbose: bool) -> bool:
    """Run fn unless out_dir already holds this stage's output for exactly these settings. Returns True if it ran."""
    if not force and _marker_matches(out_dir, name, settings):
        if verbose:
            print(f"[{name}] up to date, skipping ({out_dir})")
        return False
    if verbose:
        print(f"[{name}] running ...")
    _marker_path(out_dir, name).unlink(missing_ok=True)
    start = perf_counter()
    result = fn()
    _write_marker(out_dir, name, settings)
    if verbose:
        if isinstance(result, str):
            print(result)
        print(f"[{name}] done in {perf_counter() - start:.0f} s ({out_dir})")
    return True


def _cleanup_stale_files(segments_dir: Path, splits_dir: Path, feat_settings: dict[Feature, dict], force_all: bool) -> None:
    """Remove unused intermediate segments.npy, legacy markers, and any stale feature arrays."""
    if not segments_dir.exists():
        return
    (segments_dir / "segments.npy").unlink(missing_ok=True)
    for legacy in LEGACY_STAGE_NAMES:
        _marker_path(segments_dir, legacy).unlink(missing_ok=True)
    for feat, filename in FEATURE_FILES.items():
        if force_all or not _marker_matches(segments_dir, f"feature_{feat}", feat_settings[feat]):
            (segments_dir / filename).unlink(missing_ok=True)
            _marker_path(segments_dir, f"feature_{feat}").unlink(missing_ok=True)
            (splits_dir / f"stats_{feat}.npz").unlink(missing_ok=True)


def _write_features_json(segments_dir: Path, feature_config: FeatureConfig, source: str) -> None:
    (segments_dir / "features.json").write_text(json.dumps({"source": source, **asdict(feature_config)}, indent=2) + "\n")


def _extract_mfcc_from_logmel(segments_dir: Path, feature_config: FeatureConfig, np_dtype: np.dtype) -> None:
    """Compute mfcc.npy directly from an up-to-date logmel.npy without re-reading raw audio."""
    logmel = np.load(segments_dir / FEATURE_FILES["logmel"], mmap_mode="r")
    n, _, n_frames = logmel.shape
    mfcc_out = np.lib.format.open_memmap(
        segments_dir / FEATURE_FILES["mfcc"], mode="w+", dtype=np_dtype, shape=(n, feature_config.n_mfcc, n_frames)
    )
    for start in tqdm(range(0, n, STREAM_CHUNK_ROWS), unit="chunk"):
        end = start + STREAM_CHUNK_ROWS
        chunk = np.asarray(logmel[start:end], dtype=np.float32)
        mfcc_out[start:end] = features.mfcc_from_log_mel(chunk, feature_config).astype(np_dtype, copy=False)
    mfcc_out.flush()
    _write_features_json(segments_dir, feature_config, "logmel.npy")


def _has_audio_files(raw_dir: Path) -> bool:
    if not raw_dir.is_dir():
        return False
    for label_dir in raw_dir.iterdir():
        if not label_dir.is_dir() or label_dir.name.startswith("."):
            continue
        for path in label_dir.rglob("*"):
            if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in cleaning.AUDIO_EXTENSIONS:
                return True
    return False


def _validate_feature_sample_rate(sample_rate: int, feature_config: FeatureConfig) -> None:
    if sample_rate != feature_config.sample_rate:
        raise ValueError(
            f"audio sample rate ({sample_rate} Hz) does not match feature_config.sample_rate "
            f"({feature_config.sample_rate} Hz); resample audio or pass "
            f"FeatureConfig(sample_rate={sample_rate}, fmax={sample_rate / 2})"
        )


def _extract_from_zscore(
    kept_csv: Path, segments_dir: Path, missing: list[Feature], feature_config: FeatureConfig, np_dtype: np.dtype
) -> None:
    """Compute logmel.npy and/or mfcc.npy from an up-to-date segments_zscore.npy."""
    with Path(kept_csv).open() as f:
        first = next(csv.DictReader(f), None)
    if first is not None:
        _validate_feature_sample_rate(int(first["sample_rate"]), feature_config)

    zscore_arr = np.load(segments_dir / FEATURE_FILES["zscore"], mmap_mode="r")
    n, n_samples = zscore_arr.shape
    n_frames = feature_config.n_frames(n_samples)

    logmel_out = (
        np.lib.format.open_memmap(
            segments_dir / FEATURE_FILES["logmel"], mode="w+", dtype=np_dtype, shape=(n, feature_config.n_mels, n_frames)
        )
        if "logmel" in missing
        else None
    )
    mfcc_out = (
        np.lib.format.open_memmap(
            segments_dir / FEATURE_FILES["mfcc"], mode="w+", dtype=np_dtype, shape=(n, feature_config.n_mfcc, n_frames)
        )
        if "mfcc" in missing
        else None
    )
    for start in tqdm(range(0, n, STREAM_CHUNK_ROWS), unit="chunk"):
        end = start + STREAM_CHUNK_ROWS
        chunk = np.asarray(zscore_arr[start:end], dtype=np.float32)
        lm = features.log_mel_spectrogram(chunk, feature_config)
        if logmel_out is not None:
            logmel_out[start:end] = lm.astype(np_dtype, copy=False)
        if mfcc_out is not None:
            mfcc_out[start:end] = features.mfcc_from_log_mel(lm, feature_config).astype(np_dtype, copy=False)
    if logmel_out is not None:
        logmel_out.flush()
    if mfcc_out is not None:
        mfcc_out.flush()
    _write_features_json(segments_dir, feature_config, "segments_zscore.npy")


def _stream_segments_and_features(
    kept_csv: Path,
    raw_dir: Path,
    segments_dir: Path,
    window_s: float,
    hop_s: float | None,
    short: ShortMode,
    balance_padding: bool,
    min_std: float,
    feature_config: FeatureConfig,
    missing: list[Feature],
    need_csv: bool,
    np_dtype: np.dtype,
) -> int:
    """Stream raw audio -> windows -> z-score -> requested feature memmaps, without saving segments.npy."""
    with Path(kept_csv).open() as f:
        files = list(csv.DictReader(f))
    if not files:
        raise ValueError(f"no audio files left after cleaning ({kept_csv})")

    sample_rates = {int(row["sample_rate"]) for row in files}
    if len(sample_rates) != 1:
        raise ValueError(f"all files must share one sample rate, found {sorted(sample_rates)}; resample first")
    sample_rate = sample_rates.pop()
    if "logmel" in missing or "mfcc" in missing:
        _validate_feature_sample_rate(sample_rate, feature_config)
    window = round(window_s * sample_rate)
    hop = round((hop_s if hop_s is not None else window_s) * sample_rate)

    plans, counts = segmentation.plan_dataset_segments(files, raw_dir, window, hop, short, balance_padding)
    total = sum(counts)
    if total == 0:
        raise ValueError(f"no segments produced for window_s={window_s}, hop_s={hop_s}, short={short!r}")

    segments_dir.mkdir(parents=True, exist_ok=True)
    n_frames = feature_config.n_frames(window)

    memmaps: dict[Feature, np.memmap] = {}
    if "zscore" in missing:
        memmaps["zscore"] = np.lib.format.open_memmap(
            segments_dir / FEATURE_FILES["zscore"], mode="w+", dtype=np_dtype, shape=(total, window)
        )
    if "logmel" in missing:
        memmaps["logmel"] = np.lib.format.open_memmap(
            segments_dir / FEATURE_FILES["logmel"],
            mode="w+",
            dtype=np_dtype,
            shape=(total, feature_config.n_mels, n_frames),
        )
    if "mfcc" in missing:
        memmaps["mfcc"] = np.lib.format.open_memmap(
            segments_dir / FEATURE_FILES["mfcc"],
            mode="w+",
            dtype=np_dtype,
            shape=(total, feature_config.n_mfcc, n_frames),
        )

    need_spec = "logmel" in memmaps or "mfcc" in memmaps
    buf_windows = np.empty((STREAM_CHUNK_ROWS, window), dtype=np.int16) if memmaps else None
    buf_valid = np.empty(STREAM_CHUNK_ROWS, dtype=np.int64) if memmaps else None
    buf_len = 0
    out_start = 0
    silenced = 0

    def flush_buffer() -> None:
        nonlocal buf_len, out_start, silenced
        if buf_len == 0 or buf_windows is None or buf_valid is None:
            return
        z = normalization.zscore(buf_windows[:buf_len], buf_valid[:buf_len], min_std)
        silenced += int((~z.any(axis=1)).sum())
        out_end = out_start + buf_len
        if "zscore" in memmaps:
            memmaps["zscore"][out_start:out_end] = z.astype(np_dtype, copy=False)
        if need_spec:
            lm = features.log_mel_spectrogram(z, feature_config)
            if "logmel" in memmaps:
                memmaps["logmel"][out_start:out_end] = lm.astype(np_dtype, copy=False)
            if "mfcc" in memmaps:
                memmaps["mfcc"][out_start:out_end] = features.mfcc_from_log_mel(lm, feature_config).astype(np_dtype, copy=False)
        out_start = out_end
        buf_len = 0

    csv_file = (segments_dir / "segments.csv").open("w", newline="") if need_csv else None
    try:
        writer = csv.writer(csv_file) if csv_file is not None else None
        if writer is not None:
            writer.writerow(["index", "path", "label", "start_s", "fill", "valid_samples"])

        index = 0
        for row, spans, count in zip(tqdm(files, unit="file"), plans, counts):
            if count == 0:
                continue
            audio, _ = sf.read(raw_dir / row["path"], dtype="int16", always_2d=True)
            audio = audio.mean(axis=1).astype(np.int16)
            windows, starts_s, fills, valids = segmentation.extract_file_segments(
                audio, sample_rate, window_s, hop_s, short, spans
            )

            if writer is not None:
                for i, (start_s, fill, valid) in enumerate(zip(starts_s, fills, valids)):
                    writer.writerow([index + i, row["path"], row["label"], start_s, fill, valid])
            index += len(windows)

            if buf_windows is not None and buf_valid is not None:
                offset = 0
                while offset < len(windows):
                    take = min(len(windows) - offset, STREAM_CHUNK_ROWS - buf_len)
                    buf_windows[buf_len : buf_len + take] = windows[offset : offset + take]
                    buf_valid[buf_len : buf_len + take] = valids[offset : offset + take]
                    buf_len += take
                    offset += take
                    if buf_len == STREAM_CHUNK_ROWS:
                        flush_buffer()

        flush_buffer()
    finally:
        if csv_file is not None:
            csv_file.close()
        for mm in memmaps.values():
            mm.flush()

    if need_spec:
        _write_features_json(segments_dir, feature_config, "streamed")
    return silenced


def prepare_data(
    feature: Feature | Sequence[Feature] = "logmel",
    *,
    raw_dir: str | Path = PROJECT_ROOT / "data" / "raw" / "detection",
    min_duration_s: float = cleaning.DEFAULT_MIN_DURATION_S,
    window_s: float = segmentation.DEFAULT_WINDOW_S,
    hop_s: float | None = None,
    short: ShortMode = "pad",
    balance_padding: bool = True,
    min_std: float = normalization.DEFAULT_MIN_STD,
    feature_config: FeatureConfig = FeatureConfig(),
    train: float = 0.7,
    val: float = 0.15,
    test: float = 0.15,
    dataset_size: int | float | None = None,
    source_weights: Mapping[str, Mapping[str, float]] | None = None,
    seed: int = 42,
    standardize: bool = True,
    dtype: StorageDtype = "float16",
    workers: int | None = None,
    force: bool = False,
    verbose: bool = True,
) -> PreparedData:
    """Run cleaning, streaming feature extraction and splitting; return the datasets.

    feature         which input data.train / val / test hold: "logmel", "mfcc" or "zscore", or a list
                    such as ["logmel", "mfcc"] for multi-branch models; only the requested feature(s)
                    are written to disk, and data.load(...) computes any others on demand
    raw_dir         folder with one subfolder of audio files per label
    min_duration_s  clips shorter than this are removed during cleaning
    window_s        segment length in seconds
    hop_s           step between segments in seconds; None means no overlap
    short           clips shorter than window_s: "pad" with silence, "loop" the clip, or "drop" them
    balance_padding when short == "pad", cut long clips from less-padded classes into variable-length
                    chunks drawn from the most-padded class's valid_samples distribution and pad them,
                    so models cannot use padding as a class shortcut
    min_std         segments quieter than this become all zeros after z-scoring
    feature_config  STFT / mel / MFCC settings
    train, val, test  split shares, must sum to 1; segments of one recording stay in one split
    dataset_size    number of segments to keep across all splits (int) or proportion of segments in
                    (0, 1] (float); None uses the whole dataset. Classes are kept balanced in size.
    source_weights  optional per-label source mix, e.g. {"no_drone": {"aerial": 0.5, "*": 0.5}};
                    stratifies recording splits by source prefix and weights subsampling when
                    dataset_size is set
    seed            random seed of the split (and subsampling when dataset_size is set)
    standardize     scale logmel / mfcc bands with train-split statistics
    dtype           on-disk precision for feature arrays: "float16" (default, halves disk space) or
                    "float32"; datasets always return float32
    workers         processes used for cleaning (default: all cores)
    force           recompute every step even if its output is up to date
    """
    requested = _normalize_features(feature)
    if dtype not in STORAGE_DTYPES:
        raise ValueError(f"dtype must be one of {list(STORAGE_DTYPES)}, got {dtype!r}")
    if any(r < 0 or not np.isfinite(r) for r in (train, val, test)):
        raise ValueError(f"split ratios must be finite and non-negative, got train={train}, val={val}, test={test}")
    if not np.isclose(train + val + test, 1.0):
        raise ValueError(f"split ratios must sum to 1, got {train + val + test}")
    validate_dataset_size(dataset_size)
    norm_source_weights = validate_source_weights(source_weights)

    raw_dir = Path(raw_dir).resolve()
    if not _has_audio_files(raw_dir):
        raise FileNotFoundError(f"no audio found in {raw_dir}; download it first: uv run scripts/download_dads.py")

    effective_balance = balance_padding and short == "pad"
    np_dtype = STORAGE_DTYPES[dtype]
    dataset_name = raw_dir.name
    processed_dir = PROJECT_ROOT / "data" / "processed" / dataset_name
    cleaning_dir = processed_dir / "cleaning"
    segments_dir = processed_dir / segmentation.segments_dir_name(window_s, hop_s, short, effective_balance)
    splits_dir = PROJECT_ROOT / "data" / "splits" / dataset_name / segments_dir.name

    # Each stage's settings include those of every earlier stage, so an upstream change invalidates it.
    clean_settings = {"raw_dir": str(raw_dir), "min_duration_s": min_duration_s}
    cleaning_ran = _run_stage(
        "cleaning",
        cleaning_dir,
        clean_settings,
        lambda: cleaning.run_cleaning(raw_dir, cleaning_dir, min_duration_s, workers),
        force,
        verbose,
    )

    seg_settings = {
        **clean_settings,
        "window_s": window_s,
        "hop_s": hop_s,
        "short": short,
        "balance_padding": effective_balance,
    }
    norm_settings = {**seg_settings, "min_std": min_std}
    spec_settings = {**norm_settings, "features": asdict(feature_config)}
    feat_settings: dict[Feature, dict] = {
        "zscore": {**norm_settings, "dtype": dtype},
        "logmel": {**spec_settings, "dtype": dtype},
        "mfcc": {**spec_settings, "dtype": dtype},
    }

    def ensure_features(target_features: Sequence[Feature], *, invalidate_upstream: bool = False) -> bool:
        """Ensure segments.csv and every requested feature are up to date. Returns True if segments.csv was rebuilt."""
        targets = _normalize_features(target_features)
        need_csv = invalidate_upstream or not (
            _marker_matches(segments_dir, "segments", seg_settings) and (segments_dir / "segments.csv").exists()
        )
        _cleanup_stale_files(segments_dir, splits_dir, feat_settings, force_all=need_csv or invalidate_upstream)

        missing = [
            f
            for f in targets
            if need_csv
            or not (_marker_matches(segments_dir, f"feature_{f}", feat_settings[f]) and (segments_dir / FEATURE_FILES[f]).exists())
        ]
        label = f"features: {', '.join(targets)}"
        if not need_csv and not missing:
            if verbose:
                print(f"[{label}] up to date, skipping ({segments_dir})")
            return False

        if verbose:
            missing_label = ", ".join(missing) if missing else "segments"
            print(f"[features: {missing_label}] running ({dtype}) ...")
        if need_csv:
            _marker_path(segments_dir, "segments").unlink(missing_ok=True)
        for f in missing:
            _marker_path(segments_dir, f"feature_{f}").unlink(missing_ok=True)
            (splits_dir / f"stats_{f}.npz").unlink(missing_ok=True)

        start = perf_counter()
        silenced: int | None = None
        if (
            not need_csv
            and missing == ["mfcc"]
            and _marker_matches(segments_dir, "feature_logmel", feat_settings["logmel"])
            and (segments_dir / FEATURE_FILES["logmel"]).exists()
        ):
            _extract_mfcc_from_logmel(segments_dir, feature_config, np_dtype)
        elif (
            not need_csv
            and dtype == "float32"
            and set(missing) <= {"logmel", "mfcc"}
            and _marker_matches(segments_dir, "feature_zscore", feat_settings["zscore"])
            and (segments_dir / FEATURE_FILES["zscore"]).exists()
        ):
            _extract_from_zscore(cleaning_dir / "kept.csv", segments_dir, missing, feature_config, np_dtype)
        else:
            silenced = _stream_segments_and_features(
                cleaning_dir / "kept.csv",
                raw_dir,
                segments_dir,
                window_s,
                hop_s,
                short,
                effective_balance,
                min_std,
                feature_config,
                missing,
                need_csv,
                np_dtype,
            )

        if need_csv:
            _write_marker(segments_dir, "segments", seg_settings)
        for f in missing:
            _write_marker(segments_dir, f"feature_{f}", feat_settings[f])

        if verbose:
            if silenced is not None:
                print(f"{silenced} silent segments set to zeros")
            missing_label = ", ".join(missing) if missing else "segments"
            print(f"[features: {missing_label}] done in {perf_counter() - start:.0f} s ({segments_dir})")
        return need_csv

    segments_rebuilt = ensure_features(requested, invalidate_upstream=force or cleaning_ran)

    size_mode = None if dataset_size is None else ("fraction" if isinstance(dataset_size, float) else "count")
    split_settings = {
        **seg_settings,
        "train": train,
        "val": val,
        "test": test,
        "dataset_size": dataset_size,
        "dataset_size_mode": size_mode,
        "source_weights": norm_source_weights,
        "seed": seed,
    }
    _run_stage(
        "split",
        splits_dir,
        split_settings,
        lambda: summarize(
            split_dataset(
                segments_dir,
                {"train": train, "val": val, "test": test},
                seed,
                splits_dir,
                dataset_size,
                norm_source_weights,
            )
        ),
        force or cleaning_ran or segments_rebuilt,
        verbose,
    )

    all_settings = {
        **spec_settings,
        "dtype": dtype,
        "train": train,
        "val": val,
        "test": test,
        "dataset_size": dataset_size,
        "dataset_size_mode": size_mode,
        "source_weights": norm_source_weights,
        "seed": seed,
    }
    feature_out: Feature | list[Feature] = feature if isinstance(feature, str) else requested
    datasets = [load_dataset(segments_dir, split, feature_out, splits_dir, standardize) for split in ("train", "val", "test")]
    data = PreparedData(
        feature_out,
        *datasets,
        segments_dir=segments_dir,
        splits_dir=splits_dir,
        settings=all_settings,
        _ensure_features=lambda feats: ensure_features(feats, invalidate_upstream=False),
    )
    if verbose:
        print("\n" + data.summary())
    return data
