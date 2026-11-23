"""One call that runs the whole data preparation and returns ready-to-train datasets.

    from drone_detection import prepare_data

    data = prepare_data(feature="logmel", window_s=1.0, short="pad")
    data.train, data.val, data.test      # SegmentDataset objects
    mfcc_train, mfcc_val, mfcc_test = data.load("mfcc")
    both_train, both_val, both_test = data.load(["logmel", "mfcc"])   # MultiFeatureDataset objects

Steps: cleaning -> segmentation -> z-score normalization -> features -> split.
Each step stores the settings it ran with. On the next call a step is skipped if
it and every step before it ran with the same settings, so re-running a notebook
is fast and changing e.g. window_s only redoes what depends on it.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

from drone_detection.dataset import Feature, MultiFeatureDataset, SegmentDataset, load_dataset
from drone_detection.preprocessing import cleaning, features, normalization, segmentation
from drone_detection.preprocessing.features import FeatureConfig
from drone_detection.preprocessing.segmentation import ShortMode
from drone_detection.splits import split_dataset, summarize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE_FILE = "_stage_{}.json"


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

    @property
    def label_map(self) -> dict[str, int]:
        return self.train.label_map

    def load(self, feature: Feature | Sequence[Feature], standardize: bool = True) -> tuple:
        """(train, val, test) for another feature, or a list of features for multi-branch models.

        "logmel", "mfcc" or "zscore" gives SegmentDatasets; e.g. ["logmel", "mfcc"] gives
        MultiFeatureDatasets whose items are ({"logmel": x1, "mfcc": x2}, y). Same segments, same order.
        """
        return tuple(
            load_dataset(self.segments_dir, split, feature, self.splits_dir, standardize) for split in ("train", "val", "test")
        )

    def summary(self) -> str:
        if isinstance(self.train, MultiFeatureDataset):
            shape = self.train.shapes()
        else:
            shape = self.train.data.shape[1:]
        return f"feature: {self.feature}, input shape per segment: {shape}, labels: {self.label_map}\n" + summarize(self.splits_dir)


def _run_stage(name: str, out_dir: Path, settings: dict, fn: Callable[[], object], force: bool, verbose: bool) -> bool:
    """Run fn unless out_dir already holds this stage's output for exactly these settings. Returns True if it ran."""
    marker = out_dir / STAGE_FILE.format(name)
    if not force and marker.exists() and json.loads(marker.read_text()) == settings:
        if verbose:
            print(f"[{name}] up to date, skipping ({out_dir})")
        return False
    if verbose:
        print(f"[{name}] running ...")
    marker.unlink(missing_ok=True)
    start = perf_counter()
    result = fn()
    out_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(settings, indent=2) + "\n")
    if verbose:
        if isinstance(result, str):
            print(result)
        print(f"[{name}] done in {perf_counter() - start:.0f} s ({out_dir})")
    return True


def prepare_data(
    feature: Feature | Sequence[Feature] = "logmel",
    *,
    raw_dir: str | Path = PROJECT_ROOT / "data" / "raw" / "detection",
    min_duration_s: float = cleaning.DEFAULT_MIN_DURATION_S,
    window_s: float = segmentation.DEFAULT_WINDOW_S,
    hop_s: float | None = None,
    short: ShortMode = "pad",
    min_std: float = normalization.DEFAULT_MIN_STD,
    feature_config: FeatureConfig = FeatureConfig(),
    train: float = 0.7,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
    standardize: bool = True,
    workers: int | None = None,
    force: bool = False,
    verbose: bool = True,
) -> PreparedData:
    """Run cleaning, segmentation, normalization, feature extraction and splitting; return the datasets.

    feature         which input data.train / val / test hold: "logmel", "mfcc" or "zscore", or a list
                    such as ["logmel", "mfcc"] for multi-branch models; all three are always
                    computed, use data.load(...) for others
    raw_dir         folder with one subfolder of audio files per label
    min_duration_s  clips shorter than this are removed during cleaning
    window_s        segment length in seconds
    hop_s           step between segments in seconds; None means no overlap
    short           clips shorter than window_s: "pad" with silence, "loop" the clip, or "drop" them
    min_std         segments quieter than this become all zeros after z-scoring
    feature_config  STFT / mel / MFCC settings
    train, val, test  split shares, must sum to 1; segments of one recording stay in one split
    seed            random seed of the split
    standardize     scale logmel / mfcc bands with train-split statistics
    workers         processes used for cleaning (default: all cores)
    force           recompute every step even if its output is up to date
    """
    raw_dir = Path(raw_dir).resolve()
    if not any(p.is_dir() and any(p.iterdir()) for p in raw_dir.iterdir() if not p.name.startswith(".")):
        raise FileNotFoundError(f"no audio found in {raw_dir}; download it first: uv run scripts/download_dads.py")

    dataset_name = raw_dir.name
    processed_dir = PROJECT_ROOT / "data" / "processed" / dataset_name
    cleaning_dir = processed_dir / "cleaning"
    segments_dir = processed_dir / segmentation.segments_dir_name(window_s, hop_s, short)
    splits_dir = PROJECT_ROOT / "data" / "splits" / dataset_name / segments_dir.name

    # Each stage's settings include those of every earlier stage, so an upstream change invalidates it.
    settings = {"raw_dir": str(raw_dir), "min_duration_s": min_duration_s}
    ran = _run_stage(
        "cleaning",
        cleaning_dir,
        settings,
        lambda: cleaning.run_cleaning(raw_dir, cleaning_dir, min_duration_s, workers),
        force,
        verbose,
    )

    settings = {**settings, "window_s": window_s, "hop_s": hop_s, "short": short}
    ran = _run_stage(
        "segmentation",
        segments_dir,
        settings,
        lambda: segmentation.segment_dataset(cleaning_dir / "kept.csv", raw_dir, segments_dir, window_s, hop_s, short),
        force or ran,
        verbose,
    )

    settings = {**settings, "min_std": min_std}
    ran = _run_stage(
        "normalization",
        segments_dir,
        settings,
        lambda: f"{normalization.normalize_dataset(segments_dir, min_std)[1]} silent segments set to zeros",
        force or ran,
        verbose,
    )

    settings = {**settings, "features": asdict(feature_config)}
    ran = _run_stage(
        "features",
        segments_dir,
        settings,
        lambda: features.extract_dataset(segments_dir, feature_config),
        force or ran,
        verbose,
    )

    settings = {**settings, "train": train, "val": val, "test": test, "seed": seed}
    _run_stage(
        "split",
        splits_dir,
        settings,
        lambda: summarize(split_dataset(segments_dir, {"train": train, "val": val, "test": test}, seed, splits_dir)),
        force or ran,
        verbose,
    )

    if not isinstance(feature, str):
        feature = list(feature)
    datasets = [load_dataset(segments_dir, split, feature, splits_dir, standardize) for split in ("train", "val", "test")]
    data = PreparedData(feature, *datasets, segments_dir=segments_dir, splits_dir=splits_dir, settings=settings)
    if verbose:
        print("\n" + data.summary())
    return data
