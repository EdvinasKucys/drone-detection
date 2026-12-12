# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "kagglehub>=0.3",
#     "numpy>=2.0",
#     "scipy>=1.14",
#     "soundfile>=0.13",
#     "tqdm>=4.66",
# ]
# ///
"""Ingest aerial non-drone hard negatives (AeroSonicDB & MAD) into data/raw/detection/no_drone/aerial/.

Both datasets are filtered to flying-vehicle classes, resampled to 16 kHz mono 16-bit PCM WAV
to match DADS, and written into source-specific subfolders under `data/raw/detection/no_drone/aerial/`:

    data/raw/detection/no_drone/aerial/
        aerosonic_piston/
        aerosonic_turboprop/
        aerosonic_turbofan/
        aerosonic_rotorcraft/
        mad_helicopter/
        mad_fighter/

This layout works directly with `cleaning.py` (which scans recursively) and with source-weighted
subsampling in `prepare_data(..., source_weights={"no_drone": {"aerial": 0.5, "*": 0.5}})`.

Examples:
    # From locally downloaded Kaggle/Zenodo folders or zip archives:
    uv run scripts/ingest_aerial_negatives.py \\
        --aerosonic-dir ~/Downloads/aerosonicdb \\
        --mad-dir ~/Downloads/mad-dataset

    # Auto-download AeroSonicDB from Zenodo (no login needed) + MAD from Kaggle (requires Kaggle creds):
    uv run scripts/ingest_aerial_negatives.py --download-all

    # Also export the datasets' official test splits to a separate folder for leak-free evaluation:
    uv run scripts/ingest_aerial_negatives.py \\
        --aerosonic-dir ~/Downloads/aerosonicdb \\
        --mad-dir ~/Downloads/mad-dataset \\
        --holdout-dir data/raw/eval_aerial
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "raw" / "detection" / "no_drone"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / ".downloads"
TARGET_SR = 16_000
DEFAULT_MIN_DURATION_S = 0.5

AEROSONIC_ZENODO_BASE = "https://zenodo.org/records/10215080/files"
AEROSONIC_KAGGLE_SLUG = "gray8ed/audio-dataset-of-low-flying-aircraft-aerosonicdb"
MAD_KAGGLE_SLUG = "junewookim/mad-dataset-military-audio-dataset"

AEROSONIC_SUBCLASSES: dict[str, str] = {
    "1": "piston",
    "2": "turboprop",
    "3": "turbofan",
    "4": "rotorcraft",
}
DEFAULT_AEROSONIC_SUBCLASSES = ("piston", "turboprop", "turbofan", "rotorcraft")

MAD_LABELS: dict[str, str] = {
    "0": "communication",
    "1": "shooting",
    "2": "footsteps",
    "3": "shelling",
    "4": "vehicle",
    "5": "helicopter",
    "6": "fighter",
}
MAD_ALIASES: dict[str, str] = {"gunshot": "shooting"}
DEFAULT_MAD_CLASSES = ("helicopter", "fighter")


@dataclass
class IngestStats:
    written_files: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    written_seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    holdout_files: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    holdout_seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    skipped_short_or_silent: int = 0
    missing_source_files: int = 0

    def merge(self, other: IngestStats) -> None:
        for k, v in other.written_files.items():
            self.written_files[k] += v
        for k, v in other.written_seconds.items():
            self.written_seconds[k] += v
        for k, v in other.holdout_files.items():
            self.holdout_files[k] += v
        for k, v in other.holdout_seconds.items():
            self.holdout_seconds[k] += v
        self.skipped_short_or_silent += other.skipped_short_or_silent
        self.missing_source_files += other.missing_source_files


def convert_and_write_wav(
    src_path: Path,
    dst_path: Path,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    target_sr: int = TARGET_SR,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    overwrite: bool = False,
) -> float | None:
    """Read an audio file, optionally trim, convert to mono 16 kHz PCM_16 WAV, and return duration in seconds.

    Returns None if the resulting clip is empty, silent, unreadable, or shorter than min_duration_s.
    """
    if dst_path.exists() and not overwrite:
        try:
            info = sf.info(dst_path)
            if info.samplerate == target_sr and info.channels == 1 and info.duration >= min_duration_s:
                return float(info.duration)
        except Exception:
            pass

    try:
        audio, orig_sr = sf.read(src_path, dtype="float32", always_2d=True)
    except Exception:
        return None

    if audio.size == 0 or orig_sr <= 0:
        return None

    mono = audio.mean(axis=1, dtype=np.float32)

    if start_s is not None or duration_s is not None:
        start_idx = max(0, round((start_s or 0.0) * orig_sr))
        if duration_s is not None:
            end_idx = min(len(mono), start_idx + round(duration_s * orig_sr))
        else:
            end_idx = len(mono)
        mono = mono[start_idx:end_idx]

    if len(mono) == 0 or (len(mono) / orig_sr) < min_duration_s or not np.any(mono):
        return None

    if orig_sr != target_sr:
        g = math.gcd(orig_sr, target_sr)
        mono = resample_poly(mono, target_sr // g, orig_sr // g).astype(np.float32, copy=False)

    out_duration = len(mono) / target_sr
    if out_duration < min_duration_s or not np.any(mono):
        return None

    pcm = np.clip(np.round(mono * 32767.0), -32768, 32767).astype(np.int16)
    if not np.any(pcm):
        return None
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst_path, pcm, target_sr, subtype="PCM_16")
    return out_duration


def _prepare_source_root(path: Path) -> tuple[Path, tempfile.TemporaryDirectory | None]:
    """Accept either a directory or a .zip archive; return (extracted_dir, temp_dir_handle)."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"source path does not exist: {path}")
    if path.is_file() and path.suffix.lower() == ".zip":
        tmp = tempfile.TemporaryDirectory(prefix="ingest_zip_")
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(tmp.name)
        return Path(tmp.name), tmp
    if not path.is_dir():
        raise ValueError(f"expected a directory or .zip file, got {path}")
    return path, None


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        val = float(text)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _normalize_aerosonic_subclass(raw: str) -> str | None:
    key = raw.strip().lower()
    if key in AEROSONIC_SUBCLASSES:
        return AEROSONIC_SUBCLASSES[key]
    if key in AEROSONIC_SUBCLASSES.values():
        return key
    return None


def ingest_aerosonicdb(
    source_path: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    subclasses: Sequence[str] = DEFAULT_AEROSONIC_SUBCLASSES,
    split: str = "train",
    holdout_dir: Path | None = None,
    trim: bool = True,
    max_turbofan_minutes: float | None = 90.0,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    seed: int = 42,
    overwrite: bool = False,
) -> IngestStats:
    """Ingest aircraft clips from AeroSonicDB into `<out_dir>/aerial/aerosonic_<subclass>/`."""
    if split not in ("train", "all"):
        raise ValueError(f"split must be 'train' or 'all', got {split!r}")
    wanted = {s.strip().lower() for s in subclasses}
    unknown = wanted - set(AEROSONIC_SUBCLASSES.values())
    if unknown:
        raise ValueError(f"unknown AeroSonicDB subclass(es): {sorted(unknown)}")

    root, tmp = _prepare_source_root(source_path)
    stats = IngestStats()
    try:
        meta_candidates = sorted(root.rglob("sample_meta.csv"))
        if not meta_candidates:
            raise FileNotFoundError(f"could not find sample_meta.csv under {source_path}")
        meta_path = meta_candidates[0]

        wav_index = {p.name: p for p in root.rglob("*.wav")}
        if not wav_index:
            raise FileNotFoundError(f"no .wav files found under {source_path}")

        with meta_path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))

        main_rows: list[tuple[dict[str, str], str]] = []
        holdout_rows: list[tuple[dict[str, str], str]] = []

        for row in rows:
            cls_val = (row.get("class") or "").strip().lower()
            if cls_val not in ("1", "aircraft", "true"):
                continue
            sub = _normalize_aerosonic_subclass(row.get("subclass") or "")
            if sub is None or sub not in wanted:
                continue

            row_split = (row.get("train-test") or row.get("fold") or "train").strip().lower()
            is_test = row_split == "test"
            if is_test and split == "train":
                if holdout_dir is not None:
                    holdout_rows.append((row, sub))
            else:
                main_rows.append((row, sub))

        if max_turbofan_minutes is not None and max_turbofan_minutes > 0:
            cap_s = max_turbofan_minutes * 60.0
            turbofan_rows = [item for item in main_rows if item[1] == "turbofan"]
            other_rows = [item for item in main_rows if item[1] != "turbofan"]
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(turbofan_rows))
            kept_turbofan: list[tuple[dict[str, str], str]] = []
            acc_s = 0.0
            for idx in order:
                row, sub = turbofan_rows[int(idx)]
                if trim:
                    est_dur = _parse_float(row.get("duration")) or _parse_float(row.get("file_length")) or 30.0
                else:
                    est_dur = _parse_float(row.get("file_length")) or _parse_float(row.get("duration")) or 30.0
                if kept_turbofan and acc_s + est_dur > cap_s:
                    continue
                kept_turbofan.append((row, sub))
                acc_s += est_dur
                if acc_s >= cap_s:
                    break
            main_rows = other_rows + kept_turbofan

        def _process(items: list[tuple[dict[str, str], str]], dest_root: Path, is_holdout: bool, desc: str) -> None:
            for row, sub in tqdm(items, desc=desc, unit="clip"):
                fname = (row.get("filename") or "").strip()
                src = wav_index.get(Path(fname).name)
                if src is None:
                    stats.missing_source_files += 1
                    continue

                start_s = _parse_float(row.get("offset")) if trim else None
                dur_s = _parse_float(row.get("duration")) if trim else None
                group = f"aerosonic_{sub}"
                dst = dest_root / group / f"aerosonic_{Path(fname).stem}.wav"
                written_dur = convert_and_write_wav(
                    src,
                    dst,
                    start_s=start_s,
                    duration_s=dur_s,
                    min_duration_s=min_duration_s,
                    overwrite=overwrite,
                )
                if written_dur is None:
                    stats.skipped_short_or_silent += 1
                elif is_holdout:
                    stats.holdout_files[group] += 1
                    stats.holdout_seconds[group] += written_dur
                else:
                    stats.written_files[group] += 1
                    stats.written_seconds[group] += written_dur

        _process(main_rows, Path(out_dir) / "aerial", False, "AeroSonicDB -> no_drone/aerial")
        if holdout_dir is not None and holdout_rows:
            _process(holdout_rows, Path(holdout_dir), True, "AeroSonicDB -> holdout")
        return stats
    finally:
        if tmp is not None:
            tmp.cleanup()


def _normalize_mad_class(raw: str) -> str | None:
    key = raw.strip().lower()
    if key in MAD_LABELS:
        return MAD_LABELS[key]
    key = MAD_ALIASES.get(key, key)
    if key in MAD_LABELS.values():
        return key
    return None


def _resolve_mad_audio(
    rel_path: str,
    csv_dir: Path,
    mad_root: Path,
    tail_index: dict[str, Path],
    name_index: dict[str, Path],
) -> Path | None:
    norm = rel_path.strip().replace("\\", "/").lstrip("./")
    for base in (csv_dir, mad_root):
        cand = base / norm
        if cand.is_file():
            return cand
    parts = Path(norm).parts
    if len(parts) >= 2:
        tail = f"{parts[-2]}/{parts[-1]}"
        if tail in tail_index:
            return tail_index[tail]
    return name_index.get(Path(norm).name)


def ingest_mad(
    source_path: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    classes: Sequence[str] = DEFAULT_MAD_CLASSES,
    split: str = "train",
    holdout_dir: Path | None = None,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    overwrite: bool = False,
) -> IngestStats:
    """Ingest selected classes from MAD (Military Audio Dataset) into `<out_dir>/aerial/mad_<class>/`."""
    if split not in ("train", "all"):
        raise ValueError(f"split must be 'train' or 'all', got {split!r}")
    wanted = {MAD_ALIASES.get(c.strip().lower(), c.strip().lower()) for c in classes}
    unknown = wanted - set(MAD_LABELS.values())
    if unknown:
        raise ValueError(f"unknown MAD class(es): {sorted(unknown)} (valid: {sorted(MAD_LABELS.values())})")

    root, tmp = _prepare_source_root(source_path)
    stats = IngestStats()
    try:
        train_csvs = sorted(root.rglob("training.csv"))
        test_csvs = sorted(root.rglob("test.csv"))
        if not train_csvs:
            raise FileNotFoundError(f"could not find training.csv under {source_path}")

        tail_index: dict[str, Path] = {}
        name_index: dict[str, Path] = {}
        for wav in root.rglob("*.wav"):
            tail_index[f"{wav.parent.name}/{wav.name}"] = wav
            name_index.setdefault(wav.name, wav)

        def _process_csv(csv_path: Path, split_tag: str, dest_root: Path, is_holdout: bool) -> None:
            with csv_path.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))

            selected: list[tuple[dict[str, str], str]] = []
            for row in rows:
                cls_name = _normalize_mad_class(row.get("label") or "")
                if cls_name is not None and cls_name in wanted:
                    selected.append((row, cls_name))

            desc = f"MAD ({split_tag}) -> {'holdout' if is_holdout else 'no_drone/aerial'}"
            for idx, (row, cls_name) in enumerate(tqdm(selected, desc=desc, unit="clip")):
                rel_path = row.get("path") or ""
                src = _resolve_mad_audio(rel_path, csv_path.parent, root, tail_index, name_index)
                if src is None:
                    stats.missing_source_files += 1
                    continue

                video_tag = src.parent.name
                out_name = f"mad_{split_tag}_{video_tag}_{src.stem}.wav"
                if not video_tag or video_tag in ("training", "test"):
                    out_name = f"mad_{split_tag}_{idx:05d}_{src.stem}.wav"
                group = f"mad_{cls_name}"
                dst = dest_root / group / out_name
                written_dur = convert_and_write_wav(
                    src,
                    dst,
                    min_duration_s=min_duration_s,
                    overwrite=overwrite,
                )
                if written_dur is None:
                    stats.skipped_short_or_silent += 1
                elif is_holdout:
                    stats.holdout_files[group] += 1
                    stats.holdout_seconds[group] += written_dur
                else:
                    stats.written_files[group] += 1
                    stats.written_seconds[group] += written_dur

        _process_csv(train_csvs[0], "train", Path(out_dir) / "aerial", False)
        if test_csvs:
            if split == "all":
                _process_csv(test_csvs[0], "test", Path(out_dir) / "aerial", False)
            elif holdout_dir is not None:
                _process_csv(test_csvs[0], "test", Path(holdout_dir), True)
        return stats
    finally:
        if tmp is not None:
            tmp.cleanup()


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length") or 0) or None
        with tmp_dst.open("wb") as out, tqdm(
            total=total, unit="B", unit_scale=True, desc=f"Downloading {dst.name}"
        ) as bar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                bar.update(len(chunk))
    tmp_dst.replace(dst)


def download_aerosonicdb_zenodo(cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    """Download AeroSonicDB v1 (sample_meta.csv + audio.zip) directly from Zenodo."""
    target = Path(cache_dir) / "aerosonicdb_zenodo"
    done_marker = target / ".extracted"
    if done_marker.exists() and (target / "sample_meta.csv").exists():
        print(f"Using cached AeroSonicDB download: {target}")
        return target

    target.mkdir(parents=True, exist_ok=True)
    meta_dst = target / "sample_meta.csv"
    if not meta_dst.exists():
        _download_file(f"{AEROSONIC_ZENODO_BASE}/sample_meta.csv?download=1", meta_dst)

    zip_dst = target / "audio.zip"
    if not zip_dst.exists():
        _download_file(f"{AEROSONIC_ZENODO_BASE}/audio.zip?download=1", zip_dst)

    print(f"Extracting {zip_dst} ...")
    with zipfile.ZipFile(zip_dst, "r") as zf:
        zf.extractall(target)
    zip_dst.unlink(missing_ok=True)
    done_marker.touch()
    return target


def download_from_kaggle(slug: str) -> Path:
    """Download a dataset from Kaggle using kagglehub."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is required for Kaggle downloads. Run this script via `uv run scripts/ingest_aerial_negatives.py` "
            "or download the zip manually from Kaggle and pass --mad-dir / --aerosonic-dir."
        ) from exc
    print(f"Downloading Kaggle dataset {slug} ...")
    return Path(kagglehub.dataset_download(slug))


def format_stats(stats: IngestStats, out_dir: Path, holdout_dir: Path | None = None) -> str:
    lines: list[str] = []
    if stats.written_files:
        lines.append(f"Ingested into {Path(out_dir) / 'aerial'}:")
        lines.append(f"  {'source':24s} {'clips':>8s} {'minutes':>10s} {'hours':>8s}")
        total_clips = 0
        total_secs = 0.0
        for group in sorted(stats.written_files):
            n = stats.written_files[group]
            secs = stats.written_seconds[group]
            total_clips += n
            total_secs += secs
            lines.append(f"  {group:24s} {n:8d} {secs / 60:10.1f} {secs / 3600:8.2f}")
        lines.append(f"  {'TOTAL':24s} {total_clips:8d} {total_secs / 60:10.1f} {total_secs / 3600:8.2f}")

    if holdout_dir is not None and stats.holdout_files:
        lines.append(f"\nHoldout evaluation clips written to {holdout_dir}:")
        for group in sorted(stats.holdout_files):
            n = stats.holdout_files[group]
            secs = stats.holdout_seconds[group]
            lines.append(f"  {group:24s} {n:8d} {secs / 60:10.1f} min")

    if stats.skipped_short_or_silent:
        lines.append(f"\nSkipped (short/silent/unreadable): {stats.skipped_short_or_silent}")
    if stats.missing_source_files:
        lines.append(f"Warning: {stats.missing_source_files} CSV rows pointed to missing .wav files")
    return "\n".join(lines)


def _parse_csv_list(raw: str) -> list[str]:
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--aerosonic-dir", type=Path, default=None, help="local AeroSonicDB folder or .zip")
    parser.add_argument("--mad-dir", type=Path, default=None, help="local MAD dataset folder or .zip")
    parser.add_argument(
        "--download-aerosonic",
        action="store_true",
        help="download AeroSonicDB v1 from Zenodo (no login needed; use --from-kaggle for Kaggle instead)",
    )
    parser.add_argument("--download-mad", action="store_true", help="download MAD from Kaggle via kagglehub")
    parser.add_argument("--download-all", action="store_true", help="download both AeroSonicDB and MAD")
    parser.add_argument("--from-kaggle", action="store_true", help="download AeroSonicDB from Kaggle instead of Zenodo")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="cache folder for Zenodo downloads")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="no_drone directory; files are written into <out-dir>/aerial/<source>/",
    )
    parser.add_argument(
        "--holdout-dir",
        type=Path,
        default=None,
        help="optional directory to also export official test splits for leak-free hard-negative evaluation",
    )
    parser.add_argument(
        "--split",
        choices=["train", "all"],
        default="train",
        help="which official split to ingest into no_drone/aerial (default: train, keeping official test out)",
    )
    parser.add_argument(
        "--aerosonic-subclasses",
        type=_parse_csv_list,
        default=list(DEFAULT_AEROSONIC_SUBCLASSES),
        help="comma-separated AeroSonicDB subclasses (default: piston,turboprop,turbofan,rotorcraft)",
    )
    parser.add_argument(
        "--max-turbofan-minutes",
        type=float,
        default=90.0,
        help="cap AeroSonicDB turbofan duration in minutes so jets don't dominate (default: 90, 0 = no cap)",
    )
    parser.add_argument(
        "--no-trim",
        action="store_true",
        help="do not trim AeroSonicDB clips to their annotated [offset, offset + duration] aircraft window",
    )
    parser.add_argument(
        "--mad-classes",
        type=_parse_csv_list,
        default=list(DEFAULT_MAD_CLASSES),
        help="comma-separated MAD classes to ingest (default: helicopter,fighter; optional: vehicle)",
    )
    parser.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION_S, help="drop clips shorter than this (s)")
    parser.add_argument("--seed", type=int, default=42, help="random seed for turbofan capping")
    parser.add_argument("--overwrite", action="store_true", help="re-convert and overwrite existing output WAV files")
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="delete temporary Zenodo download cache after ingestion finishes",
    )
    args = parser.parse_args()

    download_aero = args.download_aerosonic or args.download_all
    download_mad = args.download_mad or args.download_all

    aerosonic_src = args.aerosonic_dir
    if aerosonic_src is None and download_aero:
        aerosonic_src = (
            download_from_kaggle(AEROSONIC_KAGGLE_SLUG)
            if args.from_kaggle
            else download_aerosonicdb_zenodo(args.cache_dir)
        )

    mad_src = args.mad_dir
    if mad_src is None and download_mad:
        mad_src = download_from_kaggle(MAD_KAGGLE_SLUG)

    if aerosonic_src is None and mad_src is None:
        parser.error("provide at least one of --aerosonic-dir, --mad-dir, --download-aerosonic, --download-mad, or --download-all")

    totals = IngestStats()
    if aerosonic_src is not None:
        totals.merge(
            ingest_aerosonicdb(
                aerosonic_src,
                args.out_dir,
                subclasses=args.aerosonic_subclasses,
                split=args.split,
                holdout_dir=args.holdout_dir,
                trim=not args.no_trim,
                max_turbofan_minutes=args.max_turbofan_minutes if args.max_turbofan_minutes > 0 else None,
                min_duration_s=args.min_duration,
                seed=args.seed,
                overwrite=args.overwrite,
            )
        )

    if mad_src is not None:
        totals.merge(
            ingest_mad(
                mad_src,
                args.out_dir,
                classes=args.mad_classes,
                split=args.split,
                holdout_dir=args.holdout_dir,
                min_duration_s=args.min_duration,
                overwrite=args.overwrite,
            )
        )

    if args.clean_cache and (args.cache_dir / "aerosonicdb_zenodo").exists():
        shutil.rmtree(args.cache_dir / "aerosonicdb_zenodo", ignore_errors=True)

    print()
    print(format_stats(totals, args.out_dir, args.holdout_dir))
    print(
        "\nNext step: rebuild processed data once with force=True and enable 50/50 source weighting:\n"
        "  data = prepare_data(\n"
        '      feature=["logmel", "mfcc"],\n'
        "      window_s=1.0,\n"
        '      short="drop",\n'
        "      dataset_size=10_000,\n"
        '      source_weights={"no_drone": {"aerial": 0.5, "*": 0.5}},\n'
        "      force=True,  # required once after adding new raw audio\n"
        "  )"
    )


if __name__ == "__main__":
    main()
