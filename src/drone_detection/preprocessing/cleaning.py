"""Dataset cleaning: drop unreadable, empty, too-short and duplicate recordings.

Raw audio is never modified or deleted. Instead, two CSV manifests are written:

    kept.csv     path, label, duration_s, sample_rate, hash
    removed.csv  path, label, duration_s, sample_rate, hash, reason, duplicate_of

Paths are relative to the raw data directory. The label is the name of the
subfolder a file is in (e.g. drone/, no_drone/).

Removal reasons, checked in this order:
    unreadable      file cannot be decoded as audio
    empty           zero samples, or every sample is exactly zero
    too_short       shorter than min_duration_s
    duplicate       identical audio to an earlier file with the same label
    label_conflict  identical audio appears under more than one label; all copies are removed

Run on the detection data:
    uv run python -m drone_detection.preprocessing.cleaning
"""

import argparse
import csv
import hashlib
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "detection"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "detection" / "cleaning"
DEFAULT_MIN_DURATION_S = 0.5
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg"}


@dataclass
class FileInfo:
    path: str
    label: str
    duration_s: float = 0.0
    sample_rate: int = 0
    hash: str = ""
    reason: str = ""
    duplicate_of: str = ""


def find_audio_files(raw_dir: Path) -> list[tuple[str, str]]:
    """Return (relative path, label) for every audio file in the label subfolders of raw_dir."""
    files = []
    for label_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for path in sorted(label_dir.rglob("*")):
            if path.suffix.lower() in AUDIO_EXTENSIONS:
                files.append((path.relative_to(raw_dir).as_posix(), label_dir.name))
    return files


def inspect_file(raw_dir: Path, rel_path: str, label: str, min_duration_s: float) -> FileInfo:
    """Read one file and fill in duration, hash and (if it fails a per-file check) a removal reason."""
    info = FileInfo(path=rel_path, label=label)
    try:
        audio, sample_rate = sf.read(raw_dir / rel_path, dtype="int16", always_2d=True)
    except Exception:
        info.reason = "unreadable"
        return info

    info.sample_rate = sample_rate
    raw_duration_s = len(audio) / sample_rate if sample_rate else 0.0
    info.duration_s = round(raw_duration_s, 4)

    if audio.size == 0 or not np.any(audio):
        info.reason = "empty"
    elif raw_duration_s < min_duration_s:
        info.reason = "too_short"
    else:
        digest = hashlib.blake2b(digest_size=16)
        digest.update(np.int64(sample_rate).tobytes())
        digest.update(np.ascontiguousarray(audio).tobytes())
        info.hash = digest.hexdigest()
    return info


def _inspect_star(args: tuple) -> FileInfo:
    return inspect_file(*args)


def mark_duplicates(infos: list[FileInfo]) -> None:
    """Set the removal reason of duplicate files in place. The first file (by path) of each group is kept."""
    groups: dict[str, list[FileInfo]] = defaultdict(list)
    for info in infos:
        if not info.reason:
            groups[info.hash].append(info)

    for group in groups.values():
        if len(group) == 1:
            continue
        group.sort(key=lambda i: i.path)
        if len({i.label for i in group}) > 1:
            for info in group:
                info.reason = "label_conflict"
                info.duplicate_of = group[0].path if info is not group[0] else ""
            continue
        for info in group[1:]:
            info.reason = "duplicate"
            info.duplicate_of = group[0].path


def clean_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    workers: int | None = None,
) -> tuple[list[FileInfo], list[FileInfo]]:
    """Inspect every file under raw_dir and return (kept, removed)."""
    raw_dir = Path(raw_dir)
    files = find_audio_files(raw_dir)
    jobs = [(raw_dir, rel_path, label, min_duration_s) for rel_path, label in files]

    workers = workers or os.cpu_count() or 1
    if workers == 1:
        infos = [_inspect_star(job) for job in tqdm(jobs, unit="file")]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            infos = list(tqdm(pool.map(_inspect_star, jobs, chunksize=256), total=len(jobs), unit="file"))

    mark_duplicates(infos)
    kept = [i for i in infos if not i.reason]
    removed = [i for i in infos if i.reason]
    return kept, removed


def write_manifest(infos: list[FileInfo], path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(asdict(i) for i in infos)


def summarize(kept: list[FileInfo], removed: list[FileInfo]) -> str:
    labels = sorted({i.label for i in kept + removed})
    reasons = sorted({i.reason for i in removed})
    lines = [f"{'':16}" + "".join(f"{label:>12}" for label in labels)]
    for reason in reasons:
        counts = [sum(1 for i in removed if i.reason == reason and i.label == label) for label in labels]
        lines.append(f"{'removed ' + reason:16}" + "".join(f"{c:>12}" for c in counts))
    counts = [sum(1 for i in kept if i.label == label) for label in labels]
    lines.append(f"{'kept':16}" + "".join(f"{c:>12}" for c in counts))
    hours = [sum(i.duration_s for i in kept if i.label == label) / 3600 for label in labels]
    lines.append(f"{'kept hours':16}" + "".join(f"{h:>12.2f}" for h in hours))
    return "\n".join(lines)


def run_cleaning(
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    workers: int | None = None,
) -> str:
    """Clean raw_dir, write kept.csv and removed.csv to out_dir, and return a printable summary."""
    kept, removed = clean_dataset(raw_dir, min_duration_s, workers)
    all_columns = [f.name for f in fields(FileInfo)]
    write_manifest(kept, Path(out_dir) / "kept.csv", [c for c in all_columns if c not in ("reason", "duplicate_of")])
    write_manifest(removed, Path(out_dir) / "removed.csv", all_columns)
    return summarize(kept, removed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove unreadable, empty, too-short and duplicate recordings.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="folder with one subfolder per label")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where kept.csv and removed.csv are written")
    parser.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION_S, help="minimum clip length in seconds")
    parser.add_argument("--workers", type=int, default=None, help="number of processes (default: all CPU cores)")
    args = parser.parse_args()

    print(run_cleaning(args.raw_dir, args.out_dir, args.min_duration, args.workers))
    print(f"\nManifests written to {args.out_dir}")


if __name__ == "__main__":
    main()
