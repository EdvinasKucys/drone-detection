"""Splitting recordings into fixed-length (optionally overlapping) windows.

`segment()` works on a single audio array and is used both for building the
training set and at inference time. Running this module applies it to every
file in the cleaning step's kept.csv and stores the result as:

    segments.npy  int16 array of shape (n_segments, window_samples), memory-mappable
    segments.csv  one row per segment: index, path, label, start_s, fill, valid_samples

`fill` is "none" for a window cut from real audio, or "pad" / "loop" when a clip
shorter than the window was extended. `valid_samples` is the number of leading
samples that are real audio rather than padding.

    uv run python -m drone_detection.preprocessing.segmentation --window 1.0 --short pad
"""

import argparse
import csv
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from tqdm import tqdm

ShortMode = Literal["pad", "loop", "drop"]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "detection"
DEFAULT_KEPT_CSV = PROJECT_ROOT / "data" / "processed" / "detection" / "cleaning" / "kept.csv"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "detection"
DEFAULT_WINDOW_S = 1.0


def segments_dir_name(window_s: float, hop_s: float | None, short: ShortMode) -> str:
    hop_part = f"_hop{float(hop_s)}s" if hop_s is not None else ""
    return f"segments_{float(window_s)}s{hop_part}_{short}"


def segment_starts(n_samples: int, window: int, hop: int) -> list[int]:
    """Start offsets of the full windows that fit into n_samples. A trailing partial window is not included."""
    if n_samples < window:
        return []
    return list(range(0, n_samples - window + 1, hop))


def segment(
    audio: np.ndarray,
    sample_rate: int,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float | None = None,
    short: ShortMode = "pad",
) -> tuple[np.ndarray, str]:
    """Cut a 1-D audio array into windows of window_s seconds, hop_s apart (default: no overlap).

    Clips shorter than one window are handled according to `short`:
        "pad"   append silence (zeros) up to the window length
        "loop"  repeat the clip from the start until the window is full
        "drop"  return no windows

    The leftover tail of a clip that is at least one window long is discarded.
    Returns (windows of shape (n, window_samples), fill) where fill is "none", "pad" or "loop".
    """
    if audio.ndim != 1:
        raise ValueError(f"expected mono 1-D audio, got shape {audio.shape}")
    window = round(window_s * sample_rate)
    hop = round((hop_s if hop_s is not None else window_s) * sample_rate)
    if window <= 0 or hop <= 0:
        raise ValueError("window_s and hop_s must be positive")

    starts = segment_starts(len(audio), window, hop)
    if starts:
        return np.stack([audio[s : s + window] for s in starts]), "none"

    if short == "drop" or len(audio) == 0:
        return np.empty((0, window), dtype=audio.dtype), "none"
    if short == "pad":
        return np.pad(audio, (0, window - len(audio)))[None, :], "pad"
    if short == "loop":
        return np.resize(audio, window)[None, :], "loop"
    raise ValueError(f"unknown short mode: {short!r}")


def segment_dataset(
    kept_csv: Path = DEFAULT_KEPT_CSV,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path | None = None,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float | None = None,
    short: ShortMode = "pad",
) -> Path:
    """Segment every file listed in kept_csv and write segments.npy + segments.csv to out_dir."""
    with Path(kept_csv).open() as f:
        files = list(csv.DictReader(f))
    if out_dir is None:
        out_dir = DEFAULT_OUT_ROOT / segments_dir_name(window_s, hop_s, short)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_rates = {int(row["sample_rate"]) for row in files}
    if len(sample_rates) != 1:
        raise ValueError(f"all files must share one sample rate, found {sorted(sample_rates)}; resample first")
    sample_rate = sample_rates.pop()
    window = round(window_s * sample_rate)
    hop = round((hop_s if hop_s is not None else window_s) * sample_rate)

    # First pass reads only headers, so the output array can be allocated at its final size.
    counts = []
    for row in files:
        n = len(segment_starts(sf.info(raw_dir / row["path"]).frames, window, hop))
        counts.append(n if n else (0 if short == "drop" else 1))
    total = sum(counts)

    segments = np.lib.format.open_memmap(out_dir / "segments.npy", mode="w+", dtype=np.int16, shape=(total, window))
    index = 0
    with (out_dir / "segments.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "label", "start_s", "fill", "valid_samples"])
        for row, count in zip(tqdm(files, unit="file"), counts):
            if count == 0:
                continue
            audio, _ = sf.read(raw_dir / row["path"], dtype="int16", always_2d=True)
            audio = audio.mean(axis=1).astype(np.int16)
            windows, fill = segment(audio, sample_rate, window_s, hop_s, short)
            valid = len(audio) if fill == "pad" else window
            segments[index : index + len(windows)] = windows
            for i in range(len(windows)):
                writer.writerow([index + i, row["path"], row["label"], round(i * hop / sample_rate, 4), fill, valid])
            index += len(windows)
    segments.flush()
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut cleaned recordings into fixed-length windows.")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_S, help="window length in seconds (default 1.0)")
    parser.add_argument("--hop", type=float, default=None, help="step between windows in seconds (default: window, no overlap)")
    parser.add_argument("--short", choices=["pad", "loop", "drop"], default="pad", help="what to do with clips shorter than one window")
    parser.add_argument("--kept-csv", type=Path, default=DEFAULT_KEPT_CSV, help="kept.csv from the cleaning step")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="folder the paths in kept.csv are relative to")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: data/processed/detection/segments_<window>s_<short>/")
    args = parser.parse_args()

    out_dir = segment_dataset(args.kept_csv, args.raw_dir, args.out_dir, args.window, args.hop, args.short)

    with (out_dir / "segments.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = sorted({r["label"] for r in rows})
    for label in labels:
        label_rows = [r for r in rows if r["label"] == label]
        filled = sum(1 for r in label_rows if r["fill"] != "none")
        print(f"{label:>10}: {len(label_rows):>8} segments, {filled:>8} extended from short clips")
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
