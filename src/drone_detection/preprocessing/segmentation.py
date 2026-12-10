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
DEFAULT_SEED = 42


def segments_dir_name(
    window_s: float,
    hop_s: float | None,
    short: ShortMode,
    balance_padding: bool = False,
) -> str:
    hop_part = f"_hop{float(hop_s)}s" if hop_s is not None else ""
    balance_part = "_balanced" if (balance_padding and short == "pad") else ""
    return f"segments_{float(window_s)}s{hop_part}_{short}{balance_part}"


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


def balanced_chunks(
    n_samples: int,
    window: int,
    hop: int,
    target_valids: np.ndarray,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Cut a clip (n_samples >= window) into (start, valid_samples) spans drawn from target_valids.

    Stops once pos + max(target_valids) > n_samples so every draw from target_valids is guaranteed
    to fit. By Wald's identity, the emitted valid_samples match target_valids without length bias
    regardless of clip duration.
    """
    max_valid = int(target_valids.max())
    if max_valid <= 0 or max_valid > window:
        raise ValueError(f"target_valids must be in [1, {window}], got max {max_valid}")
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos + max_valid <= n_samples:
        valid = int(target_valids[rng.integers(len(target_valids))])
        spans.append((pos, valid))
        pos += max(1, round(valid * hop / window))
    return spans


def _natural_valids_by_label(
    files: list[dict[str, str]],
    file_frames: list[int],
    window: int,
    hop: int,
) -> dict[str, np.ndarray]:
    """Natural valid_samples per segment for each label under standard short='pad' segmentation."""
    by_label: dict[str, list[int]] = {}
    for row, frames in zip(files, file_frames):
        valids = by_label.setdefault(row["label"], [])
        n = len(segment_starts(frames, window, hop))
        if n:
            valids.extend([window] * n)
        elif frames > 0:
            valids.append(frames)
    return {label: np.asarray(valids, dtype=np.int64) for label, valids in by_label.items()}


def _padding_reference(
    files: list[dict[str, str]],
    file_frames: list[int],
    window: int,
    hop: int,
) -> tuple[str | None, np.ndarray | None, dict[str, float]]:
    """Find the most-padded label and its natural valid_samples distribution.

    Returns (ref_label, ref_valids, pad_rates). If fewer than two labels exist or no label has
    any padded segments, returns (None, None, pad_rates).
    """
    valids_by_label = _natural_valids_by_label(files, file_frames, window, hop)
    pad_rates = {label: float((v < window).mean()) if len(v) else 0.0 for label, v in valids_by_label.items()}
    if len(valids_by_label) < 2:
        return None, None, pad_rates
    ref_label = max(sorted(pad_rates), key=lambda label: pad_rates[label])
    if pad_rates[ref_label] == 0.0:
        return None, None, pad_rates
    return ref_label, valids_by_label[ref_label], pad_rates


def _extract_spans(audio: np.ndarray, spans: list[tuple[int, int]], window: int) -> np.ndarray:
    """Slice (start, valid) spans from audio and right-pad any span shorter than window with zeros."""
    out = np.zeros((len(spans), window), dtype=audio.dtype)
    for i, (start, valid) in enumerate(spans):
        out[i, :valid] = audio[start : start + valid]
    return out


def plan_dataset_segments(
    files: list[dict[str, str]],
    raw_dir: Path,
    window: int,
    hop: int,
    short: ShortMode = "pad",
    balance_padding: bool = True,
    seed: int = DEFAULT_SEED,
) -> tuple[list[list[tuple[int, int]] | None], list[int]]:
    """Plan per-file segment spans using header-only reads.

    Returns (plans, counts). Each plan entry is a list of (start_sample, valid_samples) spans, or
    None for a short clip handled by `segment()` (e.g. short="loop").
    """
    if short not in ("pad", "loop", "drop"):
        raise ValueError(f"unknown short mode: {short!r}")
    if window <= 0 or hop <= 0:
        raise ValueError("window_s and hop_s must be positive")

    file_frames = [sf.info(raw_dir / row["path"]).frames for row in files]

    ref_label = ref_valids = None
    pad_rates: dict[str, float] = {}
    if balance_padding and short == "pad":
        ref_label, ref_valids, pad_rates = _padding_reference(files, file_frames, window, hop)

    rng = np.random.default_rng(seed)
    plans: list[list[tuple[int, int]] | None] = []
    counts: list[int] = []
    for row, frames in zip(files, file_frames):
        if frames == 0:
            plans.append([])
            counts.append(0)
        elif frames < window:
            if short == "drop":
                plans.append([])
                counts.append(0)
            elif short == "pad":
                plans.append([(0, frames)])
                counts.append(1)
            else:
                plans.append(None)
                counts.append(1)
        elif ref_valids is not None and row["label"] != ref_label and pad_rates[row["label"]] < pad_rates[ref_label]:
            spans = balanced_chunks(frames, window, hop, ref_valids, rng)
            plans.append(spans)
            counts.append(len(spans))
        else:
            spans = [(s, window) for s in segment_starts(frames, window, hop)]
            plans.append(spans)
            counts.append(len(spans))
    return plans, counts


def extract_file_segments(
    audio: np.ndarray,
    sample_rate: int,
    window_s: float,
    hop_s: float | None,
    short: ShortMode,
    spans: list[tuple[int, int]] | None,
) -> tuple[np.ndarray, list[float], list[str], list[int]]:
    """Extract planned windows for one file, returning (windows, starts_s, fills, valid_samples)."""
    window = round(window_s * sample_rate)
    hop = round((hop_s if hop_s is not None else window_s) * sample_rate)
    if spans is None:
        windows, fill = segment(audio, sample_rate, window_s, hop_s, short)
        n = len(windows)
        return (
            windows,
            [round(i * hop / sample_rate, 4) for i in range(n)],
            [fill] * n,
            [window] * n,
        )
    windows = _extract_spans(audio, spans, window)
    starts_s = [round(start / sample_rate, 4) for start, _ in spans]
    fills = ["pad" if valid < window else "none" for _, valid in spans]
    valids = [valid for _, valid in spans]
    return windows, starts_s, fills, valids


def segment_dataset(
    kept_csv: Path = DEFAULT_KEPT_CSV,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path | None = None,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float | None = None,
    short: ShortMode = "pad",
    balance_padding: bool = True,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Segment every file listed in kept_csv and write segments.npy + segments.csv to out_dir.

    When short == "pad" and balance_padding is True, recordings from less-padded classes that are
    at least window_s long are cut into variable-length chunks drawn from the most-padded class's
    valid_samples distribution and right-padded to window_s. This removes the shortcut where models
    detect padding instead of the acoustic class.
    """
    if short not in ("pad", "loop", "drop"):
        raise ValueError(f"unknown short mode: {short!r}")
    with Path(kept_csv).open() as f:
        files = list(csv.DictReader(f))
    if out_dir is None:
        out_dir = DEFAULT_OUT_ROOT / segments_dir_name(window_s, hop_s, short, balance_padding)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_rates = {int(row["sample_rate"]) for row in files}
    if len(sample_rates) != 1:
        raise ValueError(f"all files must share one sample rate, found {sorted(sample_rates)}; resample first")
    sample_rate = sample_rates.pop()
    window = round(window_s * sample_rate)
    hop = round((hop_s if hop_s is not None else window_s) * sample_rate)

    plans, counts = plan_dataset_segments(files, raw_dir, window, hop, short, balance_padding, seed)
    total = sum(counts)

    segments = np.lib.format.open_memmap(out_dir / "segments.npy", mode="w+", dtype=np.int16, shape=(total, window))
    index = 0
    with (out_dir / "segments.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "label", "start_s", "fill", "valid_samples"])
        for row, spans, count in zip(tqdm(files, unit="file"), plans, counts):
            if count == 0:
                continue
            audio, _ = sf.read(raw_dir / row["path"], dtype="int16", always_2d=True)
            audio = audio.mean(axis=1).astype(np.int16)
            windows, starts_s, fills, valids = extract_file_segments(audio, sample_rate, window_s, hop_s, short, spans)
            segments[index : index + len(windows)] = windows
            for i, (start_s, fill, valid) in enumerate(zip(starts_s, fills, valids)):
                writer.writerow([index + i, row["path"], row["label"], start_s, fill, valid])
            index += len(windows)
    segments.flush()
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut cleaned recordings into fixed-length windows.")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_S, help="window length in seconds (default 1.0)")
    parser.add_argument("--hop", type=float, default=None, help="step between windows in seconds (default: window, no overlap)")
    parser.add_argument("--short", choices=["pad", "loop", "drop"], default="pad", help="what to do with clips shorter than one window")
    parser.add_argument(
        "--balance-padding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="cut and pad longer classes to match the most-padded class (default: enabled when --short pad)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed for balanced chunk lengths")
    parser.add_argument("--kept-csv", type=Path, default=DEFAULT_KEPT_CSV, help="kept.csv from the cleaning step")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="folder the paths in kept.csv are relative to")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: data/processed/detection/segments_<window>s_<short>/")
    args = parser.parse_args()

    out_dir = segment_dataset(
        args.kept_csv, args.raw_dir, args.out_dir, args.window, args.hop, args.short, args.balance_padding, args.seed
    )

    with (out_dir / "segments.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = sorted({r["label"] for r in rows})
    for label in labels:
        label_rows = [r for r in rows if r["label"] == label]
        filled = sum(1 for r in label_rows if r["fill"] != "none")
        pct = 100.0 * filled / len(label_rows) if label_rows else 0.0
        print(f"{label:>10}: {len(label_rows):>8} segments, {filled:>8} padded/extended ({pct:.1f}%)")
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
