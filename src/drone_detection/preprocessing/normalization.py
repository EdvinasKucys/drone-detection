"""Z-score normalization of audio segments.

Each segment is normalized on its own: x' = (x - mean) / std, so every segment
ends up with mean 0 and standard deviation 1 regardless of how loud the
recording was. Running this module normalizes a segmentation output folder:

    segments.npy            int16 input from the segmentation step
    segments_zscore.npy     float32 output, same shape and row order

    uv run python -m drone_detection.preprocessing.normalization data/processed/detection/segments_1.0s_pad
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from tqdm import tqdm

INT16_SCALE = 32768.0
DEFAULT_MIN_STD = 1e-4
CHUNK_ROWS = 4096


def zscore(
    segments: np.ndarray,
    valid_samples: np.ndarray | int | None = None,
    min_std: float = DEFAULT_MIN_STD,
) -> np.ndarray:
    """Z-score normalize one segment (1-D) or a batch of segments (2-D, one per row).

    valid_samples gives, per segment, how many leading samples are real audio;
    mean and std are computed on those only and the padding after them stays 0.
    Defaults to the full segment length.

    Integer input is scaled to [-1, 1) first, so min_std is on that scale. A
    segment whose std is below min_std (silence) becomes all zeros instead of
    having its noise floor amplified to unit variance.
    """
    single = segments.ndim == 1
    x = np.atleast_2d(segments).astype(np.float32)
    if np.issubdtype(segments.dtype, np.integer):
        x /= INT16_SCALE

    length = x.shape[1]
    valid = (
        np.full(len(x), length)
        if valid_samples is None
        else np.clip(np.broadcast_to(np.asarray(valid_samples), (len(x),)), 0, length)
    )
    mask = np.arange(length)[None, :] < valid[:, None]
    count = np.maximum(valid, 1)[:, None]

    mean = np.where(mask, x, 0).sum(axis=1, keepdims=True) / count
    std = np.sqrt((np.where(mask, x - mean, 0) ** 2).sum(axis=1, keepdims=True) / count)

    out = np.where(mask & (std >= min_std), (x - mean) / np.maximum(std, min_std), 0).astype(np.float32)
    return out[0] if single else out


def normalize_dataset(segments_dir: Path, min_std: float = DEFAULT_MIN_STD) -> tuple[Path, int]:
    """Write segments_zscore.npy next to segments.npy, using valid_samples from segments.csv if present.

    Returns the output path and the number of segments that were silenced for being below min_std.
    """
    segments_dir = Path(segments_dir)
    segments = np.load(segments_dir / "segments.npy", mmap_mode="r")
    with (segments_dir / "segments.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(segments):
        raise ValueError(f"segments.csv has {len(rows)} rows but segments.npy has {len(segments)}")
    valid = np.array([int(r.get("valid_samples") or segments.shape[1]) for r in rows])

    out_path = segments_dir / "segments_zscore.npy"
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=segments.shape)
    silenced = 0
    for start in tqdm(range(0, len(segments), CHUNK_ROWS), unit="chunk"):
        end = start + CHUNK_ROWS
        chunk = zscore(np.asarray(segments[start:end]), valid[start:end], min_std)
        out[start:end] = chunk
        silenced += int((~chunk.any(axis=1)).sum())
    out.flush()
    return out_path, silenced


def main() -> None:
    parser = argparse.ArgumentParser(description="Z-score normalize every segment in a segmentation output folder.")
    parser.add_argument("segments_dir", type=Path, help="folder containing segments.npy and segments.csv")
    parser.add_argument("--min-std", type=float, default=DEFAULT_MIN_STD, help="segments quieter than this become all zeros")
    args = parser.parse_args()

    out_path, silenced = normalize_dataset(args.segments_dir, args.min_std)
    print(f"Written to {out_path}")
    print(f"{silenced} segments were below --min-std and set to zeros")


if __name__ == "__main__":
    main()
