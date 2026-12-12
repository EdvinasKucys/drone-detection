"""Feature extraction from audio windows: log-mel spectrograms and MFCCs.

`extract_features()` works on one segment or a batch and is used both for
training data and at inference time. Running this module reads the normalized
segments from a segmentation output folder and writes next to them:

    logmel.npy       float32, shape (n_segments, n_mels, n_frames), in dB
    mfcc.npy         float32, shape (n_segments, n_mfcc, n_frames)
    features.json    the FeatureConfig used, so inference can reproduce it

    uv run python -m drone_detection.preprocessing.features data/processed/detection/segments_1.0s_pad
"""

import argparse
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import scipy.fft
from tqdm import tqdm

CHUNK_ROWS = 1024


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    n_fft: int = 400  # 25 ms frames
    hop_length: int = 160  # 10 ms between frames
    n_mels: int = 64
    fmin: float = 0.0
    fmax: float = 8000.0
    n_mfcc: int = 20
    top_db: float = 80.0  # per segment, log-mel values are clipped to max - top_db

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.n_fft <= 0 or self.hop_length <= 0:
            raise ValueError(f"n_fft and hop_length must be positive, got n_fft={self.n_fft}, hop_length={self.hop_length}")
        if self.n_mels <= 0 or self.n_mfcc <= 0:
            raise ValueError(f"n_mels and n_mfcc must be positive, got n_mels={self.n_mels}, n_mfcc={self.n_mfcc}")
        if self.n_mfcc > self.n_mels:
            raise ValueError(f"n_mfcc ({self.n_mfcc}) cannot exceed n_mels ({self.n_mels})")
        nyquist = self.sample_rate / 2.0
        if not (0.0 <= self.fmin < self.fmax <= nyquist):
            raise ValueError(f"must satisfy 0 <= fmin < fmax <= {nyquist}, got fmin={self.fmin}, fmax={self.fmax}")
        if self.top_db <= 0:
            raise ValueError(f"top_db must be positive, got {self.top_db}")

    def n_frames(self, n_samples: int) -> int:
        padded = n_samples + 2 * (self.n_fft // 2)
        if padded < self.n_fft:
            return 0
        return 1 + (padded - self.n_fft) // self.hop_length


@lru_cache
def _mel_basis(config: FeatureConfig) -> np.ndarray:
    return librosa.filters.mel(
        sr=config.sample_rate, n_fft=config.n_fft, n_mels=config.n_mels, fmin=config.fmin, fmax=config.fmax
    ).astype(np.float32)


def log_mel_spectrogram(segments: np.ndarray, config: FeatureConfig = FeatureConfig()) -> np.ndarray:
    """Log-mel spectrogram in dB of one segment (1-D) or a batch (2-D). Returns (..., n_mels, n_frames)."""
    single = segments.ndim == 1
    x = np.atleast_2d(segments).astype(np.float32)

    pad = config.n_fft // 2
    x = np.pad(x, ((0, 0), (pad, pad)))
    frames = np.lib.stride_tricks.sliding_window_view(x, config.n_fft, axis=1)[:, :: config.hop_length]
    window = librosa.filters.get_window("hann", config.n_fft, fftbins=True).astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window, axis=-1)) ** 2
    mel = np.einsum("mf,btf->bmt", _mel_basis(config), power.astype(np.float32))

    db = 10.0 * np.log10(np.maximum(mel, 1e-10))
    db = np.maximum(db, db.max(axis=(1, 2), keepdims=True) - config.top_db).astype(np.float32)
    return db[0] if single else db


def mfcc_from_log_mel(log_mel: np.ndarray, config: FeatureConfig = FeatureConfig()) -> np.ndarray:
    """MFCCs (DCT-II of the log-mel bands) from the output of log_mel_spectrogram. Returns (..., n_mfcc, n_frames)."""
    return scipy.fft.dct(log_mel, type=2, axis=-2, norm="ortho")[..., : config.n_mfcc, :].astype(np.float32)


def extract_features(segments: np.ndarray, config: FeatureConfig = FeatureConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Return (log_mel, mfcc) for one segment or a batch of segments."""
    log_mel = log_mel_spectrogram(segments, config)
    return log_mel, mfcc_from_log_mel(log_mel, config)


def extract_dataset(segments_dir: Path, config: FeatureConfig = FeatureConfig(), source: str = "segments_zscore.npy") -> None:
    """Compute log-mel and MFCC features for every segment in segments_dir/source."""
    segments_dir = Path(segments_dir)
    segments = np.load(segments_dir / source, mmap_mode="r")
    n, n_samples = segments.shape
    n_frames = config.n_frames(n_samples)

    log_mel_out = np.lib.format.open_memmap(
        segments_dir / "logmel.npy", mode="w+", dtype=np.float32, shape=(n, config.n_mels, n_frames)
    )
    mfcc_out = np.lib.format.open_memmap(
        segments_dir / "mfcc.npy", mode="w+", dtype=np.float32, shape=(n, config.n_mfcc, n_frames)
    )
    for start in tqdm(range(0, n, CHUNK_ROWS), unit="chunk"):
        end = start + CHUNK_ROWS
        log_mel_out[start:end], mfcc_out[start:end] = extract_features(np.asarray(segments[start:end]), config)
    log_mel_out.flush()
    mfcc_out.flush()

    (segments_dir / "features.json").write_text(json.dumps({"source": source, **asdict(config)}, indent=2) + "\n")


def main() -> None:
    defaults = FeatureConfig()
    parser = argparse.ArgumentParser(description="Compute log-mel spectrograms and MFCCs for every segment.")
    parser.add_argument("segments_dir", type=Path, help="folder containing segments_zscore.npy")
    parser.add_argument("--source", default="segments_zscore.npy", help="segments file to read (default: the normalized one)")
    parser.add_argument("--sample-rate", type=int, default=defaults.sample_rate)
    parser.add_argument("--n-fft", type=int, default=defaults.n_fft, help="samples per STFT frame")
    parser.add_argument("--hop-length", type=int, default=defaults.hop_length, help="samples between frames")
    parser.add_argument("--n-mels", type=int, default=defaults.n_mels)
    parser.add_argument("--n-mfcc", type=int, default=defaults.n_mfcc)
    parser.add_argument("--fmin", type=float, default=defaults.fmin)
    parser.add_argument("--fmax", type=float, default=defaults.fmax)
    args = parser.parse_args()

    config = FeatureConfig(
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        fmin=args.fmin,
        fmax=args.fmax,
        n_mfcc=args.n_mfcc,
    )
    extract_dataset(args.segments_dir, config, args.source)
    print(f"Written logmel.npy, mfcc.npy and features.json to {args.segments_dir}")


if __name__ == "__main__":
    main()
