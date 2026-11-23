# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "huggingface_hub>=0.24",
#     "pyarrow>=15",
#     "tqdm>=4.66",
# ]
# ///
"""Download the DADS dataset and extract it into data/raw/detection/.

Source: https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples

The dataset is published as Parquet shards whose rows hold the raw WAV bytes
and a label (0 = no drone, 1 = drone). Each row is written out as a WAV file:

    data/raw/detection/drone/dads_<shard>_<row>.wav
    data/raw/detection/no_drone/dads_<shard>_<row>.wav

Re-running the script skips shards that were already extracted.
"""

import argparse
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

REPO_ID = "geronimobasso/drone-audio-detection-samples"
LABEL_DIRS = {0: "no_drone", 1: "drone"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "raw" / "detection"


def list_shards() -> list[str]:
    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset")
    return sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))


def extract_shard(parquet_path: Path, shard_idx: int, out_dir: Path) -> dict[str, int]:
    counts = {name: 0 for name in LABEL_DIRS.values()}
    parquet = pq.ParquetFile(parquet_path)
    row = 0
    for batch in parquet.iter_batches(columns=["audio", "label"], batch_size=1024):
        audio = batch.column("audio").to_pylist()
        labels = batch.column("label").to_pylist()
        for item, label in zip(audio, labels):
            label_dir = LABEL_DIRS[label]
            target = out_dir / label_dir / f"dads_{shard_idx:02d}_{row:06d}.wav"
            target.write_bytes(item["bytes"])
            counts[label_dir] += 1
            row += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where drone/ and no_drone/ are created")
    parser.add_argument("--max-shards", type=int, default=None, help="only process the first N shards (for a quick test)")
    parser.add_argument("--keep-parquet", action="store_true", help="keep the downloaded Parquet shards after extraction")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    cache_dir = out_dir / ".hf_download"
    for name in LABEL_DIRS.values():
        (out_dir / name).mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    shards = list_shards()
    if args.max_shards is not None:
        shards = shards[: args.max_shards]
    print(f"Processing {len(shards)} shard(s) from {REPO_ID} into {out_dir}")

    totals = {name: 0 for name in LABEL_DIRS.values()}
    for shard_idx, shard in enumerate(tqdm(shards, unit="shard")):
        done_marker = cache_dir / f"{Path(shard).stem}.done"
        if done_marker.exists():
            continue

        local = Path(hf_hub_download(REPO_ID, shard, repo_type="dataset", local_dir=cache_dir))
        counts = extract_shard(local, shard_idx, out_dir)
        for name, n in counts.items():
            totals[name] += n
        done_marker.touch()

        if not args.keep_parquet:
            local.unlink()

    if not args.keep_parquet:
        shutil.rmtree(cache_dir / ".cache", ignore_errors=True)

    print(f"Extracted in this run: {totals['drone']} drone, {totals['no_drone']} no_drone files")


if __name__ == "__main__":
    main()
