"""Train / validation / test split of a segmentation output folder.

All segments cut from the same source recording go to the same split, so the
test set never contains a piece of a recording the model was trained on. The
split is done per label, so each split gets the requested share of each class
(measured in segments).

Writes to data/splits/<dataset>/<segments folder name>/, e.g. data/splits/detection/segments_1.0s_pad/:

    train.csv, val.csv, test.csv   rows of segments.csv belonging to each split
    split.json                     the settings used

    uv run python -m drone_detection.splits data/processed/detection/segments_1.0s_pad --train 0.7 --val 0.15 --test 0.15
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS_ROOT = PROJECT_ROOT / "data" / "splits"
SPLITS = ("train", "val", "test")


def default_splits_dir(segments_dir: Path) -> Path:
    segments_dir = Path(segments_dir).resolve()
    return DEFAULT_SPLITS_ROOT / segments_dir.parent.name / segments_dir.name


def assign_splits(rows: list[dict], ratios: dict[str, float], seed: int = 42) -> dict[str, list[dict]]:
    """Assign every row to a split, keeping rows with the same path together, separately per label."""
    total = sum(ratios.values())
    if not np.isclose(total, 1.0):
        raise ValueError(f"split ratios must sum to 1, got {total}")
    rng = np.random.default_rng(seed)

    by_label: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_label[row["label"]][row["path"]].append(row)

    result: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for label in sorted(by_label):
        groups = by_label[label]
        paths = sorted(groups)
        rng.shuffle(paths)
        n_label = sum(len(g) for g in groups.values())
        boundaries = np.cumsum([ratios[name] for name in SPLITS]) * n_label
        assigned = 0
        for path in paths:
            # A group goes to the split its midpoint falls in, so large recordings don't overshoot one split.
            midpoint = assigned + len(groups[path]) / 2
            split = SPLITS[min(int(np.searchsorted(boundaries, midpoint, side="right")), len(SPLITS) - 1)]
            result[split].extend(groups[path])
            assigned += len(groups[path])

    for name in SPLITS:
        result[name].sort(key=lambda r: int(r["index"]))
    return result


def split_dataset(
    segments_dir: Path,
    ratios: dict[str, float],
    seed: int = 42,
    splits_dir: Path | None = None,
) -> Path:
    segments_dir = Path(segments_dir)
    splits_dir = Path(splits_dir) if splits_dir else default_splits_dir(segments_dir)
    with (segments_dir / "segments.csv").open() as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        rows = list(reader)

    result = assign_splits(rows, ratios, seed)

    splits_dir.mkdir(parents=True, exist_ok=True)
    for stale in splits_dir.glob("stats_*.npz"):
        stale.unlink()
    for name, split_rows in result.items():
        with (splits_dir / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(split_rows)
    config = {"segments_dir": str(segments_dir), "ratios": ratios, "seed": seed}
    (splits_dir / "split.json").write_text(json.dumps(config, indent=2) + "\n")
    return splits_dir


def summarize(splits_dir: Path) -> str:
    counts: dict[str, dict[str, int]] = {}
    files: dict[str, int] = {}
    for name in SPLITS:
        with (Path(splits_dir) / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        counts[name] = defaultdict(int)
        for row in rows:
            counts[name][row["label"]] += 1
        files[name] = len({r["path"] for r in rows})
    labels = sorted({label for c in counts.values() for label in c})
    lines = [f"{'':8}" + "".join(f"{label:>12}" for label in labels) + f"{'files':>12}"]
    for name in SPLITS:
        lines.append(f"{name:8}" + "".join(f"{counts[name][label]:>12}" for label in labels) + f"{files[name]:>12}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split segments into train / val / test, grouped by source recording.")
    parser.add_argument("segments_dir", type=Path, help="folder containing segments.csv")
    parser.add_argument("--train", type=float, default=0.7, help="share of segments for training (default 0.7)")
    parser.add_argument("--val", type=float, default=0.15, help="share for validation (default 0.15)")
    parser.add_argument("--test", type=float, default=0.15, help="share for testing (default 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="random seed, same seed gives the same split")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: data/splits/<dataset>/<segments folder name>/")
    args = parser.parse_args()

    ratios = {"train": args.train, "val": args.val, "test": args.test}
    splits_dir = split_dataset(args.segments_dir, ratios, args.seed, args.out_dir)
    print(summarize(splits_dir))
    print(f"\nWritten to {splits_dir}")


if __name__ == "__main__":
    main()
