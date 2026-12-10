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


def validate_dataset_size(dataset_size: int | float | None) -> None:
    """Validate dataset_size type and range (positive int, float in (0, 1], or None)."""
    if dataset_size is None:
        return
    if isinstance(dataset_size, bool):
        raise ValueError("dataset_size must be a positive int, a float in (0, 1], or None")
    if isinstance(dataset_size, int):
        if dataset_size <= 0:
            raise ValueError(f"dataset_size must be positive, got {dataset_size}")
        return
    if isinstance(dataset_size, float):
        if not (0.0 < dataset_size <= 1.0):
            raise ValueError(f"float dataset_size must be in (0, 1], got {dataset_size}")
        return
    raise ValueError(f"dataset_size must be an int, float, or None, got {type(dataset_size).__name__}")


def _resolve_target_total(n_total: int, dataset_size: int | float) -> int:
    validate_dataset_size(dataset_size)
    if isinstance(dataset_size, int):
        if dataset_size > n_total:
            raise ValueError(f"dataset_size ({dataset_size}) exceeds available segments ({n_total})")
        return dataset_size
    return max(1, min(n_total, round(dataset_size * n_total)))


def _allocate_counts(
    total: int,
    capacities: dict[str, int],
    weights: dict[str, float],
    tie_priority: dict[str, int] | None = None,
) -> dict[str, int]:
    """Allocate `total` integer items across keys proportionally to `weights`, capped by `capacities`."""
    allocated = {k: 0 for k in capacities}
    remaining = min(total, sum(capacities.values()))
    while remaining > 0:
        active = [k for k in capacities if allocated[k] < capacities[k] and weights[k] > 0]
        if not active:
            active = [k for k in capacities if allocated[k] < capacities[k]]
            if not active:
                break
            active_weights = {k: 1.0 for k in active}
        else:
            active_weights = {k: weights[k] for k in active}

        w_sum = sum(active_weights.values())
        ideals = {k: remaining * active_weights[k] / w_sum for k in active}

        added = 0
        for k in active:
            take = min(capacities[k] - allocated[k], int(ideals[k]))
            allocated[k] += take
            added += take
        remaining -= added
        if remaining == 0:
            break

        if any(allocated[k] == capacities[k] for k in active) and added > 0:
            continue

        still_open = [k for k in active if allocated[k] < capacities[k]]
        if not still_open:
            continue
        still_open.sort(
            key=lambda k: (
                -(ideals[k] - int(ideals[k])),
                tie_priority[k] if tie_priority is not None else 0,
                k,
            )
        )
        for k in still_open[:remaining]:
            allocated[k] += 1
            remaining -= 1
    return allocated


def _subsample_splits(
    splits: dict[str, list[dict]],
    dataset_size: int | float,
    ratios: dict[str, float],
    rng: np.random.Generator,
) -> dict[str, list[dict]]:
    """Subsample already-grouped splits to dataset_size while keeping classes balanced and leak-free."""
    n_total = sum(len(rows) for rows in splits.values())
    target_total = _resolve_target_total(n_total, dataset_size)
    if target_total == n_total:
        return splits

    split_targets = _allocate_counts(target_total, {name: len(splits[name]) for name in SPLITS}, ratios)
    global_label_counts: dict[str, int] = defaultdict(int)
    result: dict[str, list[dict]] = {}
    for name in SPLITS:
        by_label: dict[str, list[dict]] = defaultdict(list)
        for row in splits[name]:
            by_label[row["label"]].append(row)
        labels = sorted(by_label)
        label_targets = _allocate_counts(
            split_targets[name],
            {label: len(by_label[label]) for label in labels},
            {label: 1.0 for label in labels},
            tie_priority={label: global_label_counts[label] for label in labels},
        )
        chosen: list[dict] = []
        for label in labels:
            k = label_targets[label]
            if k == 0:
                continue
            label_rows = by_label[label]
            if k == len(label_rows):
                chosen.extend(label_rows)
            else:
                picked = rng.choice(len(label_rows), size=k, replace=False)
                chosen.extend(label_rows[int(i)] for i in picked)
            global_label_counts[label] += k
        chosen.sort(key=lambda r: int(r["index"]))
        result[name] = chosen
    return result


def assign_splits(
    rows: list[dict],
    ratios: dict[str, float],
    seed: int = 42,
    dataset_size: int | float | None = None,
) -> dict[str, list[dict]]:
    """Assign every row to a split, keeping rows with the same path together, separately per label.

    If dataset_size is given (an int segment count, or a float proportion in (0, 1]), each split
    is subsampled after recording-level splitting so class sizes stay balanced without any
    recording crossing splits.
    """
    total = sum(ratios.values())
    if not np.isclose(total, 1.0):
        raise ValueError(f"split ratios must sum to 1, got {total}")
    validate_dataset_size(dataset_size)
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

    if dataset_size is not None:
        result = _subsample_splits(result, dataset_size, ratios, rng)
    return result


def split_dataset(
    segments_dir: Path,
    ratios: dict[str, float],
    seed: int = 42,
    splits_dir: Path | None = None,
    dataset_size: int | float | None = None,
) -> Path:
    segments_dir = Path(segments_dir)
    splits_dir = Path(splits_dir) if splits_dir else default_splits_dir(segments_dir)
    with (segments_dir / "segments.csv").open() as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        rows = list(reader)

    result = assign_splits(rows, ratios, seed, dataset_size)

    splits_dir.mkdir(parents=True, exist_ok=True)
    for stale in splits_dir.glob("stats_*.npz"):
        stale.unlink()
    for name, split_rows in result.items():
        with (splits_dir / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(split_rows)
    config = {"segments_dir": str(segments_dir), "ratios": ratios, "seed": seed, "dataset_size": dataset_size}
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


def _parse_dataset_size(raw: str) -> int | float:
    try:
        return int(raw)
    except ValueError:
        return float(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split segments into train / val / test, grouped by source recording.")
    parser.add_argument("segments_dir", type=Path, help="folder containing segments.csv")
    parser.add_argument("--train", type=float, default=0.7, help="share of segments for training (default 0.7)")
    parser.add_argument("--val", type=float, default=0.15, help="share for validation (default 0.15)")
    parser.add_argument("--test", type=float, default=0.15, help="share for testing (default 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="random seed, same seed gives the same split")
    parser.add_argument(
        "--dataset-size",
        type=_parse_dataset_size,
        default=None,
        help="total segments to keep (int count or float proportion in (0, 1]), balanced across classes",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="default: data/splits/<dataset>/<segments folder name>/")
    args = parser.parse_args()

    ratios = {"train": args.train, "val": args.val, "test": args.test}
    splits_dir = split_dataset(args.segments_dir, ratios, args.seed, args.out_dir, args.dataset_size)
    print(summarize(splits_dir))
    print(f"\nWritten to {splits_dir}")


if __name__ == "__main__":
    main()
