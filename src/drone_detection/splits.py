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
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS_ROOT = PROJECT_ROOT / "data" / "splits"
SPLITS = ("train", "val", "test")

SourceWeights = dict[str, dict[str, float]]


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


def validate_source_weights(source_weights: Mapping[str, Mapping[str, float]] | None) -> SourceWeights | None:
    """Validate and normalize source_weights ({label: {prefix_or_star: weight}})."""
    if source_weights is None:
        return None
    if not isinstance(source_weights, Mapping):
        raise ValueError(f"source_weights must be a dict mapping label -> {{source: weight}}, got {type(source_weights).__name__}")
    if not source_weights:
        return None

    normalized: SourceWeights = {}
    for label in sorted(source_weights):
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"source_weights label must be a non-empty string, got {label!r}")
        raw_weights = source_weights[label]
        if not isinstance(raw_weights, Mapping) or not raw_weights:
            raise ValueError(f"source_weights[{label!r}] must be a non-empty dict of {{source: weight}}")

        norm_label: dict[str, float] = {}
        for pattern, weight in raw_weights.items():
            if not isinstance(pattern, str):
                raise ValueError(f"source pattern in source_weights[{label!r}] must be a string, got {pattern!r}")
            cleaned = pattern.strip().replace("\\", "/")
            if cleaned != "*":
                cleaned = cleaned.strip("/")
            if not cleaned:
                raise ValueError(f"source pattern in source_weights[{label!r}] must not be empty")
            if cleaned in norm_label:
                raise ValueError(f"duplicate normalized source pattern {cleaned!r} in source_weights[{label!r}]")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not np.isfinite(weight) or weight < 0:
                raise ValueError(f"weight for {label!r}:{pattern!r} must be a finite number >= 0, got {weight!r}")
            norm_label[cleaned] = float(weight)

        if not any(w > 0 for w in norm_label.values()):
            raise ValueError(f"source_weights[{label!r}] must have at least one positive weight")
        normalized[label] = {k: norm_label[k] for k in sorted(norm_label)}
    return normalized


def match_source(path: str, label: str, patterns: Sequence[str]) -> str | None:
    """Match a segment's path (relative to raw_dir) to the most specific source pattern for its label.

    Patterns match prefixes of the path inside `<label>/` (e.g. "aerial" matches "no_drone/aerial/mad_helicopter/a.wav",
    "dads" matches "no_drone/dads_00_000001.wav"). Longest matching prefix wins; "*" matches any unmatched file.
    """
    norm_path = path.replace("\\", "/")
    label_prefix = f"{label}/"
    rel = norm_path[len(label_prefix) :] if norm_path.startswith(label_prefix) else norm_path

    explicit = sorted((p for p in patterns if p != "*"), key=len, reverse=True)
    for pattern in explicit:
        if rel == pattern or rel.startswith(pattern + "/") or rel.startswith(pattern):
            return pattern
    return "*" if "*" in patterns else None


def _group_rows_by_source(rows: list[dict], label: str, weights: dict[str, float]) -> dict[str, list[dict]]:
    patterns = list(weights)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        src = match_source(row["path"], label, patterns)
        if src is None:
            norm_path = row["path"].replace("\\", "/")
            rel = norm_path[len(label) + 1 :] if norm_path.startswith(f"{label}/") else norm_path
            raise ValueError(
                f"label {label!r} has file {rel!r} not matched by source_weights[{label!r}]; "
                "add '*' to match remaining files (use weight 0 to exclude them)"
            )
        grouped[src].append(row)
    return dict(grouped)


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
    tie_priority: dict[str, float] | None = None,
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
    source_weights: SourceWeights | None = None,
) -> dict[str, list[dict]]:
    """Subsample already-grouped splits to dataset_size while keeping classes balanced and leak-free.

    When source_weights is provided for a label, that label's subsampled rows are allocated across
    source groups proportionally to the requested weights (with zero-weight sources excluded).
    """
    eligible: dict[str, list[dict]] = {}
    if source_weights:
        for name in SPLITS:
            kept: list[dict] = []
            for row in splits[name]:
                label = row["label"]
                if label in source_weights:
                    src = match_source(row["path"], label, list(source_weights[label]))
                    if src is None or source_weights[label][src] == 0.0:
                        continue
                kept.append(row)
            eligible[name] = kept
    else:
        eligible = splits

    n_total = sum(len(rows) for rows in eligible.values())
    target_total = _resolve_target_total(n_total, dataset_size)
    if target_total == n_total:
        return eligible

    split_targets = _allocate_counts(target_total, {name: len(eligible[name]) for name in SPLITS}, ratios)
    global_label_counts: dict[str, int] = defaultdict(int)
    global_source_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    result: dict[str, list[dict]] = {}
    for name in SPLITS:
        by_label: dict[str, list[dict]] = defaultdict(list)
        for row in eligible[name]:
            by_label[row["label"]].append(row)
        labels = sorted(by_label)
        label_targets = _allocate_counts(
            split_targets[name],
            {label: len(by_label[label]) for label in labels},
            {label: 1.0 for label in labels},
            tie_priority={label: float(global_label_counts[label]) for label in labels},
        )
        chosen: list[dict] = []
        for label in labels:
            k = label_targets[label]
            if k == 0:
                continue
            label_rows = by_label[label]
            if source_weights and label in source_weights:
                label_sw = source_weights[label]
                by_source = _group_rows_by_source(label_rows, label, label_sw)
                active_sources = {s: s_rows for s, s_rows in by_source.items() if label_sw[s] > 0}
                source_targets = _allocate_counts(
                    k,
                    {s: len(s_rows) for s, s_rows in active_sources.items()},
                    {s: label_sw[s] for s in active_sources},
                    tie_priority={s: global_source_counts[label][s] / label_sw[s] for s in active_sources},
                )
                for src in sorted(active_sources):
                    sk = source_targets[src]
                    if sk == 0:
                        continue
                    src_rows = active_sources[src]
                    if sk == len(src_rows):
                        chosen.extend(src_rows)
                    else:
                        picked = rng.choice(len(src_rows), size=sk, replace=False)
                        chosen.extend(src_rows[int(i)] for i in picked)
                    global_source_counts[label][src] += sk
            elif k == len(label_rows):
                chosen.extend(label_rows)
            else:
                picked = rng.choice(len(label_rows), size=k, replace=False)
                chosen.extend(label_rows[int(i)] for i in picked)
            global_label_counts[label] += k
        chosen.sort(key=lambda r: int(r["index"]))
        result[name] = chosen
    return result


def _assign_groups(
    groups: dict[str, list[dict]],
    ratios: dict[str, float],
    rng: np.random.Generator,
    result: dict[str, list[dict]],
) -> None:
    paths = sorted(groups)
    rng.shuffle(paths)
    n_total = sum(len(g) for g in groups.values())
    boundaries = np.cumsum([ratios[name] for name in SPLITS]) * n_total
    assigned = 0
    for path in paths:
        # A group goes to the split its midpoint falls in, so large recordings don't overshoot one split.
        midpoint = assigned + len(groups[path]) / 2
        split = SPLITS[min(int(np.searchsorted(boundaries, midpoint, side="right")), len(SPLITS) - 1)]
        result[split].extend(groups[path])
        assigned += len(groups[path])


def assign_splits(
    rows: list[dict],
    ratios: dict[str, float],
    seed: int = 42,
    dataset_size: int | float | None = None,
    source_weights: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, list[dict]]:
    """Assign every row to a split, keeping rows with the same path together, separately per label.

    If dataset_size is given (an int segment count, or a float proportion in (0, 1]), each split
    is subsampled after recording-level splitting so class sizes stay balanced without any
    recording crossing splits.

    If source_weights is given (mapping label -> {source_prefix_or_star: weight}), recording splits
    are stratified by source group and subsampling allocates each label's budget across its sources
    according to those weights.
    """
    if any(r < 0 or not np.isfinite(r) for r in ratios.values()):
        raise ValueError(f"split ratios must be finite and non-negative, got {ratios}")
    total = sum(ratios.values())
    if not np.isclose(total, 1.0):
        raise ValueError(f"split ratios must sum to 1, got {total}")
    validate_dataset_size(dataset_size)
    norm_source_weights = validate_source_weights(source_weights)
    rng = np.random.default_rng(seed)

    by_label_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label_rows[row["label"]].append(row)

    if norm_source_weights:
        unknown = sorted(set(norm_source_weights) - set(by_label_rows))
        if unknown:
            raise ValueError(f"source_weights references unknown label(s): {unknown} (available: {sorted(by_label_rows)})")

    result: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for label in sorted(by_label_rows):
        label_rows = by_label_rows[label]
        if norm_source_weights and label in norm_source_weights:
            label_sw = norm_source_weights[label]
            by_source = _group_rows_by_source(label_rows, label, label_sw)
            missing_sources = sorted(src for src, w in label_sw.items() if w > 0 and src not in by_source)
            if missing_sources:
                raise ValueError(
                    f"source_weights[{label!r}] has positive-weight source(s) matching no files: {missing_sources}; "
                    "check the prefix or re-run prepare_data(..., force=True) after adding raw files"
                )
            for src in sorted(by_source):
                if label_sw[src] == 0.0:
                    continue
                groups: dict[str, list[dict]] = defaultdict(list)
                for row in by_source[src]:
                    groups[row["path"]].append(row)
                _assign_groups(groups, ratios, rng, result)
        else:
            groups = defaultdict(list)
            for row in label_rows:
                groups[row["path"]].append(row)
            _assign_groups(groups, ratios, rng, result)

    for name in SPLITS:
        result[name].sort(key=lambda r: int(r["index"]))

    if dataset_size is not None:
        result = _subsample_splits(result, dataset_size, ratios, rng, norm_source_weights)
    return result


def split_dataset(
    segments_dir: Path,
    ratios: dict[str, float],
    seed: int = 42,
    splits_dir: Path | None = None,
    dataset_size: int | float | None = None,
    source_weights: Mapping[str, Mapping[str, float]] | None = None,
) -> Path:
    segments_dir = Path(segments_dir)
    splits_dir = Path(splits_dir) if splits_dir else default_splits_dir(segments_dir)
    norm_source_weights = validate_source_weights(source_weights)
    with (segments_dir / "segments.csv").open() as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        rows = list(reader)

    result = assign_splits(rows, ratios, seed, dataset_size, norm_source_weights)

    splits_dir.mkdir(parents=True, exist_ok=True)
    for stale in splits_dir.glob("stats_*.npz"):
        stale.unlink()
    for name, split_rows in result.items():
        with (splits_dir / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(split_rows)
    config = {
        "segments_dir": str(segments_dir),
        "ratios": ratios,
        "seed": seed,
        "dataset_size": dataset_size,
        "source_weights": norm_source_weights,
    }
    (splits_dir / "split.json").write_text(json.dumps(config, indent=2) + "\n")
    return splits_dir


def summarize(splits_dir: Path) -> str:
    splits_dir = Path(splits_dir)
    rows_by_split: dict[str, list[dict]] = {}
    counts: dict[str, dict[str, int]] = {}
    files: dict[str, int] = {}
    for name in SPLITS:
        with (splits_dir / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        rows_by_split[name] = rows
        counts[name] = defaultdict(int)
        for row in rows:
            counts[name][row["label"]] += 1
        files[name] = len({r["path"] for r in rows})
    labels = sorted({label for c in counts.values() for label in c})
    lines = [f"{'':8}" + "".join(f"{label:>12}" for label in labels) + f"{'files':>12}"]
    for name in SPLITS:
        lines.append(f"{name:8}" + "".join(f"{counts[name][label]:>12}" for label in labels) + f"{files[name]:>12}")

    split_json = splits_dir / "split.json"
    if split_json.exists():
        cfg = json.loads(split_json.read_text())
        source_weights = cfg.get("source_weights")
        if source_weights:
            for label, label_sw in sorted(source_weights.items()):
                sources = list(label_sw)
                col_w = max(12, *(len(s) + 2 for s in sources))
                lines.append(f"\n{label} sources:")
                lines.append(f"{'':8}" + "".join(f"{s:>{col_w}}" for s in sources))
                for name in SPLITS:
                    src_counts: dict[str, int] = defaultdict(int)
                    for row in rows_by_split[name]:
                        if row["label"] == label:
                            src = match_source(row["path"], label, sources)
                            if src is not None:
                                src_counts[src] += 1
                    lines.append(f"{name:8}" + "".join(f"{src_counts[s]:>{col_w}}" for s in sources))
    return "\n".join(lines)


def _parse_dataset_size(raw: str) -> int | float:
    try:
        return int(raw)
    except ValueError:
        return float(raw)


def _parse_source_weights(raw: str) -> SourceWeights | None:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON for --source-weights: {exc}") from exc
    try:
        return validate_source_weights(parsed)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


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
    parser.add_argument(
        "--source-weights",
        type=_parse_source_weights,
        default=None,
        help='JSON mapping label -> {source_prefix: weight}, e.g. \'{"no_drone": {"aerial": 0.5, "*": 0.5}}\'',
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="default: data/splits/<dataset>/<segments folder name>/")
    args = parser.parse_args()

    ratios = {"train": args.train, "val": args.val, "test": args.test}
    splits_dir = split_dataset(args.segments_dir, ratios, args.seed, args.out_dir, args.dataset_size, args.source_weights)
    print(summarize(splits_dir))
    print(f"\nWritten to {splits_dir}")


if __name__ == "__main__":
    main()
