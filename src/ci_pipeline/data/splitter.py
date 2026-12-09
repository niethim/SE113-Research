"""Deterministic repo-disjoint and chronological dataset splitting with leakage verification."""

from __future__ import annotations

import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ci_pipeline.contracts import LeakageError, SplitConfig


@dataclass
class SplitResult:
    """Container for train/val/test split DataFrames and split audit metadata."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    metadata: dict[str, Any]


def verify_no_split_leakage(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    require_repo_disjoint: bool = True,
) -> None:
    """Assert zero record_id overlap and (optionally) zero repository overlap across splits."""
    for name, frame in (("train", train), ("val", val), ("test", test)):
        if "record_id" not in frame.columns:
            raise ValueError(f"Split '{name}' is missing required column 'record_id'")
        if require_repo_disjoint and "repository" not in frame.columns:
            raise ValueError(f"Split '{name}' is missing required column 'repository'")

    split_pairs = (
        ("train", "val", train, val),
        ("train", "test", train, test),
        ("val", "test", val, test),
    )

    for left_name, right_name, left_df, right_df in split_pairs:
        left_ids = set(left_df["record_id"].astype(str))
        right_ids = set(right_df["record_id"].astype(str))
        id_overlap = sorted(left_ids & right_ids)
        if id_overlap:
            raise LeakageError(
                f"Detected record_id leakage between {left_name} and {right_name}: "
                f"{len(id_overlap)} overlapping IDs (sample: {id_overlap[:5]})"
            )

        if require_repo_disjoint:
            left_repos = set(left_df["repository"].astype(str))
            right_repos = set(right_df["repository"].astype(str))
            repo_overlap = sorted(left_repos & right_repos)
            if repo_overlap:
                raise LeakageError(
                    f"Detected repository leakage between {left_name} and {right_name}: "
                    f"{repo_overlap[:5]}"
                )


def _compute_partition_sizes(total: int, cfg: SplitConfig) -> tuple[int, int, int]:
    if total < 3:
        raise ValueError(f"Splitting requires at least 3 rows, got {total}")

    n_train = max(1, int(round(total * cfg.train_ratio)))
    n_val = max(1, int(round(total * cfg.val_ratio)))

    while n_train + n_val >= total:
        if n_train >= n_val and n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break

    n_test = total - n_train - n_val
    if n_train < 1 or n_val < 1 or n_test < 1:
        raise ValueError(
            f"Could not form non-empty splits for total={total} with ratios "
            f"({cfg.train_ratio}, {cfg.val_ratio}, {cfg.test_ratio})"
        )
    return n_train, n_val, n_test


def _row_level_fallback_split(
    df: pd.DataFrame,
    cfg: SplitConfig,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic row-level split (stratified by failure_type when present)."""
    ordered = df.sort_values("record_id", kind="mergesort").reset_index(drop=True)
    n_train, n_val, n_test = _compute_partition_sizes(len(ordered), cfg)
    rng = random.Random(seed)

    if "failure_type" in ordered.columns:
        capacities = {"train": n_train, "val": n_val, "test": n_test}
        assigned: dict[str, list[int]] = {"train": [], "val": [], "test": []}
        targets = {"train": float(n_train), "val": float(n_val), "test": float(n_test)}

        grouped_indices: dict[str, list[int]] = {}
        for idx, label in enumerate(ordered["failure_type"].astype(str).tolist()):
            grouped_indices.setdefault(label, []).append(idx)

        for label in sorted(grouped_indices.keys()):
            idxs = grouped_indices[label]
            rng.shuffle(idxs)
            for idx in idxs:
                available = [s for s in ("train", "val", "test") if capacities[s] > 0]
                best = max(
                    available,
                    key=lambda s: capacities[s] / max(targets[s], 1.0),
                )
                assigned[best].append(idx)
                capacities[best] -= 1

        train_df = ordered.iloc[sorted(assigned["train"])].reset_index(drop=True)
        val_df = ordered.iloc[sorted(assigned["val"])].reset_index(drop=True)
        test_df = ordered.iloc[sorted(assigned["test"])].reset_index(drop=True)
        return train_df, val_df, test_df

    indices = list(range(len(ordered)))
    rng.shuffle(indices)
    train_idx = sorted(indices[:n_train])
    val_idx = sorted(indices[n_train : n_train + n_val])
    test_idx = sorted(indices[n_train + n_val :])
    return (
        ordered.iloc[train_idx].reset_index(drop=True),
        ordered.iloc[val_idx].reset_index(drop=True),
        ordered.iloc[test_idx].reset_index(drop=True),
    )


def _class_distribution(df: pd.DataFrame) -> dict[str, int]:
    if "failure_type" not in df.columns or df.empty:
        return {}
    counts = df["failure_type"].astype(str).value_counts().to_dict()
    return {str(k): int(v) for k, v in sorted(counts.items())}


def _repo_disjoint_split(
    df: pd.DataFrame,
    cfg: SplitConfig,
    seed: int,
) -> SplitResult:
    if "repository" not in df.columns:
        raise ValueError("Repo-disjoint splitting requires a 'repository' column")

    repo_series = df["repository"].astype(str)
    repo_counts = repo_series.value_counts().to_dict()
    unique_repos = sorted(repo_counts.keys())

    if len(unique_repos) < 3:
        if not cfg.allow_single_repo_fallback:
            raise ValueError(
                f"Repo-disjoint splitting requires at least 3 unique repositories, "
                f"found {len(unique_repos)} ({unique_repos}). "
                f"Pass allow_single_repo_fallback=True for single/small-repo smoke tests."
            )
        train_df, val_df, test_df = _row_level_fallback_split(df, cfg, seed)
        verify_no_split_leakage(train_df, val_df, test_df, require_repo_disjoint=False)
        metadata: dict[str, Any] = {
            "strategy": "repo",
            "seed": seed,
            "fallback_used": True,
            "require_repo_disjoint": False,
            "ratios": {
                "train": cfg.train_ratio,
                "val": cfg.val_ratio,
                "test": cfg.test_ratio,
            },
            "counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "class_distribution": {
                "train": _class_distribution(train_df),
                "val": _class_distribution(val_df),
                "test": _class_distribution(test_df),
            },
            "repo_counts": {
                "train": int(train_df["repository"].nunique()),
                "val": int(val_df["repository"].nunique()),
                "test": int(test_df["repository"].nunique()),
            },
            "repos": {
                "train": sorted(train_df["repository"].astype(str).unique().tolist()),
                "val": sorted(val_df["repository"].astype(str).unique().tolist()),
                "test": sorted(test_df["repository"].astype(str).unique().tolist()),
            },
        }
        return SplitResult(train=train_df, val=val_df, test=test_df, metadata=metadata)

    # Deterministic seeded tie-breakers generated in sorted repo order (row-order independent)
    rng = random.Random(seed)
    tie_breakers = {repo: rng.random() for repo in unique_repos}

    total_rows = len(df)
    split_ratios = {"train": cfg.train_ratio, "val": cfg.val_ratio, "test": cfg.test_ratio}
    targets = {s: total_rows * r for s, r in split_ratios.items()}
    assigned_repos: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    cur_rows: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_priority = {"train": 2, "test": 1, "val": 0}

    has_labels = "failure_type" in df.columns
    if has_labels:
        label_series = df["failure_type"].astype(str)
        class_totals = {str(k): int(v) for k, v in label_series.value_counts().to_dict().items()}
        repo_class_counts: dict[str, dict[str, int]] = {r: {} for r in unique_repos}
        for repo_val, lbl_val in zip(repo_series.tolist(), label_series.tolist(), strict=True):
            bucket = repo_class_counts[repo_val]
            bucket[lbl_val] = bucket.get(lbl_val, 0) + 1

        # Place repos with rarest classes first so rare subtypes spread across all 3 splits.
        ordered_repos = sorted(
            unique_repos,
            key=lambda r: (
                min(class_totals[c] for c in repo_class_counts[r]),
                -int(repo_counts[r]),
                tie_breakers[r],
            ),
        )
        cur_class: dict[str, dict[str, int]] = {
            s: {c: 0 for c in class_totals} for s in ("train", "val", "test")
        }
        class_targets: dict[str, dict[str, float]] = {
            s: {c: class_totals[c] * split_ratios[s] for c in class_totals}
            for s in ("train", "val", "test")
        }

        for idx, repo in enumerate(ordered_repos):
            remaining_repos = len(ordered_repos) - idx
            empty_splits = [s for s in ("train", "val", "test") if not assigned_repos[s]]
            candidates = (
                empty_splits if len(empty_splits) == remaining_repos else ["train", "val", "test"]
            )
            r_classes = repo_class_counts[repo]

            def _score_split(s: str, _rc: dict[str, int] = r_classes) -> tuple[float, float, int]:
                class_score = 0.0
                for c, cnt in _rc.items():
                    rarity_weight = total_rows / max(float(class_totals[c]), 1.0)
                    deficit = (class_targets[s][c] - cur_class[s][c]) / max(
                        class_targets[s][c], 1.0
                    )
                    zero_bonus = 2.0 if cur_class[s][c] == 0 else 0.0
                    class_score += rarity_weight * (deficit + zero_bonus) * (cnt / max(repo_counts[repo], 1))
                row_deficit = (targets[s] - cur_rows[s]) / max(targets[s], 1.0)
                return (class_score + row_deficit, row_deficit, split_priority[s])

            best_split = max(candidates, key=_score_split)
            assigned_repos[best_split].append(repo)
            cur_rows[best_split] += int(repo_counts[repo])
            for c, cnt in r_classes.items():
                cur_class[best_split][c] += cnt
    else:
        ordered_repos = sorted(
            unique_repos, key=lambda r: (-int(repo_counts[r]), tie_breakers[r])
        )
        for idx, repo in enumerate(ordered_repos):
            remaining_repos = len(ordered_repos) - idx
            empty_splits = [s for s in ("train", "val", "test") if not assigned_repos[s]]
            candidates = (
                empty_splits if len(empty_splits) == remaining_repos else ["train", "val", "test"]
            )

            best_split = max(
                candidates,
                key=lambda s: (targets[s] - cur_rows[s]) / max(targets[s], 1.0),
            )
            assigned_repos[best_split].append(repo)
            cur_rows[best_split] += int(repo_counts[repo])

    train_repos = set(assigned_repos["train"])
    val_repos = set(assigned_repos["val"])
    test_repos = set(assigned_repos["test"])
    if (train_repos & val_repos) or (train_repos & test_repos) or (val_repos & test_repos):
        raise LeakageError("Internal error: repository sets overlap across splits")

    # Sort each split deterministically by record_id for order-independent reproducibility
    train_df = (
        df[repo_series.isin(train_repos)]
        .sort_values("record_id", kind="mergesort")
        .reset_index(drop=True)
    )
    val_df = (
        df[repo_series.isin(val_repos)]
        .sort_values("record_id", kind="mergesort")
        .reset_index(drop=True)
    )
    test_df = (
        df[repo_series.isin(test_repos)]
        .sort_values("record_id", kind="mergesort")
        .reset_index(drop=True)
    )

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Repo-disjoint split produced an empty partition: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    verify_no_split_leakage(train_df, val_df, test_df, require_repo_disjoint=True)

    metadata = {
        "strategy": "repo",
        "seed": seed,
        "fallback_used": False,
        "require_repo_disjoint": True,
        "ratios": {
            "train": cfg.train_ratio,
            "val": cfg.val_ratio,
            "test": cfg.test_ratio,
        },
        "counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "class_distribution": {
            "train": _class_distribution(train_df),
            "val": _class_distribution(val_df),
            "test": _class_distribution(test_df),
        },
        "repo_counts": {
            "train": len(train_repos),
            "val": len(val_repos),
            "test": len(test_repos),
        },
        "repos": {
            "train": sorted(train_repos),
            "val": sorted(val_repos),
            "test": sorted(test_repos),
        },
    }
    return SplitResult(train=train_df, val=val_df, test=test_df, metadata=metadata)


def _chronological_split(
    df: pd.DataFrame,
    cfg: SplitConfig,
    seed: int,
) -> SplitResult:
    if "previous_commit_timestamp" not in df.columns:
        raise ValueError("Chronological splitting requires a 'previous_commit_timestamp' column")

    raw_ts = df["previous_commit_timestamp"].astype("string")
    normalized_ts = raw_ts.str.replace("+00:00Z", "+00:00", regex=False)
    parsed_ts = pd.to_datetime(normalized_ts, format="ISO8601", utc=True, errors="coerce")
    retry_mask = parsed_ts.isna() & normalized_ts.fillna("").str.strip().ne("")
    if retry_mask.any():
        retried = pd.to_datetime(
            normalized_ts.loc[retry_mask], format="mixed", utc=True, errors="coerce"
        )
        parsed_ts = parsed_ts.copy()
        parsed_ts.loc[retry_mask] = retried.astype(parsed_ts.dtype)

    if parsed_ts.isna().all():
        raise ValueError(
            "Chronological splitting failed: all 'previous_commit_timestamp' values "
            "are missing or unparseable."
        )

    missing_count = int(parsed_ts.isna().sum())
    work = df.copy()
    work["_parsed_ts"] = parsed_ts
    work = work.sort_values(
        by=["_parsed_ts", "record_id"],
        ascending=[True, True],
        na_position="first",
        kind="mergesort",
    ).reset_index(drop=True)

    n_train, n_val, _n_test = _compute_partition_sizes(len(work), cfg)

    train_raw = work.iloc[:n_train]
    val_raw = work.iloc[n_train : n_train + n_val]
    test_raw = work.iloc[n_train + n_val :]

    def _ts_bounds(part: pd.DataFrame) -> dict[str, str | None]:
        valid = part["_parsed_ts"].dropna()
        if valid.empty:
            return {"min": None, "max": None}
        return {"min": valid.min().isoformat(), "max": valid.max().isoformat()}

    time_bounds = {
        "train": _ts_bounds(train_raw),
        "val": _ts_bounds(val_raw),
        "test": _ts_bounds(test_raw),
    }

    train_df = train_raw.drop(columns=["_parsed_ts"]).reset_index(drop=True)
    val_df = val_raw.drop(columns=["_parsed_ts"]).reset_index(drop=True)
    test_df = test_raw.drop(columns=["_parsed_ts"]).reset_index(drop=True)

    verify_no_split_leakage(train_df, val_df, test_df, require_repo_disjoint=False)

    metadata: dict[str, Any] = {
        "strategy": "time",
        "seed": seed,
        "fallback_used": False,
        "require_repo_disjoint": False,
        "ratios": {
            "train": cfg.train_ratio,
            "val": cfg.val_ratio,
            "test": cfg.test_ratio,
        },
        "counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "class_distribution": {
            "train": _class_distribution(train_df),
            "val": _class_distribution(val_df),
            "test": _class_distribution(test_df),
        },
        "missing_timestamps_count": missing_count,
        "time_bounds": time_bounds,
    }
    return SplitResult(train=train_df, val=val_df, test=test_df, metadata=metadata)


def split_dataset(
    df: pd.DataFrame,
    cfg: SplitConfig,
    seed: int = 42,
) -> SplitResult:
    """Split a canonical prepared dataset into non-overlapping train/val/test partitions."""
    if len(df) < 3:
        raise ValueError(f"Dataset must have at least 3 rows to split, got {len(df)}")
    if "record_id" not in df.columns:
        raise ValueError("Dataset is missing required column 'record_id'")

    if cfg.strategy == "repo":
        return _repo_disjoint_split(df, cfg, seed)
    if cfg.strategy == "time":
        return _chronological_split(df, cfg, seed)
    raise ValueError(f"Unsupported split strategy: {cfg.strategy!r}")


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_json(payload: dict[str, Any], target: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def save_splits(result: SplitResult, output_dir: str | Path) -> dict[str, Path]:
    """Atomically write train/val/test Parquet files and split_metadata.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        "train": out / "train.parquet",
        "val": out / "val.parquet",
        "test": out / "test.parquet",
        "metadata": out / "split_metadata.json",
    }
    _atomic_write_parquet(result.train, paths["train"])
    _atomic_write_parquet(result.val, paths["val"])
    _atomic_write_parquet(result.test, paths["test"])
    _atomic_write_json(result.metadata, paths["metadata"])
    return paths


def load_splits(splits_dir: str | Path) -> SplitResult:
    """Load train/val/test Parquet files and split_metadata.json from splits_dir."""
    root = Path(splits_dir)
    required = {
        "train": root / "train.parquet",
        "val": root / "val.parquet",
        "test": root / "test.parquet",
        "metadata": root / "split_metadata.json",
    }
    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing split artifact(s) in {root}: {missing}")

    train_df = pd.read_parquet(required["train"])
    val_df = pd.read_parquet(required["val"])
    test_df = pd.read_parquet(required["test"])
    metadata = json.loads(required["metadata"].read_text(encoding="utf-8"))
    return SplitResult(train=train_df, val=val_df, test=test_df, metadata=metadata)
