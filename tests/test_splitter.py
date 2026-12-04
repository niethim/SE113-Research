"""Unit tests for repo-disjoint and chronological dataset splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from ci_pipeline.contracts import LeakageError, SplitConfig
from ci_pipeline.data.splitter import (
    SplitResult,
    load_splits,
    save_splits,
    split_dataset,
    verify_no_split_leakage,
)


class TestRepoDisjointSplit:
    def test_multi_repo_split_is_disjoint_and_balanced(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        cfg = SplitConfig(strategy="repo", train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
        result = split_dataset(synthetic_prepared_df, cfg, seed=42)

        assert isinstance(result, SplitResult)
        assert len(result.train) > 0
        assert len(result.val) > 0
        assert len(result.test) > 0
        assert len(result.train) + len(result.val) + len(result.test) == len(synthetic_prepared_df)

        train_repos = set(result.train["repository"])
        val_repos = set(result.val["repository"])
        test_repos = set(result.test["repository"])
        assert train_repos & val_repos == set()
        assert train_repos & test_repos == set()
        assert val_repos & test_repos == set()
        assert len(train_repos) >= 1
        assert len(val_repos) >= 1
        assert len(test_repos) >= 1

        # 6 equal repos with 70/15/15 -> 4 train, 1 val, 1 test
        assert len(train_repos) == 4
        assert len(val_repos) == 1
        assert len(test_repos) == 1
        assert result.metadata["strategy"] == "repo"
        assert result.metadata["fallback_used"] is False

        verify_no_split_leakage(result.train, result.val, result.test, require_repo_disjoint=True)

    def test_repo_split_is_deterministic_and_order_independent(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        cfg = SplitConfig(strategy="repo")
        r1 = split_dataset(synthetic_prepared_df, cfg, seed=42)
        shuffled = synthetic_prepared_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
        r2 = split_dataset(shuffled, cfg, seed=42)

        assert set(r1.train["record_id"]) == set(r2.train["record_id"])
        assert set(r1.val["record_id"]) == set(r2.val["record_id"])
        assert set(r1.test["record_id"]) == set(r2.test["record_id"])

        # Different seed should produce a different repo assignment on equal-size repos
        r_other = split_dataset(synthetic_prepared_df, cfg, seed=7)
        assert (
            set(r1.test["repository"]) != set(r_other.test["repository"])
            or set(r1.val["repository"]) != set(r_other.val["repository"])
        )

    def test_skewed_repo_sizes_assign_largest_to_train(self) -> None:
        rows = []
        for i in range(20):
            rows.append(
                {"record_id": f"big-{i}", "repository": "org/big", "failure_type": "TYPE_A"}
            )
        for i in range(3):
            rows.append(
                {"record_id": f"s1-{i}", "repository": "org/small1", "failure_type": "PASS"}
            )
            rows.append(
                {"record_id": f"s2-{i}", "repository": "org/small2", "failure_type": "TYPE_B"}
            )
        df = pd.DataFrame(rows)
        res = split_dataset(df, SplitConfig(strategy="repo"), seed=42)
        assert "org/big" in set(res.train["repository"])
        assert len(res.val) == 3
        assert len(res.test) == 3

    def test_fewer_than_three_repos_raises_without_fallback(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        single_repo_df = synthetic_prepared_df[
            synthetic_prepared_df["repository"] == "org/repo-0"
        ].reset_index(drop=True)
        two_repo_df = synthetic_prepared_df[
            synthetic_prepared_df["repository"].isin(["org/repo-0", "org/repo-1"])
        ].reset_index(drop=True)

        cfg = SplitConfig(strategy="repo", allow_single_repo_fallback=False)
        with pytest.raises(ValueError, match="3 unique repositories"):
            split_dataset(single_repo_df, cfg, seed=42)
        with pytest.raises(ValueError, match="3 unique repositories"):
            split_dataset(two_repo_df, cfg, seed=42)

    def test_single_repo_fallback_succeeds_deterministically(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        single_repo_df = synthetic_prepared_df[
            synthetic_prepared_df["repository"] == "org/repo-0"
        ].reset_index(drop=True)
        cfg = SplitConfig(strategy="repo", allow_single_repo_fallback=True)
        r1 = split_dataset(single_repo_df, cfg, seed=42)
        r2 = split_dataset(single_repo_df, cfg, seed=42)

        assert r1.metadata["fallback_used"] is True
        assert len(r1.train) >= 1 and len(r1.val) >= 1 and len(r1.test) >= 1
        assert len(r1.train) + len(r1.val) + len(r1.test) == len(single_repo_df)
        assert list(r1.train["record_id"]) == list(r2.train["record_id"])
        assert list(r1.val["record_id"]) == list(r2.val["record_id"])
        assert list(r1.test["record_id"]) == list(r2.test["record_id"])

        verify_no_split_leakage(r1.train, r1.val, r1.test, require_repo_disjoint=False)

    def test_dataset_with_fewer_than_three_rows_raises(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        tiny = synthetic_prepared_df.iloc[:2].copy()
        with pytest.raises(ValueError, match="at least 3 rows"):
            split_dataset(tiny, SplitConfig(strategy="repo", allow_single_repo_fallback=True))
        with pytest.raises(ValueError, match="at least 3 rows"):
            split_dataset(tiny, SplitConfig(strategy="time"))


class TestChronologicalSplit:
    def test_chronological_split_ordering_and_non_overlap(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        df = synthetic_prepared_df.sample(frac=1.0, random_state=123).reset_index(drop=True)
        # Also test +00:00Z suffix resilience
        df.loc[0, "previous_commit_timestamp"] = "2024-01-01T10:00:00+00:00Z"

        res = split_dataset(df, SplitConfig(strategy="time"), seed=42)
        assert len(res.train) >= 1 and len(res.val) >= 1 and len(res.test) >= 1
        assert len(res.train) + len(res.val) + len(res.test) == len(df)
        assert res.metadata["strategy"] == "time"

        train_ts = pd.to_datetime(
            res.train["previous_commit_timestamp"].str.replace("+00:00Z", "+00:00", regex=False),
            utc=True,
        )
        val_ts = pd.to_datetime(
            res.val["previous_commit_timestamp"].str.replace("+00:00Z", "+00:00", regex=False),
            utc=True,
        )
        test_ts = pd.to_datetime(
            res.test["previous_commit_timestamp"].str.replace("+00:00Z", "+00:00", regex=False),
            utc=True,
        )
        assert train_ts.max() <= val_ts.min()
        assert val_ts.max() <= test_ts.min()

        verify_no_split_leakage(res.train, res.val, res.test, require_repo_disjoint=False)

    def test_chronological_split_fails_when_all_timestamps_missing(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        df = synthetic_prepared_df.copy()
        df["previous_commit_timestamp"] = None
        with pytest.raises(ValueError, match="previous_commit_timestamp"):
            split_dataset(df, SplitConfig(strategy="time"))

    def test_chronological_split_handles_partial_missing_timestamps(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        df = synthetic_prepared_df.copy()
        df.loc[0, "previous_commit_timestamp"] = None
        df.loc[1, "previous_commit_timestamp"] = ""
        res = split_dataset(df, SplitConfig(strategy="time"))
        assert res.metadata["missing_timestamps_count"] == 2
        assert len(res.train) + len(res.val) + len(res.test) == len(df)

    def test_chronological_split_mixed_fractional_and_whole_second_iso_timestamps(self) -> None:
        # Place whole-second timestamp first so naive format inference would coerce
        # later fractional-second ISO timestamps to NaT and leak them into train.
        records = [
            ("r01", "2024-01-01T10:00:00+00:00"),
            ("r10", "2024-01-10T10:00:00.123456+00:00"),
            ("r03", "2024-01-03T10:00:00+00:00"),
            ("r09", "2024-01-09T10:00:00.654321+00:00"),
            ("r02", "2024-01-02T10:00:00+00:00Z"),
            ("r08", "2024-01-08T10:00:00.000001+00:00"),
            ("r05", "2024-01-05 10:00:00 UTC"),
            ("r04", "2024-01-04T10:00:00+00:00"),
            ("r07", "2024-01-07T10:00:00.500000+00:00"),
            ("r06", "2024-01-06T10:00:00+00:00"),
        ]
        df = pd.DataFrame(
            [
                {
                    "record_id": rid,
                    "repository": "org/repo-0",
                    "previous_commit_timestamp": ts,
                    "failure_type": "TYPE_A",
                }
                for rid, ts in records
            ]
        )

        res = split_dataset(
            df,
            SplitConfig(strategy="time", train_ratio=0.70, val_ratio=0.15, test_ratio=0.15),
            seed=42,
        )
        assert res.metadata["missing_timestamps_count"] == 0
        assert list(res.train["record_id"]) == ["r01", "r02", "r03", "r04", "r05", "r06", "r07"]
        assert list(res.val["record_id"]) == ["r08", "r09"]
        assert list(res.test["record_id"]) == ["r10"]

        train_max = pd.Timestamp(res.metadata["time_bounds"]["train"]["max"])
        val_min = pd.Timestamp(res.metadata["time_bounds"]["val"]["min"])
        val_max = pd.Timestamp(res.metadata["time_bounds"]["val"]["max"])
        test_min = pd.Timestamp(res.metadata["time_bounds"]["test"]["min"])
        assert train_max < val_min
        assert val_max < test_min
        verify_no_split_leakage(res.train, res.val, res.test, require_repo_disjoint=False)


class TestLeakageVerifierAndPersistence:
    def test_verify_no_split_leakage_catches_record_and_repo_overlap(self) -> None:
        train = pd.DataFrame([{"record_id": "1", "repository": "a/1"}])
        val = pd.DataFrame([{"record_id": "2", "repository": "a/2"}])
        test = pd.DataFrame([{"record_id": "3", "repository": "a/3"}])

        verify_no_split_leakage(train, val, test, require_repo_disjoint=True)

        # Record ID overlap
        bad_val = pd.DataFrame([{"record_id": "1", "repository": "a/2"}])
        with pytest.raises(LeakageError, match="record_id"):
            verify_no_split_leakage(train, bad_val, test, require_repo_disjoint=False)

        # Repository overlap
        shared_repo_test = pd.DataFrame([{"record_id": "3", "repository": "a/1"}])
        with pytest.raises(LeakageError, match="repository"):
            verify_no_split_leakage(train, val, shared_repo_test, require_repo_disjoint=True)

        # Allowed when require_repo_disjoint=False
        verify_no_split_leakage(train, val, shared_repo_test, require_repo_disjoint=False)

    def test_save_and_load_splits_atomic_round_trip(
        self, synthetic_prepared_df: pd.DataFrame, tmp_path
    ) -> None:
        out_dir = tmp_path / "splits"
        original = split_dataset(synthetic_prepared_df, SplitConfig(strategy="repo"), seed=42)
        paths = save_splits(original, out_dir)

        assert set(paths.keys()) == {"train", "val", "test", "metadata"}
        for p in paths.values():
            assert p.exists()

        # Ensure no leftover temp files remain
        assert sorted(p.name for p in out_dir.iterdir()) == [
            "split_metadata.json",
            "test.parquet",
            "train.parquet",
            "val.parquet",
        ]

        loaded = load_splits(out_dir)
        pd.testing.assert_frame_equal(original.train, loaded.train)
        pd.testing.assert_frame_equal(original.val, loaded.val)
        pd.testing.assert_frame_equal(original.test, loaded.test)
        assert loaded.metadata == original.metadata

    def test_load_splits_raises_when_missing(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            load_splits(tmp_path / "nonexistent")
