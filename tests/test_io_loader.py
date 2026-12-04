"""Tier 1 unit & edge-case tests for ci_pipeline.io.loader."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ci_pipeline.contracts import (
    FORBIDDEN_INPUT_COLS,
    PREPARED_SCHEMA_COLUMNS,
    IngestConfig,
    PipelineConfig,
)
from ci_pipeline.io.loader import (
    build_tagged_patch_from_row,
    extract_act0_fields,
    load_raw_table,
    normalize_timestamp,
    normalize_to_prepared_df,
    parse_nested_cell,
    save_parquet,
)


class TestNormalizeTimestamp:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("2022-11-09T10:03:44+00:00Z", "2022-11-09T10:03:44+00:00"),
            ("2026-11-04T02:02:15.386248+00:00Z", "2026-11-04T02:02:15.386248+00:00"),
            ("2024-01-01T10:00:00Z", "2024-01-01T10:00:00+00:00"),
            ("2024-01-01T10:00:00+00:00", "2024-01-01T10:00:00+00:00"),
            ("2024-01-01T12:00:00+02:00", "2024-01-01T10:00:00+00:00"),
            (
                datetime(2024, 5, 1, 8, 30, 0, tzinfo=UTC),
                "2024-05-01T08:30:00+00:00",
            ),
            (pd.Timestamp("2024-05-01T08:30:00Z"), "2024-05-01T08:30:00+00:00"),
        ],
    )
    def test_valid_timestamps(self, raw: object, expected: str) -> None:
        assert normalize_timestamp(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [None, "", "   ", "nan", "NaN", "None", "null", "NaT", float("nan"), pd.NA, pd.NaT],
    )
    def test_empty_or_null_returns_none(self, raw: object) -> None:
        assert normalize_timestamp(raw) is None

    def test_malformed_timestamp_returns_none(self) -> None:
        assert normalize_timestamp("not-a-timestamp") is None


class TestParseNestedCell:
    def test_passthrough_python_containers_and_ndarray(self) -> None:
        obj = [[{"failed": False}], None, []]
        assert parse_nested_cell(obj) == obj

        arr = np.array([np.array([{"failed": True}], dtype=object), None], dtype=object)
        parsed = parse_nested_cell(arr)
        assert parsed == [[{"failed": True}], None]

    def test_parses_json_and_python_repr_strings(self) -> None:
        json_str = json.dumps([[{"failed": False, "return_code": 0}], None, []])
        assert parse_nested_cell(json_str) == [[{"failed": False, "return_code": 0}], None, []]

        py_repr = "[{'failed': True, 'return_code': 1, 'tests': None}]"
        assert parse_nested_cell(py_repr) == [{"failed": True, "return_code": 1, "tests": None}]

    @pytest.mark.parametrize("raw", [None, float("nan"), "", "   ", "null", "None", "nan"])
    def test_null_like_returns_none(self, raw: object) -> None:
        assert parse_nested_cell(raw) is None

    def test_rejects_oversized_payload(self) -> None:
        huge = "[" + '"a",' * 500 + '"b"]'
        with pytest.raises(ValueError, match="max_bytes"):
            parse_nested_cell(huge, max_bytes=128)

    def test_rejects_excessive_nesting_depth_string_and_object(self) -> None:
        deep_str = "[" * 100 + "1" + "]" * 100
        with pytest.raises(ValueError, match="depth"):
            parse_nested_cell(deep_str, max_depth=32)

        deep_obj: list[object] = [1]
        for _ in range(80):
            deep_obj = [deep_obj]
        with pytest.raises(ValueError, match="depth"):
            parse_nested_cell(deep_obj, max_depth=32)

    def test_rejects_malformed_and_code_execution_payloads(self) -> None:
        with pytest.raises(ValueError):
            parse_nested_cell("[{'failed': True")
        with pytest.raises(ValueError):
            parse_nested_cell("__import__('os').system('echo pwned')")


class TestExtractAct0Fields:
    @pytest.mark.parametrize("raw", [None, [], [[]], [None, [{"failed": True}]], "[]"])
    def test_empty_slot0_returns_defaults(self, raw: object) -> None:
        res = extract_act0_fields(raw)
        assert res == {
            "act0_present": False,
            "act0_failed": False,
            "act0_return_code": None,
            "act0_stdout": "",
            "act0_stderr": "",
            "act0_test_summary": "",
        }

    def test_never_reads_slot1_or_slot2_leakage_isolation(self) -> None:
        actions_runs = [
            [],
            [
                {
                    "failed": True,
                    "return_code": 99,
                    "stdout": "SLOT1_SECRET_LEAK",
                    "stderr": "SLOT1_STDERR_LEAK",
                    "tests": [
                        {
                            "classname": "tests.leak",
                            "name": "test_slot1",
                            "results": [{"result": "Failure", "message": "SLOT1_MSG_LEAK"}],
                        }
                    ],
                }
            ],
            [
                {
                    "failed": True,
                    "return_code": 88,
                    "stdout": "SLOT2_SECRET_LEAK",
                    "stderr": "SLOT2_STDERR_LEAK",
                    "tests": [],
                }
            ],
        ]
        res = extract_act0_fields(actions_runs)
        assert res["act0_present"] is False
        assert res["act0_failed"] is False
        assert res["act0_return_code"] is None
        for val in (res["act0_stdout"], res["act0_stderr"], res["act0_test_summary"]):
            assert "SLOT1" not in val
            assert "SLOT2" not in val

    def test_multi_run_slot0_aggregates_and_summarizes_failing_tests(self) -> None:
        actions_runs = [
            [
                {
                    "failed": False,
                    "return_code": 0,
                    "stdout": "run 1 ok",
                    "stderr": "",
                    "tests": [
                        {
                            "classname": "tests.test_ok",
                            "name": "test_pass",
                            "results": [{"result": "Passed", "message": "", "type": ""}],
                        }
                    ],
                },
                {
                    "failed": True,
                    "return_code": 2,
                    "stdout": "run 2 failed traceback",
                    "stderr": "container timeout",
                    "tests": [
                        {
                            "classname": "tests.test_bug",
                            "name": "test_broken",
                            "results": [
                                {
                                    "result": "Failure",
                                    "type": "AssertionError",
                                    "message": "assert 1 == 2",
                                }
                            ],
                        },
                        {
                            "classname": "tests.test_bug",
                            "name": "test_skipped",
                            "results": [{"result": "Skipped", "message": "xfail"}],
                        },
                    ],
                },
            ],
            [{"failed": False, "return_code": 0, "stdout": "SLOT1_IGNORED"}],
            [{"failed": False, "return_code": 0, "stdout": "SLOT2_IGNORED"}],
        ]
        res = extract_act0_fields(actions_runs)
        assert res["act0_present"] is True
        assert res["act0_failed"] is True
        assert res["act0_return_code"] == 2
        assert "run 1 ok" in res["act0_stdout"]
        assert "run 2 failed traceback" in res["act0_stdout"]
        assert "SLOT1_IGNORED" not in res["act0_stdout"]
        assert "container timeout" in res["act0_stderr"]
        assert "tests.test_bug.test_broken" in res["act0_test_summary"]
        assert "assert 1 == 2" in res["act0_test_summary"]
        assert "test_pass" not in res["act0_test_summary"]
        assert "test_skipped" not in res["act0_test_summary"]

    def test_bounds_stdout_and_stderr_and_sanitizes_dirty_chars(self) -> None:
        cfg = IngestConfig(max_stdout_chars=300, max_stderr_chars=256)
        actions_runs = [
            [
                {
                    "failed": True,
                    "return_code": 1,
                    "stdout": "HEADER\x00\ud800" + "A" * 5000 + "FINAL_ERROR_LINE",
                    "stderr": "ERR\x00" + "B" * 3000 + "END_ERR",
                    "tests": [],
                }
            ]
        ]
        res = extract_act0_fields(actions_runs, ingest_cfg=cfg)
        assert len(res["act0_stdout"]) <= 300
        assert len(res["act0_stderr"]) <= 256
        assert "\x00" not in res["act0_stdout"]
        assert "FINAL_ERROR_LINE" in res["act0_stdout"]
        assert "END_ERR" in res["act0_stderr"]
        # Valid UTF-8 round-trip
        res["act0_stdout"].encode("utf-8", errors="strict")
        res["act0_stderr"].encode("utf-8", errors="strict")

    def test_malformed_string_falls_back_cleanly(self) -> None:
        res = extract_act0_fields("[truncated json")
        assert res["act0_present"] is False
        assert res["act0_failed"] is False


class TestBuildTaggedPatch:
    def test_empty_and_nan_patches(self) -> None:
        row = {
            "bug_patch": None,
            "test_patch": float("nan"),
            "dependency_patch": "   ",
            "workflow_patch": "",
            "non_code_patch": None,
        }
        assert build_tagged_patch_from_row(row) == ""

    def test_canonical_tag_ordering(self) -> None:
        row = {
            "non_code_patch": "diff readme",
            "bug_patch": "diff bug\n",
            "workflow_patch": "diff ci.yml",
            "test_patch": "",
            "dependency_patch": "diff pyproject.toml",
        }
        tagged = build_tagged_patch_from_row(row)
        expected = (
            "[BUG_PATCH]\ndiff bug\n"
            "[DEPENDENCY_PATCH]\ndiff pyproject.toml\n"
            "[WORKFLOW_PATCH]\ndiff ci.yml\n"
            "[NON_CODE_PATCH]\ndiff readme"
        )
        assert tagged == expected


class TestLoadAndNormalize:
    def test_real_sample_jsonl_and_pretty_json_load_identically(
        self, sample_json_pair: tuple[Path, Path]
    ) -> None:
        jsonl_path, pretty_path = sample_json_pair
        df_jsonl = load_raw_table(jsonl_path)
        df_pretty = load_raw_table(pretty_path)
        assert len(df_jsonl) == 20
        assert len(df_pretty) == 20

        prep_jsonl = normalize_to_prepared_df(df_jsonl)
        prep_pretty = normalize_to_prepared_df(df_pretty)

        assert list(prep_jsonl.columns) == list(PREPARED_SCHEMA_COLUMNS)
        assert prep_jsonl["record_id"].nunique() == 20
        assert bool(prep_jsonl.loc[0, "act0_present"]) is False
        assert all(bool(x) for x in prep_jsonl.loc[1:, "act0_present"])
        assert all(
            not str(ts).endswith("Z")
            for ts in prep_jsonl["previous_commit_timestamp"].dropna()
        )
        # Ensure forbidden T2 raw-only columns are dropped
        for forbidden in (
            "commit_hash",
            "commit_message",
            "actions_runs",
            "issues",
            "change_type",
            "strategy",
        ):
            assert forbidden not in prep_jsonl.columns
        assert set(prep_jsonl.columns).isdisjoint(
            FORBIDDEN_INPUT_COLS
            - {
                "failure_type",
                "filter_status",
                "bug_patch",
                "test_patch",
                "dependency_patch",
                "workflow_patch",
                "non_code_patch",
                "target_tagged_patch",
            }
        )
        pd.testing.assert_frame_equal(prep_jsonl, prep_pretty)

    def test_csv_and_parquet_round_trip_parity_with_json(
        self, tmp_path: Path, sample_json_pair: tuple[Path, Path]
    ) -> None:
        jsonl_path, _ = sample_json_pair
        raw = load_raw_table(jsonl_path).head(5).copy()
        expected = normalize_to_prepared_df(raw)

        # CSV with JSON-stringified actions_runs
        csv_json_path = tmp_path / "sample_json_cell.csv"
        raw_csv_json = raw.copy()
        raw_csv_json["actions_runs"] = raw_csv_json["actions_runs"].apply(json.dumps)
        raw_csv_json.to_csv(csv_json_path, index=False)
        from_csv_json = normalize_to_prepared_df(load_raw_table(csv_json_path))

        # CSV with Python repr actions_runs
        csv_repr_path = tmp_path / "sample_repr_cell.csv"
        raw_csv_repr = raw.copy()
        raw_csv_repr["actions_runs"] = raw_csv_repr["actions_runs"].apply(repr)
        raw_csv_repr.to_csv(csv_repr_path, index=False)
        from_csv_repr = normalize_to_prepared_df(load_raw_table(csv_repr_path))

        # Parquet round-trip of prepared output
        pq_path = tmp_path / "nested" / "prepared.parquet"
        saved_path = save_parquet(expected, pq_path)
        assert saved_path == pq_path
        assert list(pq_path.parent.glob("*.tmp")) == []
        from_pq = normalize_to_prepared_df(load_raw_table(pq_path))

        pd.testing.assert_frame_equal(expected, from_csv_json)
        pd.testing.assert_frame_equal(expected, from_csv_repr)
        pd.testing.assert_frame_equal(expected, from_pq)

    def test_directory_loading_sorts_deterministically(self, tmp_path: Path) -> None:
        d = tmp_path / "shards"
        d.mkdir()
        (d / "b.jsonl").write_text(
            json.dumps(
                {
                    "repository": "org/b",
                    "previous_commit_hash": "b" * 40,
                    "failure_type": "TYPE_A",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (d / "a.jsonl").write_text(
            json.dumps(
                {
                    "repository": "org/a",
                    "previous_commit_hash": "a" * 40,
                    "failure_type": "PASS",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        df = load_raw_table(d)
        assert list(df["repository"]) == ["org/a", "org/b"]

    def test_load_raw_table_errors_loudly(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_raw_table(tmp_path / "missing.parquet")

        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("hello", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported"):
            load_raw_table(bad_ext)

        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()
        with pytest.raises(ValueError, match="No supported"):
            load_raw_table(empty_dir)

        empty_json = tmp_path / "empty.json"
        empty_json.write_text("   ", encoding="utf-8")
        with pytest.raises(ValueError):
            load_raw_table(empty_json)

    def test_normalize_idempotent_on_synthetic_prepared_df(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        once = normalize_to_prepared_df(synthetic_prepared_df)
        twice = normalize_to_prepared_df(once)
        pd.testing.assert_frame_equal(once, twice)
        assert once["files_changed"].dtype == np.int32
        assert once["lines_added"].dtype == np.int32
        assert once["lines_deleted"].dtype == np.int32
        assert once["act0_present"].dtype == np.bool_
        assert once["act0_failed"].dtype == np.bool_

    def test_normalize_deduplicates_aliases_and_validates_required_cols(self) -> None:
        with pytest.raises(ValueError, match="Missing required columns"):
            normalize_to_prepared_df(pd.DataFrame([{"repository": "org/r"}]))

        raw = pd.DataFrame(
            [
                {
                    "repository": "org/r",
                    "previous_commit_hash": "1" * 40,
                    "commit_hash": "2" * 40,
                    "failure_type": "TYPE_A: Semantic Bug",
                    "incoming_diff": "diff --git a/a.py b/a.py\n+1\n",
                },
                {
                    "repository": "org/r",
                    "previous_commit_hash": "1" * 40,
                    "commit_hash": "2" * 40,
                    "failure_type": "TYPE_A: Semantic Bug",
                    "incoming_diff": "diff --git a/a.py b/a.py\n+1\n",
                },
                {
                    "repository": "org/r",
                    "previous_commit_hash": "3" * 40,
                    "commit_hash": "4" * 40,
                    "failure_type": "Flaky / Infra",
                    "language": math.nan,
                },
            ]
        )
        prepared = normalize_to_prepared_df(raw, config=PipelineConfig())
        assert len(prepared) == 2
        assert list(prepared["failure_type"]) == ["TYPE_A", "TYPE_D"]
        assert list(prepared["incoming_diff_status"]) == ["precomputed", "skipped"]
        assert prepared.loc[1, "language"] == "unknown"

    def test_normalize_rejects_unknown_failure_type(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "repository": "org/r",
                    "previous_commit_hash": "1" * 40,
                    "failure_type": "TOTALLY_UNKNOWN",
                }
            ]
        )
        with pytest.raises(ValueError, match="Unknown failure_type"):
            normalize_to_prepared_df(raw)

    def test_single_json_object_and_empty_csv_and_bytes_cell(self, tmp_path: Path) -> None:
        single_json = tmp_path / "single.json"
        single_json.write_text(
            json.dumps(
                {
                    "repository": "org/solo",
                    "previous_commit_hash": "c" * 40,
                    "failure_type": "PASS",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        df = load_raw_table(single_json)
        assert len(df) == 1
        assert df.loc[0, "repository"] == "org/solo"

        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            load_raw_table(empty_csv)

        assert parse_nested_cell(b'[{"failed": false}]') == [{"failed": False}]
        with pytest.raises(ValueError, match="max_bytes"):
            parse_nested_cell(b"x" * 200, max_bytes=64)

