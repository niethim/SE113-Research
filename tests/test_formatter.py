"""Unit and adversarial tests for leak-free formatting and tagged patch serialization."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ci_pipeline.contracts import (
    ACT0_COLS,
    FORBIDDEN_INPUT_COLS,
    NO_CI_LOG_TOKEN,
    PATCH_COLUMNS,
    PATCH_TAGS,
    STAGE1_ALLOWED_COLS,
    STAGE2_ALLOWED_COLS,
    FormatConfig,
    LeakageError,
)
from ci_pipeline.data.formatter import (
    assert_no_forbidden_columns,
    extract_prioritized_ci_log,
    format_stage1_series,
    format_stage1_text,
    format_stage2_series,
    format_stage2_text,
    format_tagged_patches,
    parse_tagged_patches,
    select_stage1_inputs,
    select_stage2_inputs,
)


class TestLeakageFirewall:
    def test_assert_no_forbidden_columns_rejects_every_forbidden_col(self) -> None:
        for col in sorted(FORBIDDEN_INPUT_COLS):
            with pytest.raises(LeakageError, match=col):
                assert_no_forbidden_columns(["language", col], STAGE1_ALLOWED_COLS, "stage1")
            with pytest.raises(LeakageError, match=col):
                assert_no_forbidden_columns(["language", col], STAGE2_ALLOWED_COLS, "stage2")

    def test_assert_no_forbidden_columns_rejects_indexed_actions_runs(self) -> None:
        for col in ("actions_runs[1]", "actions_runs[2]"):
            with pytest.raises(LeakageError):
                assert_no_forbidden_columns(["language", col], STAGE2_ALLOWED_COLS, "stage2")

    def test_assert_no_forbidden_columns_blocks_act0_in_stage1_but_allows_in_stage2(self) -> None:
        for col in sorted(ACT0_COLS):
            with pytest.raises(LeakageError, match=col):
                assert_no_forbidden_columns(["language", col], STAGE1_ALLOWED_COLS, "stage1")
            # Stage 2 explicitly allows act0_* columns
            assert_no_forbidden_columns(["language", col], STAGE2_ALLOWED_COLS, "stage2")

    def test_select_stage_inputs_project_strictly(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        s1 = select_stage1_inputs(synthetic_prepared_df)
        s2 = select_stage2_inputs(synthetic_prepared_df)

        assert set(s1.columns) == STAGE1_ALLOWED_COLS
        assert set(s1.columns).isdisjoint(FORBIDDEN_INPUT_COLS)
        assert set(s1.columns).isdisjoint(ACT0_COLS)

        assert set(s2.columns) == STAGE2_ALLOWED_COLS
        assert set(s2.columns).isdisjoint(FORBIDDEN_INPUT_COLS)
        assert ACT0_COLS.issubset(set(s2.columns))

    def test_strict_leakage_mode_on_row_formatters(self) -> None:
        base_s1 = {
            "language": "python",
            "files_changed": 1,
            "lines_added": 2,
            "lines_deleted": 1,
            "changed_paths": "app.py",
            "previous_commit_message": "fix",
            "incoming_diff": "+a\n-b",
        }
        assert "[LANG] python" in format_stage1_text(base_s1, strict_leakage=True)

        with pytest.raises(LeakageError):
            format_stage1_text({**base_s1, "act0_stdout": "failed"}, strict_leakage=True)
        with pytest.raises(LeakageError):
            format_stage1_text({**base_s1, "bug_patch": "diff"}, strict_leakage=True)

        base_s2 = {
            **base_s1,
            "act0_present": True,
            "act0_failed": True,
            "act0_return_code": 1,
            "act0_stdout": "AssertionError",
            "act0_stderr": "",
            "act0_test_summary": "test_x FAILED",
        }
        assert "[CI_STATUS] FAILED" in format_stage2_text(base_s2, strict_leakage=True)
        with pytest.raises(LeakageError):
            format_stage2_text({**base_s2, "failure_type": "TYPE_A"}, strict_leakage=True)
        with pytest.raises(LeakageError):
            format_stage2_text({**base_s2, "commit_message": "future fix"}, strict_leakage=True)

    def test_sentinel_never_leaks_into_formatted_sequences(
        self, synthetic_prepared_df: pd.DataFrame
    ) -> None:
        df = synthetic_prepared_df.copy()
        for col in FORBIDDEN_INPUT_COLS:
            df[col] = f"LEAK_SENTINEL_T2_{col}"
        df["act0_stdout"] = "ACT0_SENTINEL_STDOUT error failed"
        df["act0_stderr"] = "ACT0_SENTINEL_STDERR timeout"
        df["act0_test_summary"] = "ACT0_SENTINEL_SUMMARY FAILED"

        s1_texts = format_stage1_series(df)
        s2_texts = format_stage2_series(df)

        assert len(s1_texts) == len(df)
        assert len(s2_texts) == len(df)

        for text in s1_texts:
            assert "LEAK_SENTINEL_T2" not in text
            assert "ACT0_SENTINEL" not in text

        for text in s2_texts:
            assert "LEAK_SENTINEL_T2" not in text
            assert "ACT0_SENTINEL_SUMMARY" in text

        # Even non-strict single-row call on full DataFrame row ignores forbidden & act0 keys
        full_row = df.iloc[0].to_dict()
        s1_single = format_stage1_text(full_row, strict_leakage=False)
        s2_single = format_stage2_text(full_row, strict_leakage=False)
        assert "LEAK_SENTINEL_T2" not in s1_single
        assert "ACT0_SENTINEL" not in s1_single
        assert "LEAK_SENTINEL_T2" not in s2_single


class TestPrioritizedCiLog:
    def test_returns_no_ci_log_when_absent_or_empty(self) -> None:
        assert (
            extract_prioritized_ci_log(False, "error line", "stderr", "summary")
            == NO_CI_LOG_TOKEN
        )
        assert extract_prioritized_ci_log(True, "", "", "") == NO_CI_LOG_TOKEN
        assert extract_prioritized_ci_log(True, "   \n\t ", "\x00", "") == NO_CI_LOG_TOKEN

    def test_prioritizes_summary_then_errors_then_tail(self) -> None:
        stdout = "\n".join(
            [
                "collecting items...",
                "running setup...",
                "Traceback (most recent call last):",
                "  File 'app.py', line 12, in run",
                "AssertionError: expected 1 got 2",
                "final tail info line",
            ]
        )
        out = extract_prioritized_ci_log(
            act0_present=True,
            act0_stdout=stdout,
            act0_stderr="exit code 1",
            act0_test_summary="FAILED tests/test_app.py::test_run",
            max_chars=400,
        )
        assert out.startswith("FAILED tests/test_app.py::test_run")
        assert "Traceback (most recent call last):" in out
        assert "AssertionError: expected 1 got 2" in out
        assert "exit code 1" in out
        assert "final tail info line" in out
        assert len(out) <= 400

    def test_strips_null_bytes_and_handles_surrogates_and_cap(self) -> None:
        dirty_stdout = "ok\x00line\nError: boom 🚀 \ud800 end\n" + ("noise line\n" * 200)
        out = extract_prioritized_ci_log(
            act0_present=True,
            act0_stdout=dirty_stdout,
            act0_stderr="",
            act0_test_summary="",
            max_chars=120,
        )
        assert "\x00" not in out
        assert "Error: boom 🚀" in out
        assert len(out) <= 120
        # Must be valid UTF-8
        out.encode("utf-8")

    def test_redos_and_giant_log_linear_time(self) -> None:
        cases = [
            "Error: " * 100_000,
            "--- a/" * 50_000,
            "@@ " * 50_000,
            (
                ("info building step\n" * 100_000)
                + "Traceback (most recent call last):\nAssertionError: tail failure\n"
            ),
        ]
        for payload in cases:
            start = time.perf_counter()
            out = extract_prioritized_ci_log(
                act0_present=True,
                act0_stdout=payload,
                act0_stderr="",
                act0_test_summary="",
                max_chars=1200,
            )
            elapsed = time.perf_counter() - start
            assert elapsed < 0.5, f"Log extraction too slow ({elapsed:.3f}s)"
            assert len(out) <= 1200
            assert out != NO_CI_LOG_TOKEN

        # Confirm tail failure survived the 100k noise lines
        tail_out = extract_prioritized_ci_log(
            act0_present=True,
            act0_stdout=cases[-1],
            act0_stderr="",
            act0_test_summary="",
            max_chars=1200,
        )
        assert "AssertionError: tail failure" in tail_out


class TestSequenceFormatting:
    def test_stage1_format_and_truncation(self) -> None:
        cfg = FormatConfig(max_paths=2, max_diff_chars_stage1=64)
        row = {
            "language": "Python",
            "files_changed": 5,
            "lines_added": 20,
            "lines_deleted": 3,
            "changed_paths": "a.py, b.py, c.py, d.py",
            "previous_commit_message": "refactor core",
            "incoming_diff": "x" * 200,
        }
        text = format_stage1_text(row, cfg=cfg, strict_leakage=True)
        assert text.startswith(
            "[LANG] python [STATS] files=5 +20 -3 [PATHS] a.py, b.py [MSG] refactor core [DIFF] "
        )
        diff_part = text.split("[DIFF] ", 1)[1]
        assert len(diff_part) == 64

    def test_stage2_ci_log_precedes_diff_and_status_variants(self) -> None:
        cfg = FormatConfig(max_ci_log_chars=200, max_diff_chars_stage2=100)
        base: dict[str, Any] = {
            "language": "python",
            "files_changed": 1,
            "lines_added": 10,
            "lines_deleted": 2,
            "changed_paths": "app.py",
            "previous_commit_message": "update calc",
            "incoming_diff": "+" + ("z" * 500),
            "act0_return_code": 1,
            "act0_stdout": "AssertionError: bad math",
            "act0_stderr": "",
            "act0_test_summary": "FAILED test_calc",
        }

        failed_text = format_stage2_text(
            {**base, "act0_present": True, "act0_failed": True}, cfg=cfg, strict_leakage=True
        )
        assert "[CI_STATUS] FAILED [CI_LOG] " in failed_text
        assert failed_text.index("[CI_LOG]") < failed_text.index("[DIFF]")
        assert "AssertionError: bad math" in failed_text.split("[DIFF]")[0]
        assert len(failed_text.split("[DIFF] ", 1)[1]) == 100

        pass_text = format_stage2_text(
            {
                **base,
                "act0_present": True,
                "act0_failed": False,
                "act0_stdout": "10 passed",
                "act0_test_summary": "",
            },
            cfg=cfg,
            strict_leakage=True,
        )
        assert "[CI_STATUS] PASS [CI_LOG] 10 passed" in pass_text

        missing_text = format_stage2_text(
            {**base, "act0_present": False, "act0_failed": False}, cfg=cfg, strict_leakage=True
        )
        assert f"[CI_STATUS] MISSING [CI_LOG] {NO_CI_LOG_TOKEN}" in missing_text

    def test_handles_nan_none_and_empty_dataframe(self) -> None:
        row = {
            "language": np.nan,
            "files_changed": None,
            "lines_added": np.nan,
            "lines_deleted": None,
            "changed_paths": None,
            "previous_commit_message": np.nan,
            "incoming_diff": None,
            "act0_present": None,
            "act0_failed": None,
            "act0_stdout": np.nan,
            "act0_stderr": None,
            "act0_test_summary": None,
        }
        s1 = format_stage1_text(row)
        s2 = format_stage2_text(row)
        assert "[LANG] unknown [STATS] files=0 +0 -0" in s1
        assert f"[CI_STATUS] MISSING [CI_LOG] {NO_CI_LOG_TOKEN}" in s2

        empty_df = pd.DataFrame(columns=list(STAGE2_ALLOWED_COLS))
        assert format_stage1_series(empty_df) == []
        assert format_stage2_series(empty_df) == []

    def test_giant_commit_message_is_capped_preserving_ci_log_and_diff(self) -> None:
        giant_msg = "M" * 50_000
        diff_body = "diff --git a/app.py b/app.py\n-return 0\n+return 1"
        s1_row = {
            "language": "python",
            "files_changed": 1,
            "lines_added": 1,
            "lines_deleted": 1,
            "changed_paths": "app.py",
            "previous_commit_message": giant_msg,
            "incoming_diff": diff_body,
        }
        s2_row = {
            **s1_row,
            "act0_present": True,
            "act0_failed": True,
            "act0_return_code": 1,
            "act0_stdout": "AssertionError: critical failure",
            "act0_stderr": "",
            "act0_test_summary": "FAILED tests/test_app.py::test_calc",
        }

        default_cfg = FormatConfig()
        s1_text = format_stage1_text(s1_row, cfg=default_cfg, strict_leakage=True)
        s1_msg = s1_text.split("[MSG] ", 1)[1].split(" [DIFF] ", 1)[0]
        assert len(s1_msg) == default_cfg.max_msg_chars == 512
        assert s1_text.endswith(f"[DIFF] {diff_body}")

        s2_text = format_stage2_text(s2_row, cfg=default_cfg, strict_leakage=True)
        s2_msg = s2_text.split("[MSG] ", 1)[1].split(" [CI_STATUS] ", 1)[0]
        assert len(s2_msg) == default_cfg.max_msg_chars == 512
        assert "[CI_STATUS] FAILED [CI_LOG] " in s2_text
        assert "FAILED tests/test_app.py::test_calc" in s2_text
        assert "AssertionError: critical failure" in s2_text
        assert s2_text.endswith(f"[DIFF] {diff_body}")

        custom_cfg = FormatConfig(max_msg_chars=64)
        s1_custom = format_stage1_text(s1_row, cfg=custom_cfg, strict_leakage=True)
        s2_custom = format_stage2_text(s2_row, cfg=custom_cfg, strict_leakage=True)
        assert len(s1_custom.split("[MSG] ", 1)[1].split(" [DIFF] ", 1)[0]) == 64
        assert len(s2_custom.split("[MSG] ", 1)[1].split(" [CI_STATUS] ", 1)[0]) == 64


class TestTaggedPatches:
    def test_round_trip_empty_single_and_all_five(self) -> None:
        # 1. All empty
        empty_formatted = format_tagged_patches({})
        assert empty_formatted == ""
        assert parse_tagged_patches(empty_formatted) == {c: "" for c in PATCH_COLUMNS}

        # 2. Single category
        single = {"workflow_patch": "diff --git a/.github/ci.yml b/.github/ci.yml\n-py38\n+py312\n"}
        text_single = format_tagged_patches(single)
        assert text_single.startswith("[WORKFLOW_PATCH]\n")
        assert parse_tagged_patches(text_single) == {
            c: single.get(c, "").strip() for c in PATCH_COLUMNS
        }

        # 3. All 5 categories passed in reverse order -> serialized in canonical order
        all_five = {
            "non_code_patch": "diff --git a/README.md b/README.md\n-old\n+new",
            "workflow_patch": "diff --git a/ci.yml b/ci.yml\n-a\n+b",
            "dependency_patch": "diff --git a/pyproject.toml b/pyproject.toml\n-1\n+2",
            "test_patch": "diff --git a/test_a.py b/test_a.py\n-assert False\n+assert True",
            "bug_patch": "diff --git a/a.py b/a.py\n-return 0\n+return 1",
        }
        serialized = format_tagged_patches(all_five)
        positions = [serialized.index(PATCH_TAGS[c]) for c in PATCH_COLUMNS]
        assert positions == sorted(positions)
        assert parse_tagged_patches(serialized) == {
            c: all_five[c].strip() for c in PATCH_COLUMNS
        }

    def test_literal_tag_inside_unified_diff_does_not_split_section(self) -> None:
        patches = {
            "bug_patch": (
                "diff --git a/formatter.py b/formatter.py\n"
                "--- a/formatter.py\n"
                "+++ b/formatter.py\n"
                "@@ -1,3 +1,3 @@\n"
                " [TEST_PATCH]\n"
                "-[WORKFLOW_PATCH]\n"
                "+[NON_CODE_PATCH]"
            ),
            "test_patch": "diff --git a/t.py b/t.py\n+assert True",
        }
        serialized = format_tagged_patches(patches)
        parsed = parse_tagged_patches(serialized)
        assert parsed["bug_patch"] == patches["bug_patch"].strip()
        assert parsed["test_patch"] == patches["test_patch"].strip()
        assert parsed["workflow_patch"] == ""
        assert parsed["non_code_patch"] == ""

    def test_parse_tagged_patches_linear_time_on_huge_input(self) -> None:
        giant = "[BUG_PATCH]\n" + ("+line\n" * 100_000) + "[TEST_PATCH]\n+assert 1 == 1\n"
        start = time.perf_counter()
        parsed = parse_tagged_patches(giant)
        elapsed = time.perf_counter() - start
        assert elapsed < 0.5
        assert parsed["test_patch"] == "+assert 1 == 1"
        assert parsed["bug_patch"].startswith("+line")
