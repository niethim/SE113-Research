"""Leak-free sequence formatters, CI log prioritization, and tagged patch serialization."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from ci_pipeline.contracts import (
    ACT0_COLS,
    FORBIDDEN_INPUT_COLS,
    NO_CI_LOG_TOKEN,
    PATCH_COLUMNS,
    PATCH_TAGS,
    STAGE1_ALLOWED_COLS,
    STAGE2_ALLOWED_COLS,
    TAG_TO_PATCH_COLUMN,
    FormatConfig,
    LeakageError,
)

_STAGE1_COL_ORDER: tuple[str, ...] = (
    "language",
    "previous_commit_message",
    "incoming_diff",
    "files_changed",
    "lines_added",
    "lines_deleted",
    "changed_paths",
)

_ACT0_COL_ORDER: tuple[str, ...] = (
    "act0_present",
    "act0_failed",
    "act0_return_code",
    "act0_stdout",
    "act0_stderr",
    "act0_test_summary",
)

_STAGE2_COL_ORDER: tuple[str, ...] = _STAGE1_COL_ORDER + _ACT0_COL_ORDER

_ERROR_KEYWORDS: tuple[str, ...] = (
    "error",
    "failed",
    "exception",
    "traceback",
    "assert",
    "timeout",
    "e   ",
    "exit code",
    "fatal",
    "panic",
)


def _is_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    try:
        res = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(res, bool) or not hasattr(res, "__len__"):
        return bool(res)
    return False


def _sanitize_text(text: str) -> str:
    cleaned = text.replace("\x00", "")
    # Replace lone UTF-16 surrogates so tokenizers and JSON/Parquet encoders never crash.
    return cleaned.encode("utf-8", errors="replace").decode("utf-8")


def _safe_str(value: Any, default: str = "") -> str:
    if _is_null(value):
        return default
    return _sanitize_text(str(value))


def _safe_int(value: Any, default: int = 0) -> int:
    if _is_null(value):
        return default
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_bool(value: Any, default: bool = False) -> bool:
    if _is_null(value):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no", ""}:
            return False
    return bool(value)


def _format_paths(raw_paths: Any, max_paths: int) -> str:
    if _is_null(raw_paths):
        return ""
    if isinstance(raw_paths, (list, tuple)):
        parts = [_safe_str(p).strip() for p in raw_paths]
    else:
        parts = [p.strip() for p in _safe_str(raw_paths).split(",")]
    clean = [p for p in parts if p][:max_paths]
    return ", ".join(clean)


def assert_no_forbidden_columns(
    columns: Iterable[str],
    allowed: frozenset[str],
    stage_name: str,
) -> None:
    """Raise LeakageError if any forbidden T2 column or disallowed CI column is present."""
    cols = {str(c) for c in columns}
    forbidden = sorted(
        c for c in cols if c in FORBIDDEN_INPUT_COLS or c.startswith("actions_runs[")
    )
    if forbidden:
        raise LeakageError(
            f"Leakage firewall blocked forbidden columns in {stage_name}: {forbidden}"
        )

    disallowed_act0 = sorted((cols & ACT0_COLS) - allowed)
    if disallowed_act0:
        raise LeakageError(
            f"Leakage firewall blocked premature CI columns in {stage_name}: {disallowed_act0}"
        )


def select_stage1_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Project a DataFrame strictly onto STAGE1_ALLOWED_COLS."""
    cols = [c for c in _STAGE1_COL_ORDER if c in df.columns]
    projected = df.loc[:, cols].copy()
    assert_no_forbidden_columns(projected.columns, STAGE1_ALLOWED_COLS, "stage1")
    return projected


def select_stage2_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Project a DataFrame strictly onto STAGE2_ALLOWED_COLS."""
    cols = [c for c in _STAGE2_COL_ORDER if c in df.columns]
    projected = df.loc[:, cols].copy()
    assert_no_forbidden_columns(projected.columns, STAGE2_ALLOWED_COLS, "stage2")
    return projected


def _line_has_error_keyword(line: str) -> bool:
    low = line.lower()
    return any(kw in low for kw in _ERROR_KEYWORDS)


def _collect_error_tail_lines(
    raw_lines: list[str],
    max_line_chars: int,
    max_keep: int,
) -> list[str]:
    buf: deque[str] = deque(maxlen=max_keep)
    for raw in raw_lines:
        stripped = raw.strip()
        if not stripped:
            continue
        bounded = stripped[:max_line_chars] if len(stripped) > max_line_chars else stripped
        if _line_has_error_keyword(bounded):
            buf.append(bounded)
    return list(buf)


def extract_prioritized_ci_log(
    act0_present: bool,
    act0_stdout: str,
    act0_stderr: str,
    act0_test_summary: str,
    max_chars: int = 1200,
) -> str:
    """Extract a bounded, error-prioritized CI log snippet in linear time (ReDoS-safe)."""
    if not _safe_bool(act0_present, default=False):
        return NO_CI_LOG_TOKEN

    summary = _safe_str(act0_test_summary).strip()
    stdout = _safe_str(act0_stdout).strip()
    stderr = _safe_str(act0_stderr).strip()

    if not summary and not stdout and not stderr:
        return NO_CI_LOG_TOKEN

    if max_chars <= 0:
        return ""

    chosen: list[str] = []
    seen: set[str] = set()
    used_chars = 0

    def _try_append(line: str) -> bool:
        nonlocal used_chars
        if not line or line in seen:
            return False
        sep = 1 if chosen else 0
        remaining = max_chars - used_chars - sep
        if remaining <= 0:
            return False
        piece = line[:remaining] if len(line) > remaining else line
        chosen.append(piece)
        seen.add(line)
        used_chars += sep + len(piece)
        return True

    # Priority 1: Failing test summary lines
    if summary:
        for raw in summary.splitlines():
            stripped = raw.strip()
            if not stripped:
                continue
            _try_append(stripped)
            if used_chars >= max_chars:
                return "\n".join(chosen)[:max_chars]

    stdout_lines = stdout.splitlines() if stdout else []
    stderr_lines = stderr.splitlines() if stderr else []
    max_keep = max(64, max_chars // 4)

    # Priority 2: Error / traceback lines from stdout & stderr (preferring recent tail on huge logs)
    stdout_errors = _collect_error_tail_lines(stdout_lines, max_chars, max_keep)
    stderr_errors = _collect_error_tail_lines(stderr_lines, max_chars, max_keep)
    error_candidates = stdout_errors + stderr_errors

    if error_candidates and used_chars < max_chars:
        # Select tail-most error lines that fit within remaining budget while preserving order
        budget = max_chars - used_chars
        selected_rev: list[str] = []
        acc = 0
        for line in reversed(error_candidates):
            if line in seen:
                continue
            cost = len(line) + (1 if (chosen or selected_rev) else 0)
            if acc + cost > budget and selected_rev:
                break
            selected_rev.append(line)
            acc += cost
            if acc >= budget:
                break
        for line in reversed(selected_rev):
            _try_append(line)
            if used_chars >= max_chars:
                return "\n".join(chosen)[:max_chars]

    # Priority 3: Tail lines from stdout / stderr to fill remaining budget
    if used_chars < max_chars:
        all_tail_source = stdout_lines + stderr_lines
        budget = max_chars - used_chars
        tail_rev: list[str] = []
        tail_seen: set[str] = set()
        acc = 0
        for raw in reversed(all_tail_source):
            stripped = raw.strip()
            if not stripped:
                continue
            bounded = stripped[:max_chars] if len(stripped) > max_chars else stripped
            if bounded in seen or bounded in tail_seen:
                continue
            cost = len(bounded) + (1 if (chosen or tail_rev) else 0)
            if acc + cost > budget and tail_rev:
                break
            tail_rev.append(bounded)
            tail_seen.add(bounded)
            acc += cost
            if acc >= budget:
                break
        for line in reversed(tail_rev):
            _try_append(line)
            if used_chars >= max_chars:
                break

    result = "\n".join(chosen).strip()
    if not result:
        return NO_CI_LOG_TOKEN
    return result[:max_chars]


def format_stage1_text(
    row: Mapping[str, Any],
    cfg: FormatConfig | None = None,
    strict_leakage: bool = False,
) -> str:
    """Format a Stage 1 input sequence reading strictly from STAGE1_ALLOWED_COLS."""
    if strict_leakage:
        assert_no_forbidden_columns(row.keys(), STAGE1_ALLOWED_COLS, "stage1")

    config = cfg or FormatConfig()
    language = _safe_str(row.get("language"), default="unknown").strip().lower() or "unknown"
    files_changed = _safe_int(row.get("files_changed"), default=0)
    lines_added = _safe_int(row.get("lines_added"), default=0)
    lines_deleted = _safe_int(row.get("lines_deleted"), default=0)
    paths = _format_paths(row.get("changed_paths"), config.max_paths)
    msg = _safe_str(row.get("previous_commit_message")).strip()[: config.max_msg_chars]
    diff = _safe_str(row.get("incoming_diff"))[: config.max_diff_chars_stage1]

    return (
        f"[LANG] {language} "
        f"[STATS] files={files_changed} +{lines_added} -{lines_deleted} "
        f"[PATHS] {paths} "
        f"[MSG] {msg} "
        f"[DIFF] {diff}"
    )


def format_stage2_text(
    row: Mapping[str, Any],
    cfg: FormatConfig | None = None,
    strict_leakage: bool = False,
) -> str:
    """Format a Stage 2 sequence placing [CI_STATUS] and [CI_LOG] before [DIFF]."""
    if strict_leakage:
        assert_no_forbidden_columns(row.keys(), STAGE2_ALLOWED_COLS, "stage2")

    config = cfg or FormatConfig()
    language = _safe_str(row.get("language"), default="unknown").strip().lower() or "unknown"
    files_changed = _safe_int(row.get("files_changed"), default=0)
    lines_added = _safe_int(row.get("lines_added"), default=0)
    lines_deleted = _safe_int(row.get("lines_deleted"), default=0)
    paths = _format_paths(row.get("changed_paths"), config.max_paths)
    msg = _safe_str(row.get("previous_commit_message")).strip()[: config.max_msg_chars]

    act0_present = _safe_bool(row.get("act0_present"), default=False)
    act0_failed = _safe_bool(row.get("act0_failed"), default=False)
    if act0_failed:
        ci_status = "FAILED"
    elif act0_present:
        ci_status = "PASS"
    else:
        ci_status = "MISSING"

    rc_raw = row.get("act0_return_code")
    rc_str = "none" if _is_null(rc_raw) else str(_safe_int(rc_raw))
    summary_text = _safe_str(row.get("act0_test_summary")).strip()
    fail_test_count = (
        len([ln for ln in summary_text.splitlines() if ln.strip()]) if summary_text else 0
    )
    ci_status_full = f"{ci_status} rc={rc_str} fail_tests={fail_test_count}"

    ci_log = extract_prioritized_ci_log(
        act0_present=act0_present,
        act0_stdout=_safe_str(row.get("act0_stdout")),
        act0_stderr=_safe_str(row.get("act0_stderr")),
        act0_test_summary=summary_text,
        max_chars=config.max_ci_log_chars,
    )
    diff = _safe_str(row.get("incoming_diff"))[: config.max_diff_chars_stage2]

    return (
        f"[LANG] {language} "
        f"[STATS] files={files_changed} +{lines_added} -{lines_deleted} "
        f"[PATHS] {paths} "
        f"[MSG] {msg} "
        f"[CI_STATUS] {ci_status_full} "
        f"[CI_LOG] {ci_log} "
        f"[DIFF] {diff}"
    )


def format_stage1_series(
    df: pd.DataFrame,
    cfg: FormatConfig | None = None,
) -> list[str]:
    """Project DataFrame through Stage 1 leakage firewall and format all rows."""
    if df.empty:
        return []
    safe_df = select_stage1_inputs(df)
    return [
        format_stage1_text(row, cfg=cfg, strict_leakage=True)
        for row in safe_df.to_dict(orient="records")
    ]


def format_stage2_series(
    df: pd.DataFrame,
    cfg: FormatConfig | None = None,
) -> list[str]:
    """Project DataFrame through Stage 2 leakage firewall and format all rows."""
    if df.empty:
        return []
    safe_df = select_stage2_inputs(df)
    return [
        format_stage2_text(row, cfg=cfg, strict_leakage=True)
        for row in safe_df.to_dict(orient="records")
    ]


def format_tagged_patches(patches: Mapping[str, Any]) -> str:
    """Serialize non-empty patch categories in canonical tag order."""
    parts: list[str] = []
    for col in PATCH_COLUMNS:
        content = _safe_str(patches.get(col, "")).strip()
        if content:
            parts.append(f"{PATCH_TAGS[col]}\n{content}")
    return "\n".join(parts)


def parse_tagged_patches(text: str) -> dict[str, str]:
    """Parse tagged patch text back into a canonical 5-key dict in linear time."""
    buckets: dict[str, list[str]] = {col: [] for col in PATCH_COLUMNS}
    cleaned = _safe_str(text)
    if not cleaned:
        return {col: "" for col in PATCH_COLUMNS}

    current_col: str | None = None
    for line in cleaned.splitlines():
        # Preserve leading whitespace so unified diff context lines like " [BUG_PATCH]"
        # are not mistaken for top-level section headers.
        header_candidate = line.rstrip()
        if header_candidate in TAG_TO_PATCH_COLUMN:
            current_col = TAG_TO_PATCH_COLUMN[header_candidate]
            continue
        if current_col is not None:
            buckets[current_col].append(line)

    return {col: "\n".join(lines).strip() for col, lines in buckets.items()}
