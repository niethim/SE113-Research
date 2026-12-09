"""Unified Parquet/CSV/JSON/JSONL loader, timestamp normalizer, and act[0] flattener."""

from __future__ import annotations

import ast
import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ci_pipeline.contracts import (
    PATCH_COLUMNS,
    PATCH_TAGS,
    PREPARED_SCHEMA_COLUMNS,
    IngestConfig,
    PipelineConfig,
    compute_record_id,
    normalize_failure_type,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".parquet", ".csv", ".json", ".jsonl"})
REQUIRED_RAW_COLUMNS: tuple[str, ...] = ("repository", "previous_commit_hash", "failure_type")

_NULL_STRINGS: frozenset[str] = frozenset({"", "nan", "none", "null", "nat"})
_NON_FAIL_TEST_RESULTS: frozenset[str] = frozenset({"", "pass", "passed", "skip", "skipped"})
_TRUNC_MARKER: str = "\n...[truncated]...\n"
_MAX_TEST_SUMMARY_CHARS: int = 20_000


def _is_scalar_null(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, (list, dict, tuple, set, np.ndarray)):
        return False
    try:
        res = pd.isna(value)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _sanitize_str(value: object) -> str:
    """Convert scalar value to valid UTF-8 string with NUL bytes stripped."""
    if _is_scalar_null(value):
        return ""
    text = value if isinstance(value, str) else str(value)
    if "\x00" in text:
        text = text.replace("\x00", "")
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _clean_nullable_str(value: object) -> str | None:
    if _is_scalar_null(value):
        return None
    text = _sanitize_str(value).strip()
    if text.lower() in _NULL_STRINGS:
        return None
    return text


def _truncate_head_tail(text: str, max_chars: int) -> str:
    """Bound text to at most max_chars while preserving error tail context."""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNC_MARKER) + 4:
        return text[-max_chars:]
    remaining = max_chars - len(_TRUNC_MARKER)
    head_len = remaining // 4
    tail_len = remaining - head_len
    return f"{text[:head_len]}{_TRUNC_MARKER}{text[-tail_len:]}"


def _to_bool(value: object, default: bool = False) -> bool:
    if _is_scalar_null(value):
        return default
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "y"}:
            return True
        if low in {"false", "0", "no", "n", ""}:
            return False
    return bool(value)


def _to_int_or_none(value: object) -> int | None:
    if _is_scalar_null(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        try:
            fval = float(str(value).strip())
            if math.isnan(fval) or math.isinf(fval):
                return None
            return int(fval)
        except (TypeError, ValueError):
            return None


def _to_int32_default(value: object, default: int = 0) -> int:
    parsed = _to_int_or_none(value)
    return default if parsed is None else parsed


def normalize_timestamp(value: object) -> str | None:
    """Normalize ISO-8601 timestamps (including +00:00Z quirk) to canonical ISO-8601 UTC."""
    if _is_scalar_null(value):
        return None

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        dt = value.to_pydatetime()
        if dt.tzinfo is not None:
            dt = dt.astimezone(UTC)
        return dt.isoformat()

    if isinstance(value, datetime):
        dt = value.astimezone(UTC) if value.tzinfo is not None else value
        return dt.isoformat()

    text = _sanitize_str(value).strip()
    if text.lower() in _NULL_STRINGS:
        return None

    if text.endswith(("Z", "z")):
        body = text[:-1]
        # Handle GitBug-Actions quirk like "2022-11-09T10:03:44+00:00Z"
        if len(body) >= 6 and body[-6] in {"+", "-"} and body[-3] == ":":
            text = body
        elif len(body) >= 5 and body[-5] in {"+", "-"} and body[-4:].isdigit():
            text = body
        else:
            text = f"{body}+00:00"

    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        logger.warning("Unparseable timestamp encountered and normalized to None: %r", value)
        return None

    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC)
    return dt.isoformat()


def _check_string_bracket_depth(text: str, max_depth: int) -> None:
    """Linear-time quote-aware nesting depth guard prior to parsing."""
    depth = 0
    in_quote: str | None = None
    escaped = False
    for ch in text:
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in {"'", '"'}:
            in_quote = ch
        elif ch in {"[", "{", "("}:
            depth += 1
            if depth > max_depth:
                raise ValueError(f"Nested cell exceeds max_depth ({max_depth})")
        elif ch in {"]", "}", ")"}:
            depth = max(0, depth - 1)


def _normalize_and_check_depth(obj: object, max_depth: int) -> object:
    """Iteratively validate container nesting depth and convert numpy arrays to lists."""
    # First validate depth iteratively so deep structures never trigger RecursionError.
    stack: list[tuple[object, int]] = [(obj, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, (list, tuple, np.ndarray)):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"Nested cell exceeds max_depth ({max_depth})")
            for item in current:
                if isinstance(item, (list, tuple, dict, np.ndarray)):
                    stack.append((item, next_depth))
        elif isinstance(current, dict):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"Nested cell exceeds max_depth ({max_depth})")
            for item in current.values():
                if isinstance(item, (list, tuple, dict, np.ndarray)):
                    stack.append((item, next_depth))

    # Depth is guaranteed <= max_depth, so bounded conversion of ndarrays is safe.
    def _convert(node: object) -> object:
        if isinstance(node, np.ndarray):
            return [_convert(x) for x in node.tolist()]
        if isinstance(node, list):
            return [_convert(x) for x in node]
        if isinstance(node, tuple):
            return tuple(_convert(x) for x in node)
        if isinstance(node, dict):
            return {k: _convert(v) for k, v in node.items()}
        return node

    return _convert(obj)


def parse_nested_cell(
    value: object,
    max_bytes: int = 10_485_760,
    max_depth: int = 64,
) -> object:
    """Safely parse CSV-serialized nested cells using json.loads then ast.literal_eval."""
    if isinstance(value, (list, dict, tuple, np.ndarray)):
        return _normalize_and_check_depth(value, max_depth=max_depth)

    if _is_scalar_null(value):
        return None

    if isinstance(value, (bytes, bytearray)):
        if len(value) > max_bytes:
            raise ValueError(f"Nested cell exceeds max_bytes ({max_bytes})")
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Nested cell bytes are not valid UTF-8") from exc
    elif isinstance(value, str):
        raw_bytes = len(value.encode("utf-8", errors="surrogatepass"))
        if raw_bytes > max_bytes:
            raise ValueError(f"Nested cell exceeds max_bytes ({max_bytes})")
        text = value
    else:
        return value

    stripped = text.strip()
    if stripped.lower() in _NULL_STRINGS:
        return None

    _check_string_bracket_depth(stripped, max_depth=max_depth)

    parsed: object
    try:
        parsed = json.loads(stripped)
    except RecursionError as exc:
        raise ValueError(f"Nested cell exceeds max_depth ({max_depth})") from exc
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(stripped)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as exc:
            raise ValueError(f"Malformed nested cell payload: {exc}") from exc

    return _normalize_and_check_depth(parsed, max_depth=max_depth)


def _empty_act0_fields() -> dict[str, Any]:
    return {
        "act0_present": False,
        "act0_failed": False,
        "act0_return_code": None,
        "act0_stdout": "",
        "act0_stderr": "",
        "act0_test_summary": "",
    }


def _summarize_failing_tests(runs: list[Mapping[str, Any]], max_chars: int) -> str:
    entries: list[str] = []
    for run in runs:
        tests = run.get("tests")
        if not isinstance(tests, (list, tuple)):
            continue
        for test_case in tests:
            if not isinstance(test_case, Mapping):
                continue
            classname = _sanitize_str(test_case.get("classname")).strip()
            name = _sanitize_str(test_case.get("name")).strip()
            test_id = (
                f"{classname}.{name}" if classname and name else (name or classname or "unknown")
            )
            results = test_case.get("results")
            if not isinstance(results, (list, tuple)):
                continue
            for res in results:
                if not isinstance(res, Mapping):
                    continue
                status = _sanitize_str(res.get("result")).strip()
                if status.lower() in _NON_FAIL_TEST_RESULTS:
                    continue
                err_type = _sanitize_str(res.get("type")).strip()
                msg = _sanitize_str(res.get("message")).strip()
                label = f"{status}:{err_type}" if err_type else status
                line = f"{test_id} [{label}]: {msg}" if msg else f"{test_id} [{label}]"
                entries.append(line)
    if not entries:
        return ""
    return _truncate_head_tail("\n".join(entries), max_chars)


def extract_act0_fields(
    actions_runs: object,
    ingest_cfg: IngestConfig | None = None,
) -> dict[str, Any]:
    """Extract CI logs strictly from slot 0 (actions_runs[0]); never touches slots 1 or 2."""
    cfg = ingest_cfg or IngestConfig()
    try:
        parsed = parse_nested_cell(actions_runs, max_bytes=cfg.max_json_cell_bytes)
    except ValueError as exc:
        logger.warning("Failed to parse actions_runs cell; defaulting to empty act0: %s", exc)
        return _empty_act0_fields()

    if not isinstance(parsed, (list, tuple)) or len(parsed) == 0:
        return _empty_act0_fields()

    # Strictly read slot 0 ONLY — slots 1 and 2 are future T2/oracle signals.
    slot0 = parsed[0]
    if isinstance(slot0, (str, bytes, bytearray)):
        try:
            slot0 = parse_nested_cell(slot0, max_bytes=cfg.max_json_cell_bytes)
        except ValueError as exc:
            logger.warning(
                "Failed to parse actions_runs[0] JSON string; defaulting to empty act0: %s", exc
            )
            return _empty_act0_fields()

    if isinstance(slot0, Mapping):
        runs: list[Mapping[str, Any]] = [slot0]
    elif isinstance(slot0, (list, tuple)):
        runs = [r for r in slot0 if isinstance(r, Mapping)]
    else:
        return _empty_act0_fields()

    if not runs:
        return _empty_act0_fields()

    return_codes = [
        rc for r in runs if (rc := _to_int_or_none(r.get("return_code"))) is not None
    ]
    non_zero = [rc for rc in return_codes if rc != 0]
    if non_zero:
        act0_return_code: int | None = non_zero[0]
    elif return_codes:
        act0_return_code = 0
    else:
        act0_return_code = None

    stdout_parts = [s for r in runs if (s := _sanitize_str(r.get("stdout")))]
    stderr_parts = [s for r in runs if (s := _sanitize_str(r.get("stderr")))]

    act0_stdout = _truncate_head_tail("\n".join(stdout_parts), cfg.max_stdout_chars)
    act0_stderr = _truncate_head_tail("\n".join(stderr_parts), cfg.max_stderr_chars)
    summary_budget = min(cfg.max_stderr_chars, _MAX_TEST_SUMMARY_CHARS)
    act0_test_summary = _summarize_failing_tests(runs, max_chars=summary_budget)

    failed_flag = any(_to_bool(r.get("failed"), default=False) for r in runs)
    has_nonzero_rc = act0_return_code is not None and act0_return_code != 0
    has_failing_tests = bool(act0_test_summary)
    act0_failed = failed_flag or has_nonzero_rc or has_failing_tests

    return {
        "act0_present": True,
        "act0_failed": act0_failed,
        "act0_return_code": act0_return_code,
        "act0_stdout": act0_stdout,
        "act0_stderr": act0_stderr,
        "act0_test_summary": act0_test_summary,
    }


def _unquote_diff_path(raw: str) -> str:
    path = raw.strip()
    if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
        inner = path[1:-1]
        return (
            inner.replace('\\"', '"')
            .replace("\\t", "\t")
            .replace("\\n", "\n")
            .replace("\\\\", "\\")
        )
    return path


def extract_stats_from_unified_diff(
    diff_text: str,
    ignored_lockfiles: list[str] | tuple[str, ...] | frozenset[str] = (),
) -> dict[str, Any]:
    """Parse files_changed, lines_added, lines_deleted, and changed_paths from a unified diff."""
    if not diff_text or not diff_text.strip():
        return {
            "files_changed": 0,
            "lines_added": 0,
            "lines_deleted": 0,
            "changed_paths": "",
        }

    ignored = frozenset(ignored_lockfiles)
    sections: list[list[str]] = []
    current: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            if current:
                sections.append(current)
            current = [line]
        elif current:
            current.append(line)
        elif line.startswith("--- "):
            current = [line]
    if current:
        sections.append(current)

    changed_paths: list[str] = []
    seen_paths: set[str] = set()
    lines_added = 0
    lines_deleted = 0

    for section in sections:
        path = ""
        for line in section[:10]:
            if line.startswith("+++ ") and line != "+++ /dev/null":
                raw = _unquote_diff_path(line[4:])
                path = raw[2:] if raw.startswith("b/") else raw
                break
            if line.startswith("rename to "):
                path = _unquote_diff_path(line[len("rename to ") :])
                break
        if not path:
            for line in section[:10]:
                if line.startswith("--- ") and line != "--- /dev/null":
                    raw = _unquote_diff_path(line[4:])
                    path = raw[2:] if raw.startswith("a/") else raw
                    break
        if not path and section and section[0].startswith("diff --git "):
            rest = section[0][len("diff --git ") :]
            idx = rest.rfind(" b/")
            if idx != -1:
                path = _unquote_diff_path(rest[idx + 3 :])

        if path and Path(path).name in ignored:
            continue

        if path and path not in seen_paths:
            seen_paths.add(path)
            changed_paths.append(path)

        in_hunk = False
        for line in section:
            if line.startswith("@@ "):
                in_hunk = True
                continue
            if not in_hunk:
                continue
            if line.startswith("+") and not line.startswith("+++ "):
                lines_added += 1
            elif line.startswith("-") and not line.startswith("--- "):
                lines_deleted += 1

    return {
        "files_changed": len(changed_paths),
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "changed_paths": ",".join(changed_paths),
    }


def build_tagged_patch_from_row(row: Mapping[str, Any]) -> str:
    """Build canonical [BUG_PATCH] ... [NON_CODE_PATCH] target string from patch columns."""
    parts: list[str] = []
    for col in PATCH_COLUMNS:
        val = _sanitize_str(row.get(col)).strip()
        if val:
            parts.append(f"{PATCH_TAGS[col]}\n{val}")
    return "\n".join(parts)


def _load_jsonl_text(text: str, path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(
                f"Expected JSON object on line {line_no} of {path}, got {type(obj).__name__}"
            )
        records.append(obj)
    return records


def _load_single_file(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension {ext!r} for {path}. "
            f"Expected one of {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext == ".csv":
        try:
            df = pd.read_csv(path, keep_default_na=True, low_memory=False)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"CSV file is empty: {path}") from exc
    elif ext == ".jsonl":
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"JSONL file is empty: {path}")
        records = _load_jsonl_text(text, path)
        df = pd.DataFrame(records)
    else:  # .json — supports both JSON array [...] and JSONL one-object-per-line
        text = path.read_text(encoding="utf-8")
        stripped = text.lstrip()
        if not stripped:
            raise ValueError(f"JSON file is empty: {path}")
        if stripped.startswith("["):
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON array in {path}: {exc}") from exc
            if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
                raise ValueError(f"Expected JSON array of objects in {path}")
            df = pd.DataFrame(data)
        else:
            try:
                records = _load_jsonl_text(text, path)
                df = pd.DataFrame(records)
            except ValueError:
                # Fallback for a single multi-line JSON object
                try:
                    single = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON/JSONL content in {path}: {exc}") from exc
                if not isinstance(single, dict):
                    raise ValueError(f"Expected JSON object(s) in {path}") from None
                df = pd.DataFrame([single])

    if len(df) == 0:
        raise ValueError(f"Loaded empty table from {path}")
    return df


def load_raw_table(path: str | Path) -> pd.DataFrame:
    """Load a single Parquet/CSV/JSON/JSONL file or a directory of supported files."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: {target}")

    if target.is_dir():
        files = sorted(
            p
            for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise ValueError(
                f"No supported data files ({sorted(SUPPORTED_EXTENSIONS)}) found in {target}"
            )
        frames = [_load_single_file(f) for f in files]
        combined = pd.concat(frames, ignore_index=True)
        if len(combined) == 0:
            raise ValueError(f"Loaded empty combined table from directory {target}")
        return combined

    return _load_single_file(target)


def normalize_to_prepared_df(
    df: pd.DataFrame,
    config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Normalize raw or already-prepared DataFrame into the canonical prepared Parquet schema."""
    if df is None or len(df) == 0:
        raise ValueError("Input DataFrame is empty")

    cfg = config or PipelineConfig()
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    has_actions_runs = "actions_runs" in df.columns
    has_precomputed_act0 = any(
        c in df.columns
        for c in (
            "act0_present",
            "act0_failed",
            "act0_return_code",
            "act0_stdout",
            "act0_stderr",
            "act0_test_summary",
        )
    )

    records = df.to_dict(orient="records")
    normalized_rows: list[dict[str, Any]] = []

    for row in records:
        repository = _sanitize_str(row.get("repository")).strip()
        if not repository:
            raise ValueError("repository cannot be empty or missing")

        prev_sha = _sanitize_str(row.get("previous_commit_hash")).strip()
        if not prev_sha:
            raise ValueError("previous_commit_hash cannot be empty or missing")

        existing_rid = _clean_nullable_str(row.get("record_id"))
        commit_hash = _sanitize_str(row.get("commit_hash")).strip()
        record_id = (
            existing_rid
            if existing_rid is not None
            else compute_record_id(repository, prev_sha, commit_hash)
        )

        failure_type = normalize_failure_type(row.get("failure_type"), cfg.label_aliases).value

        raw_lang = _clean_nullable_str(row.get("language"))
        language = raw_lang.lower() if raw_lang is not None else "unknown"

        clone_url = _clean_nullable_str(row.get("clone_url"))
        prev_msg = _sanitize_str(row.get("previous_commit_message"))
        prev_ts = normalize_timestamp(row.get("previous_commit_timestamp"))

        incoming_diff = _sanitize_str(row.get("incoming_diff"))
        raw_status = _clean_nullable_str(row.get("incoming_diff_status"))
        if raw_status is not None:
            incoming_diff_status = raw_status
        elif incoming_diff:
            incoming_diff_status = "precomputed"
        else:
            incoming_diff_status = "skipped"

        files_changed = _to_int32_default(row.get("files_changed"), 0)
        lines_added = _to_int32_default(row.get("lines_added"), 0)
        lines_deleted = _to_int32_default(row.get("lines_deleted"), 0)
        changed_paths = _sanitize_str(row.get("changed_paths"))

        if incoming_diff and files_changed == 0 and not changed_paths:
            diff_stats = extract_stats_from_unified_diff(
                incoming_diff,
                ignored_lockfiles=cfg.git.ignored_lockfiles,
            )
            files_changed = diff_stats["files_changed"]
            lines_added = diff_stats["lines_added"]
            lines_deleted = diff_stats["lines_deleted"]
            changed_paths = diff_stats["changed_paths"]

        raw_actions = row.get("actions_runs") if has_actions_runs else None
        if has_actions_runs and not _is_scalar_null(raw_actions):
            act0 = extract_act0_fields(raw_actions, cfg.ingest)
        elif has_precomputed_act0:
            act0 = {
                "act0_present": _to_bool(row.get("act0_present"), default=False),
                "act0_failed": _to_bool(row.get("act0_failed"), default=False),
                "act0_return_code": _to_int_or_none(row.get("act0_return_code")),
                "act0_stdout": _truncate_head_tail(
                    _sanitize_str(row.get("act0_stdout")), cfg.ingest.max_stdout_chars
                ),
                "act0_stderr": _truncate_head_tail(
                    _sanitize_str(row.get("act0_stderr")), cfg.ingest.max_stderr_chars
                ),
                "act0_test_summary": _truncate_head_tail(
                    _sanitize_str(row.get("act0_test_summary")),
                    min(cfg.ingest.max_stderr_chars, _MAX_TEST_SUMMARY_CHARS),
                ),
            }
        else:
            act0 = _empty_act0_fields()

        filter_status = _clean_nullable_str(row.get("filter_status"))

        patch_values = {col: _sanitize_str(row.get(col)) for col in PATCH_COLUMNS}
        computed_tagged = build_tagged_patch_from_row(patch_values)
        if computed_tagged:
            target_tagged_patch = computed_tagged
        else:
            target_tagged_patch = _sanitize_str(row.get("target_tagged_patch"))

        normalized_rows.append(
            {
                "record_id": record_id,
                "repository": repository,
                "language": language,
                "clone_url": clone_url,
                "previous_commit_hash": prev_sha,
                "previous_commit_message": prev_msg,
                "previous_commit_timestamp": prev_ts,
                "incoming_diff": incoming_diff,
                "incoming_diff_status": incoming_diff_status,
                "files_changed": files_changed,
                "lines_added": lines_added,
                "lines_deleted": lines_deleted,
                "changed_paths": changed_paths,
                "act0_present": act0["act0_present"],
                "act0_failed": act0["act0_failed"],
                "act0_return_code": act0["act0_return_code"],
                "act0_stdout": act0["act0_stdout"],
                "act0_stderr": act0["act0_stderr"],
                "act0_test_summary": act0["act0_test_summary"],
                "failure_type": failure_type,
                "filter_status": filter_status,
                "bug_patch": patch_values["bug_patch"],
                "test_patch": patch_values["test_patch"],
                "dependency_patch": patch_values["dependency_patch"],
                "workflow_patch": patch_values["workflow_patch"],
                "non_code_patch": patch_values["non_code_patch"],
                "target_tagged_patch": target_tagged_patch,
            }
        )

    out = pd.DataFrame(normalized_rows, columns=list(PREPARED_SCHEMA_COLUMNS))
    out = out.drop_duplicates(subset=["record_id"], keep="first").reset_index(drop=True)

    # Enforce canonical dtypes
    for int_col in ("files_changed", "lines_added", "lines_deleted"):
        out[int_col] = out[int_col].astype("int32")
    out["act0_return_code"] = pd.array(out["act0_return_code"], dtype="Int32")
    out["act0_present"] = out["act0_present"].astype("bool")
    out["act0_failed"] = out["act0_failed"].astype("bool")

    nullable_str_cols = {"clone_url", "previous_commit_timestamp", "filter_status"}
    non_str_cols = {
        "files_changed",
        "lines_added",
        "lines_deleted",
        "act0_return_code",
        "act0_present",
        "act0_failed",
    }
    for col in PREPARED_SCHEMA_COLUMNS:
        if col in non_str_cols:
            continue
        if col in nullable_str_cols:
            out[col] = pd.Series(
                [None if _is_scalar_null(v) else str(v) for v in out[col]], dtype="object"
            )
        else:
            out[col] = pd.Series(
                ["" if _is_scalar_null(v) else str(v) for v in out[col]], dtype="object"
            )

    return out


def save_parquet(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Atomically save a DataFrame to Parquet via a same-directory temporary file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        df.to_parquet(tmp_path, index=False, engine="pyarrow")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target
