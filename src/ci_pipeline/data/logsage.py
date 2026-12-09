"""LogSage-inspired CI log compression: boilerplate stripping, pass-template diffing, and context expansion."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from typing import Any

import pandas as pd

from ci_pipeline.contracts import NO_CI_LOG_TOKEN, FormatConfig

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ACT_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{7,40}\b")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?")
_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}")

_BOILERPLATE_SUBSTRINGS: tuple[str, ...] = (
    "start image=",
    "docker pull",
    "docker create",
    "docker start",
    "git clone",
    "::group::",
    "::endgroup::",
    "downloading ",
    "unpacking ",
    "compiling ",
    "fetching ",
    "updating crates.io index",
    "run actions/",
    "main actions/",
    "post actions/",
    "complete job name=",
    "job succeeded",
    "⭐",
    "🐳",
    "🚀",
)

_ERROR_SEEDS: tuple[str, ...] = (
    "error",
    "failed",
    "failure",
    "exception",
    "traceback",
    "assert",
    "panic",
    "fatal",
    "timeout",
    "timed out",
    "killed",
    "oom",
    "exit code",
    "exit status",
    "cannot find",
    "not found",
    "no matching",
    "unresolved",
    "modulenotfounderror",
    "importerror",
    "syntaxerror",
    "yaml",
    "error[e",
    "--- fail:",
    "test result: failed",
    "e   ",
)


def _clean_line(raw: str) -> str:
    s = _ANSI_RE.sub("", raw).strip()
    s = _ACT_PREFIX_RE.sub("", s).strip()
    return s


def normalize_log_template(line: str) -> str:
    """Drain-style lightweight template normalization (masks timestamps, hashes, paths, numbers)."""
    s = _clean_line(line).lower()
    s = _TS_RE.sub("<TS>", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _PATH_RE.sub("<PATH>", s)
    s = _NUM_RE.sub("<N>", s)
    return re.sub(r"\s+", " ", s).strip()


def _is_boilerplate(line: str) -> bool:
    low = line.lower()
    if not low or len(low) <= 2:
        return True
    return any(tok in low for tok in _BOILERPLATE_SUBSTRINGS)


def _is_error_seed(line: str) -> bool:
    low = line.lower()
    return any(tok in low for tok in _ERROR_SEEDS)


def build_pass_log_templates(
    train_df: pd.DataFrame,
    min_doc_freq: int = 3,
) -> frozenset[str]:
    """Mine recurring benign log templates strictly from training PASS rows (zero test leakage)."""
    if train_df.empty or "failure_type" not in train_df.columns:
        return frozenset()

    pass_df = train_df[train_df["failure_type"].astype(str) == "PASS"]
    doc_freq: Counter[str] = Counter()
    for row in pass_df.to_dict(orient="records"):
        seen_in_doc: set[str] = set()
        for col in ("act0_stdout", "act0_stderr"):
            raw = row.get(col)
            if not isinstance(raw, str) or not raw:
                continue
            for ln in raw.splitlines():
                cleaned = _clean_line(ln)
                if not cleaned or _is_error_seed(cleaned):
                    continue
                tmpl = normalize_log_template(cleaned)
                if tmpl:
                    seen_in_doc.add(tmpl)
        for tmpl in seen_in_doc:
            doc_freq[tmpl] += 1

    return frozenset(t for t, cnt in doc_freq.items() if cnt >= min_doc_freq)


def extract_logsage_ci_log(
    row: Mapping[str, Any],
    pass_templates: frozenset[str] = frozenset(),
    max_chars: int = 2400,
    before: int = 3,
    after: int = 5,
) -> str:
    """LogSage-inspired Stage 2 log slicer: boilerplate strip + pass-template diff + ±context expansion."""
    if not bool(row.get("act0_present", False)):
        return NO_CI_LOG_TOKEN

    summary = str(row.get("act0_test_summary") or "").strip()
    stdout = str(row.get("act0_stdout") or "").strip()
    stderr = str(row.get("act0_stderr") or "").strip()
    if not summary and not stdout and not stderr:
        return NO_CI_LOG_TOKEN

    # 1. Clean lines and strip runner boilerplate / train-only pass templates (never stripping error seeds)
    raw_lines = (stdout.splitlines() if stdout else []) + (stderr.splitlines() if stderr else [])
    filtered: list[str] = []
    for raw in raw_lines:
        cleaned = _clean_line(raw)
        if not cleaned:
            continue
        is_err = _is_error_seed(cleaned)
        if not is_err:
            if _is_boilerplate(cleaned):
                continue
            if pass_templates and normalize_log_template(cleaned) in pass_templates:
                continue
        filtered.append(cleaned[:300])

    # 2. Find error seed indices and expand ±context windows (preferring tail-most seeds)
    seed_indices = [i for i, ln in enumerate(filtered) if _is_error_seed(ln)]
    kept_indices: set[int] = set()
    for idx in seed_indices[-12:]:
        lo = max(0, idx - before)
        hi = min(len(filtered), idx + after + 1)
        for j in range(lo, hi):
            kept_indices.add(j)

    chosen_blocks: list[str] = []
    used = 0

    def _add_line(line: str) -> bool:
        nonlocal used
        sep = 1 if chosen_blocks else 0
        rem = max_chars - used - sep
        if rem <= 0:
            return False
        piece = line[:rem] if len(line) > rem else line
        chosen_blocks.append(piece)
        used += sep + len(piece)
        return True

    # Priority 1: failing test summary
    if summary:
        for ln in summary.splitlines():
            s = _clean_line(ln)
            if s and not _add_line(s):
                break

    # Priority 2: context-expanded error windows in chronological order
    prev_idx = -2
    for idx in sorted(kept_indices):
        if used >= max_chars:
            break
        if prev_idx >= 0 and idx > prev_idx + 1:
            _add_line("---")
        _add_line(filtered[idx])
        prev_idx = idx

    # Priority 3: tail lines if budget remains
    if used < max_chars and filtered:
        tail_lines = [ln for i, ln in enumerate(filtered[-25:], start=max(0, len(filtered) - 25)) if i not in kept_indices]
        for ln in tail_lines:
            if not _add_line(ln):
                break

    out = "\n".join(chosen_blocks).strip()
    return out[:max_chars] if out else NO_CI_LOG_TOKEN


def format_stage2_logsage_series(
    df: pd.DataFrame,
    pass_templates: frozenset[str],
    cfg: FormatConfig | None = None,
) -> list[str]:
    """Format Stage 2 sequences using LogSage-compressed [CI_LOG] strictly from STAGE2_ALLOWED_COLS."""
    from ci_pipeline.data.formatter import (
        _format_paths,
        _is_null,
        _safe_bool,
        _safe_int,
        _safe_str,
        select_stage2_inputs,
    )

    config = cfg or FormatConfig(max_ci_log_chars=2400, max_diff_chars_stage2=8000)
    safe_df = select_stage2_inputs(df)
    out: list[str] = []
    for row in safe_df.to_dict(orient="records"):
        language = _safe_str(row.get("language"), default="unknown").strip().lower() or "unknown"
        fc = _safe_int(row.get("files_changed"), 0)
        la = _safe_int(row.get("lines_added"), 0)
        ld = _safe_int(row.get("lines_deleted"), 0)
        paths = _format_paths(row.get("changed_paths"), config.max_paths)
        msg = _safe_str(row.get("previous_commit_message")).strip()[: config.max_msg_chars]

        act0_present = _safe_bool(row.get("act0_present"), False)
        act0_failed = _safe_bool(row.get("act0_failed"), False)
        status = "FAILED" if act0_failed else ("PASS" if act0_present else "MISSING")
        rc_raw = row.get("act0_return_code")
        rc_str = "none" if _is_null(rc_raw) else str(_safe_int(rc_raw))
        summary = _safe_str(row.get("act0_test_summary")).strip()
        fail_cnt = len([ln for ln in summary.splitlines() if ln.strip()]) if summary else 0

        ci_log = extract_logsage_ci_log(
            row,
            pass_templates=pass_templates,
            max_chars=config.max_ci_log_chars,
        )
        diff = _safe_str(row.get("incoming_diff"))[: config.max_diff_chars_stage2]
        out.append(
            f"[LANG] {language} "
            f"[STATS] files={fc} +{la} -{ld} "
            f"[PATHS] {paths} "
            f"[MSG] {msg} "
            f"[CI_STATUS] {status} rc={rc_str} fail_tests={fail_cnt} "
            f"[CI_LOG] {ci_log} "
            f"[DIFF] {diff}"
        )
    return out
