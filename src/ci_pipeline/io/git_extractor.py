"""Parallel bare-clone extractor for incoming_diff (prev~1 -> prev) and numstat stats."""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import logging
import os
import re
import selectors
import subprocess
import tempfile
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

import pandas as pd

from ci_pipeline.contracts import GitConfig
from ci_pipeline.io.loader import save_parquet

logger = logging.getLogger(__name__)

_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_SAFE_LOCKFILE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_URL_USERINFO_RE = re.compile(r"(?i)([a-z][a-z0-9+.-]*://)[^/\s@]+@")
_RENAME_BRACE_RE = re.compile(r"\{[^{}]*?=>\s*([^{}]*?)\}")
_SKIP_STATUSES: frozenset[str] = frozenset({"ok", "root_commit", "precomputed"})
_DIFF_COLUMNS: tuple[str, ...] = (
    "incoming_diff",
    "incoming_diff_status",
    "files_changed",
    "lines_added",
    "lines_deleted",
    "changed_paths",
)
_SCRUBBED_GIT_ENV_KEYS: tuple[str, ...] = (
    "GIT_ASKPASS",
    "SSH_ASKPASS",
    "GIT_ALLOW_PROTOCOL",
    "GIT_EXTERNAL_DIFF",
    "GIT_CONFIG_PARAMETERS",
)
_GIT_BASE_CMD: tuple[str, ...] = (
    "git",
    "-c",
    "core.quotepath=false",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "credential.helper=",
)
_BOUNDED_DIFF_HEADROOM_BYTES = 65_536
_BOUNDED_STDERR_MAX_BYTES = 65_536


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in _SCRUBBED_GIT_ENV_KEYS:
        env.pop(key, None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _redact_url(url: str) -> str:
    """Strip embedded credentials/userinfo from a URL before logging or error reporting."""
    if not isinstance(url, str):
        return repr(url)
    try:
        parsed = urlsplit(url)
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            try:
                port_suffix = f":{parsed.port}" if parsed.port is not None else ""
            except ValueError:
                host_part = parsed.netloc.rsplit("@", maxsplit=1)[-1]
                return urlunsplit(
                    (parsed.scheme, f"***@{host_part}", parsed.path, parsed.query, parsed.fragment)
                )
            return urlunsplit(
                (
                    parsed.scheme,
                    f"***@{host}{port_suffix}",
                    parsed.path,
                    parsed.query,
                    parsed.fragment,
                )
            )
    except ValueError:
        return _URL_USERINFO_RE.sub(r"\1***@", url)
    return _URL_USERINFO_RE.sub(r"\1***@", url)


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _is_git_repo_dir(path: Path) -> bool:
    return path.is_dir() and ((path / ".git").exists() or (path / "HEAD").is_file())


def validate_clone_url(url: str, allow_local_repos: bool = False) -> str:
    """Validate git clone URL against flag/protocol injection and unauthorized local paths."""
    if not isinstance(url, str):
        raise ValueError(f"clone_url must be a string, got {type(url).__name__}")
    if not url or not url.strip():
        raise ValueError("clone_url cannot be empty")
    safe_url = _redact_url(url)
    if _has_control_chars(url):
        raise ValueError(f"clone_url contains disallowed control characters: {safe_url!r}")
    if url.startswith("-") or url.lstrip().startswith("-"):
        raise ValueError(f"clone_url cannot start with '-': {safe_url!r}")

    lower = url.lower()
    if lower.startswith(("ext::", "fd::")):
        raise ValueError(f"Disallowed git remote helper protocol in clone_url: {safe_url!r}")

    if lower.startswith(("https://", "http://")):
        if any(ch.isspace() for ch in url):
            raise ValueError(f"HTTP(S) clone_url cannot contain whitespace: {safe_url!r}")
        if ";" in url or "`" in url or "$(" in url:
            raise ValueError(f"HTTP(S) clone_url contains disallowed characters: {safe_url!r}")
        try:
            parsed = urlsplit(url)
        except ValueError as exc:
            raise ValueError(f"Invalid HTTP(S) clone_url: {safe_url!r}") from exc
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise ValueError(
                f"HTTP(S) clone_url must not contain embedded credentials: {safe_url!r}"
            )
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid HTTP(S) clone_url: {safe_url!r}")
        return url

    if lower.startswith("file://"):
        if not allow_local_repos:
            raise ValueError(
                f"file:// clone_url disallowed unless allow_local_repos=True: {safe_url!r}"
            )
        parsed = urlsplit(url)
        if parsed.netloc not in {"", "localhost"}:
            raise ValueError(f"Unsupported remote host in file:// URL: {safe_url!r}")
        local_path = Path(unquote(parsed.path))
        if not _is_git_repo_dir(local_path):
            raise ValueError(
                f"file:// path is not an existing git repository directory: {safe_url!r}"
            )
        return url

    # Reject any other explicit URL scheme (ssh://, git://, ftp://, etc.)
    if "://" in url or "::" in url:
        raise ValueError(f"Unsupported URL scheme in clone_url: {safe_url!r}")

    if allow_local_repos:
        local_path = Path(url)
        if _is_git_repo_dir(local_path):
            return str(local_path.resolve())
        raise ValueError(
            f"Local clone_url is not an existing git repository directory: {safe_url!r}"
        )

    raise ValueError(f"Unsupported or disallowed clone_url: {safe_url!r}")


def validate_commit_sha(sha: str) -> str:
    """Strictly validate commit SHA as 7-40 hex characters."""
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        raise ValueError(f"Invalid commit SHA (expected 7-40 hex chars): {sha!r}")
    return sha


def _run_git_cmd(
    args: list[str],
    *,
    cwd: Path | None,
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [*_GIT_BASE_CMD, *args],
        cwd=cwd,
        shell=False,
        capture_output=True,
        timeout=timeout_s,
        env=_git_env(),
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
    stderr = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
    return subprocess.CompletedProcess(
        args=proc.args,
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _run_git_cmd_bounded(
    args: list[str],
    cwd: Path | None = None,
    timeout_s: float = 30.0,
    max_bytes: int = 524_288,
) -> subprocess.CompletedProcess[str]:
    """Stream git stdout up to max_bytes with a wall-clock timeout, killing git on cap/timeout."""
    cap = max(1, int(max_bytes))
    cmd = [*_GIT_BASE_CMD, *args]
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        env=_git_env(),
    )
    assert proc.stdout is not None and proc.stderr is not None

    stdout_fd = proc.stdout.fileno()
    stderr_fd = proc.stderr.fileno()
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    truncated = False
    deadline = time.monotonic() + timeout_s

    selector = selectors.DefaultSelector()
    selector.register(stdout_fd, selectors.EVENT_READ, data="stdout")
    selector.register(stderr_fd, selectors.EVENT_READ, data="stderr")

    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(
                    cmd=cmd,
                    timeout=timeout_s,
                    output=bytes(stdout_buf),
                    stderr=bytes(stderr_buf),
                )
            events = selector.select(timeout=remaining)
            if not events:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(
                        cmd=cmd,
                        timeout=timeout_s,
                        output=bytes(stdout_buf),
                        stderr=bytes(stderr_buf),
                    )
                continue
            for key, _ in events:
                if key.data == "stdout":
                    budget = cap - len(stdout_buf)
                    chunk = os.read(stdout_fd, min(16_384, budget))
                    if not chunk:
                        selector.unregister(stdout_fd)
                    else:
                        stdout_buf.extend(chunk)
                        if len(stdout_buf) >= cap:
                            truncated = True
                            break
                else:
                    chunk = os.read(stderr_fd, 16_384)
                    if not chunk:
                        selector.unregister(stderr_fd)
                    elif len(stderr_buf) < _BOUNDED_STDERR_MAX_BYTES:
                        stderr_buf.extend(chunk[: _BOUNDED_STDERR_MAX_BYTES - len(stderr_buf)])
            if truncated:
                break

        if not truncated:
            remaining = max(0.0, deadline - time.monotonic())
            proc.wait(timeout=remaining)
            returncode = proc.returncode
        else:
            returncode = 0
    finally:
        selector.close()
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError):
                stream.close()

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    stdout = decoder.decode(bytes(stdout_buf), final=not truncated)
    stderr = bytes(stderr_buf).decode("utf-8", errors="replace")
    return subprocess.CompletedProcess(
        args=cmd,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _build_lockfile_exclusions(ignored_lockfiles: Iterable[str]) -> list[str]:
    """Build safe git pathspec exclusion args for configured lockfile basenames."""
    exclusions: list[str] = []
    for name in dict.fromkeys(ignored_lockfiles):
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or ".." in name
            or name.startswith("-")
            or not _SAFE_LOCKFILE_RE.fullmatch(name)
        ):
            continue
        exclusions.append(f":(exclude){name}")
        exclusions.append(f":(glob,exclude)**/{name}")
    return exclusions


def _unquote_git_path(raw: str) -> str:
    path = raw.strip()
    if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
        inner = path[1:-1]
        # Decode common git C-style escapes safely without eval
        return (
            inner.replace('\\"', '"')
            .replace("\\t", "\t")
            .replace("\\n", "\n")
            .replace("\\\\", "\\")
        )
    return path


def _normalize_numstat_path(raw_path: str) -> str:
    path = _unquote_git_path(raw_path)
    if "=>" in path:
        if "{" in path and "}" in path:
            path = _RENAME_BRACE_RE.sub(r"\1", path)
            path = path.replace("//", "/")
        else:
            path = path.split("=>", maxsplit=1)[1].strip()
    return path.strip()


def _is_ignored_lockfile(path: str, ignored_lockfiles: frozenset[str]) -> bool:
    if not path:
        return False
    return Path(path).name in ignored_lockfiles


def _extract_section_paths(section_lines: list[str]) -> list[str]:
    """Extract file paths from a unified diff file section header."""
    paths: list[str] = []
    for line in section_lines[1:8]:
        if line.startswith("+++ ") and line != "+++ /dev/null":
            raw = line[4:].strip()
            raw = _unquote_git_path(raw)
            if raw.startswith("b/"):
                raw = raw[2:]
            paths.append(raw)
        elif line.startswith("--- ") and line != "--- /dev/null":
            raw = line[4:].strip()
            raw = _unquote_git_path(raw)
            if raw.startswith("a/"):
                raw = raw[2:]
            paths.append(raw)
        elif line.startswith("rename to "):
            paths.append(_unquote_git_path(line[len("rename to ") :]))
    if not paths and section_lines:
        header = section_lines[0]
        # Parse "diff --git a/<p1> b/<p2>"
        if header.startswith("diff --git "):
            rest = header[len("diff --git ") :]
            marker = " b/"
            idx = rest.rfind(marker)
            if idx != -1:
                paths.append(_unquote_git_path(rest[idx + len(marker) :]))
    return paths


def _filter_patch_sections(
    patch_text: str,
    ignored_lockfiles: frozenset[str],
    binary_paths: frozenset[str],
) -> str:
    """Filter out lockfile sections and binary diff hunks in linear time."""
    if not patch_text:
        return ""

    sections: list[list[str]] = []
    current: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            if current:
                sections.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        sections.append(current)

    kept: list[str] = []
    for section in sections:
        section_paths = _extract_section_paths(section)
        if any(_is_ignored_lockfile(p, ignored_lockfiles) for p in section_paths):
            continue
        if any(p in binary_paths for p in section_paths):
            continue
        is_binary_hunk = any(
            ln.startswith("Binary files ") or ln == "GIT binary patch" for ln in section[:12]
        )
        if is_binary_hunk:
            continue
        kept.append("\n".join(section))

    return "\n".join(kept) + ("\n" if kept else "")


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _status_result(status: str) -> dict[str, Any]:
    return {
        "incoming_diff": "",
        "incoming_diff_status": status,
        "files_changed": 0,
        "lines_added": 0,
        "lines_deleted": 0,
        "changed_paths": "",
    }


def extract_commit_diff_and_stats(
    bare_repo_dir: Path,
    sha: str,
    cfg: GitConfig,
) -> dict[str, Any]:
    """Extract leak-free prev~1..prev unified diff and --numstat header stats for a commit.

    Lockfiles matching ``cfg.ignored_lockfiles`` (by basename) are excluded consistently from
    both ``incoming_diff`` and header statistics. Binary files are counted in ``files_changed``
    and ``changed_paths`` (with +0/-0 lines) while their binary hunks are omitted from
    ``incoming_diff``.
    """
    valid_sha = validate_commit_sha(sha)
    ignored = frozenset(cfg.ignored_lockfiles)

    rev_proc = _run_git_cmd(
        ["rev-list", "--parents", "-n", "1", valid_sha, "--"],
        cwd=bare_repo_dir,
        timeout_s=cfg.diff_timeout_s,
    )
    if rev_proc.returncode != 0 or not rev_proc.stdout.strip():
        return _status_result("missing_sha")

    parent_tokens = rev_proc.stdout.strip().split()
    is_root = len(parent_tokens) == 1

    numstat_proc = _run_git_cmd(
        [
            "show",
            "--first-parent",
            "--root",
            "--format=",
            "--numstat",
            "--no-ext-diff",
            "--no-textconv",
            valid_sha,
            "--",
        ],
        cwd=bare_repo_dir,
        timeout_s=cfg.diff_timeout_s,
    )
    if numstat_proc.returncode != 0:
        return _status_result("missing_sha")

    files_changed = 0
    lines_added = 0
    lines_deleted = 0
    changed_paths: list[str] = []
    binary_paths: set[str] = set()

    for line in numstat_proc.stdout.splitlines():
        if not line.strip() or "\t" not in line:
            continue
        parts = line.split("\t", maxsplit=2)
        if len(parts) != 3:
            continue
        add_str, del_str, raw_path = parts
        norm_path = _normalize_numstat_path(raw_path)
        if _is_ignored_lockfile(norm_path, ignored):
            continue

        files_changed += 1
        changed_paths.append(norm_path)
        if add_str == "-" or del_str == "-":
            binary_paths.add(norm_path)
        else:
            try:
                lines_added += int(add_str)
                lines_deleted += int(del_str)
            except ValueError:
                logger.warning("Unexpected numstat line %r in %s", line, valid_sha)

    lockfile_exclusions = _build_lockfile_exclusions(cfg.ignored_lockfiles)
    patch_proc = _run_git_cmd_bounded(
        [
            "show",
            "--first-parent",
            "--root",
            "--format=",
            "--patch",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            valid_sha,
            "--",
            *lockfile_exclusions,
        ],
        cwd=bare_repo_dir,
        timeout_s=cfg.diff_timeout_s,
        max_bytes=cfg.max_diff_bytes + _BOUNDED_DIFF_HEADROOM_BYTES,
    )
    if patch_proc.returncode != 0:
        return _status_result("missing_sha")

    filtered_diff = _filter_patch_sections(
        patch_proc.stdout,
        ignored_lockfiles=ignored,
        binary_paths=frozenset(binary_paths),
    )
    bounded_diff = _truncate_utf8_bytes(filtered_diff, cfg.max_diff_bytes)

    return {
        "incoming_diff": bounded_diff,
        "incoming_diff_status": "root_commit" if is_root else "ok",
        "files_changed": files_changed,
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "changed_paths": ",".join(changed_paths),
    }


def _clone_bare_repo(validated_url: str, target_dir: Path, timeout_s: float) -> bool:
    """Clone a repository bare into target_dir with strict shell=False and timeout."""
    proc = _run_git_cmd(
        ["clone", "--bare", "--", validated_url, str(target_dir)],
        cwd=None,
        timeout_s=timeout_s,
    )
    if proc.returncode != 0:
        logger.warning(
            "git clone --bare failed for %s: %s", _redact_url(validated_url), proc.stderr.strip()
        )
        return False
    return True


def _repo_checkpoint_path(checkpoint_dir: Path, repository: str, clone_url: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", repository).strip("._-")[:48].strip("._-") or "repo"
    digest = hashlib.sha256(f"{repository}|{clone_url}".encode()).hexdigest()[:12]
    filename = f"{slug}_{digest}.parquet"
    path = checkpoint_dir / filename
    if path.resolve().parent != checkpoint_dir.resolve():
        raise ValueError(f"Checkpoint path escaped checkpoint_dir: {filename!r}")
    return path


def _load_repo_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        cached_df = pd.read_parquet(path)
    except Exception as exc:
        logger.warning("Failed to read checkpoint %s, ignoring cache: %s", path, exc)
        return {}
    cached: dict[str, dict[str, Any]] = {}
    for row in cached_df.to_dict(orient="records"):
        sha = str(row.get("previous_commit_hash", "")).strip()
        if not sha:
            continue
        cached[sha] = {col: row.get(col) for col in _DIFF_COLUMNS}
    return cached


def _save_repo_checkpoint(path: Path, results_by_sha: dict[str, dict[str, Any]]) -> None:
    rows = [{"previous_commit_hash": sha, **vals} for sha, vals in sorted(results_by_sha.items())]
    if not rows:
        return
    ckpt_df = pd.DataFrame(rows)
    for col in ("files_changed", "lines_added", "lines_deleted"):
        ckpt_df[col] = ckpt_df[col].astype("int32")
    save_parquet(ckpt_df, path)


def _process_single_repo(
    repository: str,
    clone_url: str,
    row_shas: list[tuple[Any, str]],
    cfg: GitConfig,
    checkpoint_dir: Path | None,
) -> dict[Any, dict[str, Any]]:
    unique_shas = list(dict.fromkeys(sha for _, sha in row_shas))
    ckpt_path = (
        _repo_checkpoint_path(checkpoint_dir, repository, clone_url)
        if checkpoint_dir is not None
        else None
    )
    cached: dict[str, dict[str, Any]] = (
        _load_repo_checkpoint(ckpt_path) if ckpt_path is not None else {}
    )

    missing_shas = [sha for sha in unique_shas if sha not in cached]
    if not missing_shas:
        return {idx: cached[sha] for idx, sha in row_shas}

    # Pre-validate SHAs so malformed SHAs never trigger git calls
    valid_missing_shas: list[str] = []
    for sha in missing_shas:
        try:
            validate_commit_sha(sha)
            valid_missing_shas.append(sha)
        except ValueError as exc:
            logger.warning("Invalid commit SHA %r in repo %s: %s", sha, repository, exc)
            cached[sha] = _status_result("missing_sha")

    if valid_missing_shas:
        try:
            validated_url = validate_clone_url(clone_url, allow_local_repos=cfg.allow_local_repos)
        except ValueError as exc:
            logger.warning(
                "Rejected clone_url %r for repo %s: %s", _redact_url(clone_url), repository, exc
            )
            for sha in valid_missing_shas:
                cached[sha] = _status_result("clone_failed")
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="ci_pipeline_git_")
            try:
                bare_dir = Path(tmp_ctx.name) / "repo.git"
                try:
                    cloned = _clone_bare_repo(
                        validated_url, bare_dir, timeout_s=cfg.clone_timeout_s
                    )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    logger.warning("git clone failed/timed out for %s: %s", repository, exc)
                    cloned = False

                if not cloned:
                    for sha in valid_missing_shas:
                        cached[sha] = _status_result("clone_failed")
                else:
                    for sha in valid_missing_shas:
                        try:
                            cached[sha] = extract_commit_diff_and_stats(bare_dir, sha, cfg)
                        except (subprocess.TimeoutExpired, OSError) as exc:
                            logger.warning(
                                "git diff failed/timed out for %s@%s: %s", repository, sha, exc
                            )
                            cached[sha] = _status_result("clone_failed")
            finally:
                tmp_ctx.cleanup()

    if ckpt_path is not None:
        persistable = {
            sha: res
            for sha, res in cached.items()
            if res.get("incoming_diff_status") != "clone_failed"
        }
        if persistable:
            _save_repo_checkpoint(ckpt_path, persistable)

    return {idx: cached[sha] for idx, sha in row_shas}


def enrich_with_git_diffs(
    df: pd.DataFrame,
    cfg: GitConfig,
    checkpoint_dir: Path | None = None,
) -> pd.DataFrame:
    """Enrich DataFrame rows with prev~1..prev incoming_diff and numstat headers via bare clones."""
    out = df.copy()
    defaults: dict[str, Any] = {
        "incoming_diff": "",
        "incoming_diff_status": "skipped",
        "files_changed": 0,
        "lines_added": 0,
        "lines_deleted": 0,
        "changed_paths": "",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default

    if len(out) == 0:
        return out

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Group pending rows by (repository, clone_url)
    groups: dict[tuple[str, str], list[tuple[Any, str]]] = {}
    for idx, row in out.iterrows():
        status = str(row.get("incoming_diff_status", "") or "").strip()
        if status in _SKIP_STATUSES:
            continue
        repo = str(row.get("repository", "") or "").strip()
        raw_url = row.get("clone_url")
        url = "" if raw_url is None or pd.isna(raw_url) else str(raw_url).strip()
        sha = str(row.get("previous_commit_hash", "") or "").strip()
        groups.setdefault((repo, url), []).append((idx, sha))

    if not groups:
        return out

    merged_updates: dict[Any, dict[str, Any]] = {}
    max_workers = max(1, min(cfg.workers, len(groups)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _process_single_repo, repo, url, row_shas, cfg, checkpoint_dir
            ): (repo, url, row_shas)
            for (repo, url), row_shas in groups.items()
        }
        for future in as_completed(futures):
            repo, _url, row_shas = futures[future]
            try:
                repo_updates = future.result()
            except Exception as exc:
                logger.error("Unexpected failure enriching repo %s: %s", repo, exc)
                repo_updates = {idx: _status_result("clone_failed") for idx, _ in row_shas}
            merged_updates.update(repo_updates)

    for idx, res in merged_updates.items():
        for col in _DIFF_COLUMNS:
            out.at[idx, col] = res[col]

    for int_col in ("files_changed", "lines_added", "lines_deleted"):
        out[int_col] = out[int_col].astype("int32")
    for str_col in ("incoming_diff", "incoming_diff_status", "changed_paths"):
        out[str_col] = out[str_col].fillna("").astype(str)

    return out
