"""Strictly leak-free prev_commit (T1) repository file retriever for LogSage E3."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_PATH_TOKEN_RE = re.compile(
    r"(?:[\w.\-]+/)+[\w.\-]+\.(?:py|go|rs|cs|java|js|ts|tsx|jsx|cpp|cc|h|hpp|yml|yaml|toml|json|xml|txt|cfg|mod)"
)

_MANIFEST_HINTS: tuple[str, ...] = (
    "Cargo.toml",
    "go.mod",
    "pyproject.toml",
    "requirements.txt",
    "package.json",
    "pom.xml",
    "build.gradle",
)


def extract_candidate_paths(
    changed_paths: str,
    ci_log: str,
    suspect_files: list[str] | None = None,
) -> list[str]:
    """Collect deduplicated candidate file paths from RCA suspect_files, CI log, and changed_paths."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        clean = p.strip().lstrip("./").lstrip("/")
        if clean.startswith(("a/", "b/")):
            clean = clean[2:]
        if clean and clean not in seen and ".." not in clean:
            seen.add(clean)
            ordered.append(clean)

    for p in suspect_files or []:
        _add(p)
    for m in _PATH_TOKEN_RE.findall(ci_log or ""):
        _add(m)
    for p in (changed_paths or "").split(","):
        _add(p)
    return ordered


def ensure_bare_clone(clone_url: str, cache_dir: Path, repo_slug: str) -> Path | None:
    """Bare-clone a public repository once into cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", repo_slug)
    bare_dir = cache_dir / f"{safe_slug}.git"
    if bare_dir.exists():
        return bare_dir
    proc = subprocess.run(
        ["git", "clone", "--bare", "--quiet", clone_url, str(bare_dir)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    return bare_dir if proc.returncode == 0 else None


def retrieve_prev_commit_context(
    bare_dir: Path | None,
    prev_sha: str,
    candidate_paths: list[str],
    predicted_type: str = "",
    max_total_chars: int = 5000,
    max_per_file_chars: int = 2000,
) -> str:
    """Read file contents strictly at prev_sha (T1) via `git show <prev_sha>:<path>`."""
    if bare_dir is None or not bare_dir.exists() or not prev_sha:
        return ""

    # List files present at prev_sha so we can match workflow/manifest files safely
    ls_proc = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", prev_sha],
        cwd=bare_dir,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if ls_proc.returncode != 0:
        return ""
    all_files = [ln.strip() for ln in ls_proc.stdout.splitlines() if ln.strip()]
    all_file_set = set(all_files)

    targets: list[str] = []
    seen: set[str] = set()

    def _add_if_exists(p: str) -> None:
        if p in all_file_set and p not in seen:
            seen.add(p)
            targets.append(p)
        else:
            # Suffix match (e.g., stack trace gave relative path inside subdir)
            for f in all_files:
                if f.endswith("/" + p) and f not in seen:
                    seen.add(f)
                    targets.append(f)
                    break

    for p in candidate_paths:
        _add_if_exists(p)

    # Type-aware fallback: workflow YAML for TYPE_C, dependency manifests for TYPE_B
    if predicted_type == "TYPE_C":
        for f in all_files:
            if f.startswith(".github/workflows/") and f.endswith((".yml", ".yaml")):
                _add_if_exists(f)
    elif predicted_type == "TYPE_B":
        for f in all_files:
            if Path(f).name in _MANIFEST_HINTS:
                _add_if_exists(f)

    blocks: list[str] = []
    used = 0
    for path in targets[:5]:
        if used >= max_total_chars:
            break
        show_proc = subprocess.run(
            ["git", "show", f"{prev_sha}:{path}"],
            cwd=bare_dir,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
            check=False,
        )
        if show_proc.returncode != 0 or not show_proc.stdout.strip():
            continue
        budget = min(max_per_file_chars, max_total_chars - used)
        snippet = show_proc.stdout[:budget]
        block = f"=== FILE AT prev_commit: {path} ===\n{snippet}"
        blocks.append(block)
        used += len(block)

    return "\n\n".join(blocks)
