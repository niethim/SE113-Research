"""Shared pytest fixtures for offline unit, integration, and adversarial tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    RobertaConfig,
    RobertaForSequenceClassification,
    T5Config,
    T5ForConditionalGeneration,
)

from ci_pipeline.contracts import (
    PATCH_TAGS,
    FailureType,
    compute_record_id,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_JSONL_PATH = WORKSPACE_ROOT / "data" / "raw" / "samuelcolvin-pytest-pretty.json"
SAMPLE_PRETTY_JSON_PATH = WORKSPACE_ROOT / "data" / "raw" / "samuelcolvin-pytest-pretty.pretty.json"


def _write_synthetic_sample_json_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Generate a 20-record GitBug-Actions JSONL + pretty JSON pair when raw data is absent."""
    records: list[dict[str, Any]] = []
    for i in range(20):
        prev_sha = f"{i + 1:040x}"
        curr_sha = f"{i + 101:040x}"
        pass_run = [
            {
                "failed": False,
                "return_code": 0,
                "stdout": "3 passed in 0.12s\n",
                "stderr": "",
                "elapsed_time": 1.0,
                "build_tool": "pytest",
                "workflow_name": f"CI-{i}",
                "default_actions": False,
                "workflow": {"path": ".github/workflows/ci.yml", "type": "pytest"},
                "tests": [
                    {
                        "classname": "tests.test_simple",
                        "name": "test_add",
                        "time": 0.01,
                        "results": [{"result": "Passed", "message": "", "type": ""}],
                        "stdout": None,
                        "stderr": None,
                    }
                ],
            }
        ]
        actions_runs = [[], [], pass_run] if i == 0 else [pass_run, None, pass_run]
        records.append(
            {
                "repository": "samuelcolvin/pytest-pretty",
                "language": "python",
                "clone_url": "https://github.com/samuelcolvin/pytest-pretty.git",
                "collection_timestamp": "2026-11-04T02:02:15.386248+00:00Z",
                "commit_hash": curr_sha,
                "commit_message": f"commit {i}\n",
                "commit_timestamp": f"2023-01-{(i % 28) + 1:02d}T12:26:51+00:00Z",
                "previous_commit_hash": prev_sha,
                "previous_commit_message": f"previous commit {i}",
                "previous_commit_timestamp": f"2022-11-{(i % 28) + 1:02d}T10:03:44+00:00Z",
                "time_to_patch": "1 day, 0:00:00",
                "bug_patch": "",
                "bug_patch_file_extensions": [],
                "test_patch": "",
                "test_patch_file_extensions": [],
                "dependency_patch": "",
                "dependency_patch_file_extensions": [],
                "workflow_patch": "",
                "workflow_patch_file_extensions": [],
                "non_code_patch": "",
                "non_code_patch_file_extensions": [],
                "change_type": "NON_CODE_ONLY",
                "actions_runs": actions_runs,
                "strategy": "NORMAL_PASS",
                "issues": [],
                "failure_type": "PASS",
                "filter_status": "NON-FLAKY",
            }
        )
    jsonl_path = tmp_path / "sample.jsonl"
    pretty_path = tmp_path / "sample.pretty.json"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )
    pretty_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return jsonl_path, pretty_path


@pytest.fixture()
def sample_json_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Return local raw sample JSONL/pretty pair if present, else a clone-safe synthetic pair."""
    if SAMPLE_JSONL_PATH.exists() and SAMPLE_PRETTY_JSON_PATH.exists():
        return SAMPLE_JSONL_PATH, SAMPLE_PRETTY_JSON_PATH
    return _write_synthetic_sample_json_pair(tmp_path)


def _run_git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


@pytest.fixture()
def local_git_repo(tmp_path: Path) -> dict[str, Any]:
    """Create a local git repo with root, normal, lockfile, binary, unicode, and merge commits."""
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    _run_git(repo_dir, "init", "-b", "main")
    _run_git(repo_dir, "config", "user.name", "Test Author")
    _run_git(repo_dir, "config", "user.email", "test@example.com")

    # 1. Root commit
    (repo_dir / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    _run_git(repo_dir, "add", "app.py")
    _run_git(repo_dir, "commit", "-m", "initial root commit")
    root_sha = _run_git(repo_dir, "rev-parse", "HEAD")

    # 2. Normal code commit
    (repo_dir / "app.py").write_text("def add(a, b):\n    return a + b + 1\n", encoding="utf-8")
    _run_git(repo_dir, "add", "app.py")
    _run_git(repo_dir, "commit", "-m", "introduce off-by-one bug")
    normal_sha = _run_git(repo_dir, "rev-parse", "HEAD")

    # 3. Lockfile + source commit
    (repo_dir / "uv.lock").write_text("version = 1\n" + "pkg = 'x'\n" * 20, encoding="utf-8")
    (repo_dir / "utils.py").write_text("VALUE = 42\n", encoding="utf-8")
    _run_git(repo_dir, "add", "uv.lock", "utils.py")
    _run_git(repo_dir, "commit", "-m", "add lockfile and utils")
    lockfile_sha = _run_git(repo_dir, "rev-parse", "HEAD")

    # 4. Binary + unicode filename commit
    (repo_dir / "logo.bin").write_bytes(b"\x00\x01\x02\x03\xff\xfebinary")
    (repo_dir / "café_notes.txt").write_text("hello 🚀\n", encoding="utf-8")
    _run_git(repo_dir, "add", "logo.bin", "café_notes.txt")
    _run_git(repo_dir, "commit", "-m", "add binary asset and unicode file")
    binary_unicode_sha = _run_git(repo_dir, "rev-parse", "HEAD")

    # 5. Merge commit (two parents)
    _run_git(repo_dir, "checkout", "-b", "feature")
    (repo_dir / "feature.py").write_text("FEATURE = True\n", encoding="utf-8")
    _run_git(repo_dir, "add", "feature.py")
    _run_git(repo_dir, "commit", "-m", "add feature on branch")
    _run_git(repo_dir, "checkout", "main")
    (repo_dir / "main_only.py").write_text("MAIN = True\n", encoding="utf-8")
    _run_git(repo_dir, "add", "main_only.py")
    _run_git(repo_dir, "commit", "-m", "main branch change")
    _run_git(repo_dir, "merge", "--no-ff", "feature", "-m", "merge feature branch")
    merge_sha = _run_git(repo_dir, "rev-parse", "HEAD")

    return {
        "path": repo_dir,
        "url": str(repo_dir),
        "root_sha": root_sha,
        "normal_sha": normal_sha,
        "lockfile_sha": lockfile_sha,
        "binary_unicode_sha": binary_unicode_sha,
        "merge_sha": merge_sha,
    }


def _build_tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab_tokens = [
        "<pad>",
        "<s>",
        "</s>",
        "<unk>",
        "[LANG]",
        "[STATS]",
        "[PATHS]",
        "[MSG]",
        "[DIFF]",
        "[CI_STATUS]",
        "[CI_LOG]",
        "[NO_CI_LOG]",
        "[BUG_PATCH]",
        "[TEST_PATCH]",
        "[DEPENDENCY_PATCH]",
        "[WORKFLOW_PATCH]",
        "[NON_CODE_PATCH]",
        "python",
        "javascript",
        "PASS",
        "FAILED",
        "MISSING",
        "diff",
        "--git",
        "a/app.py",
        "b/app.py",
        "---",
        "+++",
        "@@",
        "-1,2",
        "+1,2",
        "def",
        "return",
        "error",
        "failed",
        "timeout",
        "dependency",
        "workflow",
        "pyproject.toml",
        "ci.yml",
        "fix",
        "bug",
        "test",
        "files=1",
        "+1",
        "-1",
    ]
    vocab = {tok: i for i, tok in enumerate(vocab_tokens)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )


@pytest.fixture()
def tiny_roberta_dir(tmp_path: Path) -> Path:
    """Save a tiny local RoBERTa-compatible classifier + tokenizer for fast offline tests."""
    out = tmp_path / "tiny_roberta"
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = _build_tiny_tokenizer()
    tokenizer.save_pretrained(out)
    cfg = RobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=514,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        num_labels=2,
    )
    model = RobertaForSequenceClassification(cfg)
    model.save_pretrained(out)
    return out


@pytest.fixture()
def tiny_t5_dir(tmp_path: Path) -> Path:
    """Save a tiny local T5 seq2seq model + tokenizer for fast offline patch generator tests."""
    out = tmp_path / "tiny_t5"
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = _build_tiny_tokenizer()
    tokenizer.save_pretrained(out)
    cfg = T5Config(
        vocab_size=len(tokenizer),
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=1,
        num_heads=2,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
    )
    model = T5ForConditionalGeneration(cfg)
    model.save_pretrained(out)
    return out


@pytest.fixture()
def synthetic_prepared_df() -> pd.DataFrame:
    """Synthetic multi-repo prepared DataFrame covering PASS and all TYPE_A..TYPE_E classes."""
    repos = [f"org/repo-{i}" for i in range(6)]
    failure_cycle = [
        FailureType.PASS,
        FailureType.TYPE_A,
        FailureType.TYPE_B,
        FailureType.TYPE_C,
        FailureType.TYPE_D,
        FailureType.TYPE_E,
    ]
    rows: list[dict[str, Any]] = []
    idx = 0
    for r_i, repo in enumerate(repos):
        for c_i in range(6):
            ft = failure_cycle[(r_i + c_i) % len(failure_cycle)]
            prev_sha = f"{idx:040x}"
            next_sha = f"{idx + 1000:040x}"
            failed = ft != FailureType.PASS
            bug_patch = ""
            test_patch = ""
            dep_patch = ""
            wf_patch = ""
            non_code_patch = ""
            if ft == FailureType.TYPE_A:
                bug_patch = (
                    "diff --git a/app.py b/app.py\n"
                    "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-return a - b\n+return a + b\n"
                )
            elif ft == FailureType.TYPE_B:
                dep_patch = (
                    "diff --git a/pyproject.toml b/pyproject.toml\n"
                    "--- a/pyproject.toml\n+++ b/pyproject.toml\n"
                    "@@ -1,1 +1,1 @@\n-foo==1.0\n+foo==2.0\n"
                )
            elif ft == FailureType.TYPE_C:
                wf_patch = (
                    "diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml\n"
                    "--- a/.github/workflows/ci.yml\n+++ b/.github/workflows/ci.yml\n"
                    "@@ -1,1 +1,1 @@\n-py37\n+py312\n"
                )
            elif ft == FailureType.TYPE_D:
                test_patch = (
                    "diff --git a/tests/test_app.py b/tests/test_app.py\n"
                    "--- a/tests/test_app.py\n+++ b/tests/test_app.py\n"
                    "@@ -1,1 +1,1 @@\n-timeout=1\n+timeout=10\n"
                )
            elif ft == FailureType.TYPE_E:
                bug_patch = (
                    "diff --git a/legacy.py b/legacy.py\n"
                    "--- a/legacy.py\n+++ b/legacy.py\n@@ -1,1 +1,1 @@\n-old()\n+new()\n"
                )
                non_code_patch = (
                    "diff --git a/README.md b/README.md\n"
                    "--- a/README.md\n+++ b/README.md\n@@ -1,1 +1,1 @@\n-v1\n+v2\n"
                )

            patch_parts = []
            for col, val in [
                ("bug_patch", bug_patch),
                ("test_patch", test_patch),
                ("dependency_patch", dep_patch),
                ("workflow_patch", wf_patch),
                ("non_code_patch", non_code_patch),
            ]:
                if val:
                    patch_parts.append(f"{PATCH_TAGS[col]}\n{val.strip()}")

            rows.append(
                {
                    "record_id": compute_record_id(repo, prev_sha, next_sha),
                    "repository": repo,
                    "language": "python" if r_i % 2 == 0 else "javascript",
                    "clone_url": f"https://github.com/{repo}.git",
                    "previous_commit_hash": prev_sha,
                    "previous_commit_message": f"commit {idx} touching {ft.value.lower()}",
                    "previous_commit_timestamp": f"2024-01-{(idx % 28) + 1:02d}T10:00:00+00:00",
                    "incoming_diff": (
                        "diff --git a/app.py b/app.py\n"
                        f"--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-x = {idx}\n+x = {idx + 1}\n"
                    ),
                    "incoming_diff_status": "ok",
                    "files_changed": 1,
                    "lines_added": 1,
                    "lines_deleted": 1,
                    "changed_paths": "app.py",
                    "act0_present": True,
                    "act0_failed": failed,
                    "act0_return_code": 1 if failed else 0,
                    "act0_stdout": f"pytest error failed {ft.value}" if failed else "3 passed",
                    "act0_stderr": "timeout" if ft == FailureType.TYPE_D else "",
                    "act0_test_summary": f"test_case FAILED: {ft.value}" if failed else "",
                    "failure_type": ft.value,
                    "filter_status": "FLAKY" if ft == FailureType.TYPE_D else "NON-FLAKY",
                    "bug_patch": bug_patch,
                    "test_patch": test_patch,
                    "dependency_patch": dep_patch,
                    "workflow_patch": wf_patch,
                    "non_code_patch": non_code_patch,
                    "target_tagged_patch": "\n".join(patch_parts),
                }
            )
            idx += 1
    return pd.DataFrame(rows)
