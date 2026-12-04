"""Tier 1 unit, security, and stress tests for ci_pipeline.io.git_extractor."""

from __future__ import annotations

import ast
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ci_pipeline.contracts import GitConfig
from ci_pipeline.io import git_extractor
from ci_pipeline.io.git_extractor import (
    _BOUNDED_DIFF_HEADROOM_BYTES,
    _GIT_BASE_CMD,
    _build_lockfile_exclusions,
    _git_env,
    _repo_checkpoint_path,
    _run_git_cmd_bounded,
    enrich_with_git_diffs,
    extract_commit_diff_and_stats,
    validate_clone_url,
    validate_commit_sha,
)


class TestSecurityValidation:
    @pytest.mark.parametrize(
        "url",
        [
            "https://github.com/samuelcolvin/pytest-pretty.git",
            "http://example.com/org/repo.git",
        ],
    )
    def test_validate_clone_url_accepts_https_http(self, url: str) -> None:
        assert validate_clone_url(url) == url

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "--upload-pack=touch /tmp/pwn",
            "-u/bin/sh",
            "ext::sh -c id",
            "EXT::sh -c id",
            "fd::0",
            "ssh://git@github.com/org/repo.git",
            "git://github.com/org/repo.git",
            "file:///etc/passwd",
            "https://github.com/org/repo.git\n--evil",
            "https://github.com/org/repo.git; rm -rf /",
            "https://github.com/org/repo.git --upload-pack=x",
        ],
    )
    def test_validate_clone_url_rejects_malicious_or_disallowed(self, bad_url: str) -> None:
        with pytest.raises(ValueError):
            validate_clone_url(bad_url, allow_local_repos=False)

    def test_validate_clone_url_local_repo_rules(
        self, local_git_repo: dict[str, Any], tmp_path: Path
    ) -> None:
        repo_path = local_git_repo["path"]
        with pytest.raises(ValueError):
            validate_clone_url(str(repo_path), allow_local_repos=False)

        assert validate_clone_url(str(repo_path), allow_local_repos=True)
        assert validate_clone_url(f"file://{repo_path}", allow_local_repos=True)

        # Even with allow_local_repos=True, reject non-repo files and dangerous schemes
        regular_file = tmp_path / "secret.txt"
        regular_file.write_text("nope", encoding="utf-8")
        with pytest.raises(ValueError):
            validate_clone_url(str(regular_file), allow_local_repos=True)
        with pytest.raises(ValueError):
            validate_clone_url(f"file://{regular_file}", allow_local_repos=True)
        with pytest.raises(ValueError):
            validate_clone_url("ext::sh -c id", allow_local_repos=True)
        with pytest.raises(ValueError):
            validate_clone_url("--upload-pack=evil", allow_local_repos=True)

    @pytest.mark.parametrize(
        "sha",
        ["abcdef1", "0123456789abcdef0123456789abcdef01234567", "ABCDEF12"],
    )
    def test_validate_commit_sha_valid(self, sha: str) -> None:
        assert validate_commit_sha(sha) == sha

    @pytest.mark.parametrize(
        "bad_sha",
        [
            "",
            "abc123",
            "a" * 41,
            "HEAD~1",
            "main",
            "; rm -rf /",
            "--all",
            "abcdef1\n",
            "abcdef1 && id",
            "zzzzzzz",
        ],
    )
    def test_validate_commit_sha_rejects_invalid(self, bad_sha: str) -> None:
        with pytest.raises(ValueError):
            validate_commit_sha(bad_sha)

    def test_no_shell_true_in_git_extractor_source(self) -> None:
        src_path = Path(git_extractor.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell":
                        assert isinstance(kw.value, ast.Constant) and kw.value.value is False


class TestExtractCommitDiffAndStats:
    def test_all_commit_types_on_local_git_repo(self, local_git_repo: dict[str, Any]) -> None:
        repo_path = local_git_repo["path"]
        cfg = GitConfig(allow_local_repos=True)

        # 1. Root commit
        root_res = extract_commit_diff_and_stats(repo_path, local_git_repo["root_sha"], cfg)
        assert root_res["incoming_diff_status"] == "root_commit"
        assert root_res["files_changed"] == 1
        assert root_res["lines_added"] == 2
        assert root_res["lines_deleted"] == 0
        assert root_res["changed_paths"] == "app.py"
        assert "def add(a, b):" in root_res["incoming_diff"]

        # 2. Normal commit
        normal_res = extract_commit_diff_and_stats(repo_path, local_git_repo["normal_sha"], cfg)
        assert normal_res["incoming_diff_status"] == "ok"
        assert normal_res["files_changed"] == 1
        assert normal_res["lines_added"] == 1
        assert normal_res["lines_deleted"] == 1
        assert normal_res["changed_paths"] == "app.py"
        assert "-    return a + b" in normal_res["incoming_diff"]
        assert "+    return a + b + 1" in normal_res["incoming_diff"]

        # 3. Lockfile + source commit (uv.lock filtered from diff & stats)
        lock_res = extract_commit_diff_and_stats(repo_path, local_git_repo["lockfile_sha"], cfg)
        assert lock_res["incoming_diff_status"] == "ok"
        assert lock_res["files_changed"] == 1
        assert lock_res["lines_added"] == 1
        assert lock_res["lines_deleted"] == 0
        assert lock_res["changed_paths"] == "utils.py"
        assert "uv.lock" not in lock_res["incoming_diff"]
        assert "VALUE = 42" in lock_res["incoming_diff"]

        # 4. Binary + unicode commit
        bin_res = extract_commit_diff_and_stats(
            repo_path, local_git_repo["binary_unicode_sha"], cfg
        )
        assert bin_res["incoming_diff_status"] == "ok"
        assert bin_res["files_changed"] == 2
        assert bin_res["lines_added"] == 1
        assert bin_res["lines_deleted"] == 0
        assert "café_notes.txt" in bin_res["changed_paths"]
        assert "logo.bin" in bin_res["changed_paths"]
        assert "hello 🚀" in bin_res["incoming_diff"]
        assert "logo.bin" not in bin_res["incoming_diff"]

        # 5. Merge commit (--first-parent)
        merge_res = extract_commit_diff_and_stats(repo_path, local_git_repo["merge_sha"], cfg)
        assert merge_res["incoming_diff_status"] == "ok"
        assert merge_res["files_changed"] == 1
        assert merge_res["changed_paths"] == "feature.py"
        assert "FEATURE = True" in merge_res["incoming_diff"]

        # 6. Missing SHA
        missing_res = extract_commit_diff_and_stats(repo_path, "deadbeef" * 5, cfg)
        assert missing_res["incoming_diff_status"] == "missing_sha"
        assert missing_res["incoming_diff"] == ""
        assert missing_res["files_changed"] == 0

    def test_max_diff_bytes_utf8_safe_truncation(self, tmp_path: Path) -> None:
        repo_dir = tmp_path / "big_utf8_repo"
        repo_dir.mkdir()
        for cmd in (
            ["git", "init", "-b", "main"],
            ["git", "config", "user.name", "Test"],
            ["git", "config", "user.email", "t@example.com"],
        ):
            subprocess.run(cmd, cwd=repo_dir, check=True, capture_output=True)
        (repo_dir / "emoji.txt").write_text("🚀" * 1000 + "\n", encoding="utf-8")
        subprocess.run(["git", "add", "emoji.txt"], cwd=repo_dir, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "emoji commit"], cwd=repo_dir, check=True, capture_output=True
        )
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
        ).stdout.strip()

        cfg = GitConfig(allow_local_repos=True, max_diff_bytes=1024)
        res = extract_commit_diff_and_stats(repo_dir, sha, cfg)
        encoded = res["incoming_diff"].encode("utf-8", errors="strict")
        assert len(encoded) <= 1024

    def test_lockfile_only_commit_and_diff_timeout(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        repo_dir = tmp_path / "lock_only_repo"
        repo_dir.mkdir()
        for cmd in (
            ["git", "init", "-b", "main"],
            ["git", "config", "user.name", "Test"],
            ["git", "config", "user.email", "t@example.com"],
        ):
            subprocess.run(cmd, cwd=repo_dir, check=True, capture_output=True)
        (repo_dir / "package-lock.json").write_text('{"lockfileVersion": 3}\n', encoding="utf-8")
        subprocess.run(
            ["git", "add", "package-lock.json"], cwd=repo_dir, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "commit", "-m", "lockfile only"], cwd=repo_dir, check=True, capture_output=True
        )
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
        ).stdout.strip()

        cfg = GitConfig(allow_local_repos=True)
        res = extract_commit_diff_and_stats(repo_dir, sha, cfg)
        assert res["incoming_diff_status"] == "root_commit"
        assert res["files_changed"] == 0
        assert res["lines_added"] == 0
        assert res["lines_deleted"] == 0
        assert res["changed_paths"] == ""
        assert res["incoming_diff"] == ""

        # Simulate diff timeout during enrich_with_git_diffs
        def _timeout_diff(*args: Any, **kwargs: Any) -> Any:
            raise subprocess.TimeoutExpired(cmd=["git", "show"], timeout=0.1)

        monkeypatch.setattr(git_extractor, "extract_commit_diff_and_stats", _timeout_diff)
        df = pd.DataFrame(
            [
                {
                    "repository": "local/lock",
                    "clone_url": str(repo_dir),
                    "previous_commit_hash": sha,
                    "incoming_diff_status": "skipped",
                }
            ]
        )
        out = enrich_with_git_diffs(df, cfg)
        assert out.loc[0, "incoming_diff_status"] == "clone_failed"


class TestEnrichWithGitDiffs:
    def test_parallel_extraction_idempotency_and_checkpoint_reuse(
        self,
        local_git_repo: dict[str, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        df = pd.DataFrame(
            [
                {
                    "repository": "local/sample",
                    "clone_url": local_git_repo["url"],
                    "previous_commit_hash": local_git_repo["root_sha"],
                    "incoming_diff": "",
                    "incoming_diff_status": "skipped",
                    "files_changed": 0,
                    "lines_added": 0,
                    "lines_deleted": 0,
                    "changed_paths": "",
                },
                {
                    "repository": "local/sample",
                    "clone_url": local_git_repo["url"],
                    "previous_commit_hash": local_git_repo["normal_sha"],
                    "incoming_diff": "",
                    "incoming_diff_status": "skipped",
                    "files_changed": 0,
                    "lines_added": 0,
                    "lines_deleted": 0,
                    "changed_paths": "",
                },
                {
                    "repository": "local/sample",
                    "clone_url": local_git_repo["url"],
                    "previous_commit_hash": "f" * 40,
                    "incoming_diff": "",
                    "incoming_diff_status": "skipped",
                    "files_changed": 0,
                    "lines_added": 0,
                    "lines_deleted": 0,
                    "changed_paths": "",
                },
                {
                    "repository": "already/done",
                    "clone_url": "ext::sh -c should_never_run",
                    "previous_commit_hash": "a" * 40,
                    "incoming_diff": "precomputed diff",
                    "incoming_diff_status": "precomputed",
                    "files_changed": 3,
                    "lines_added": 10,
                    "lines_deleted": 2,
                    "changed_paths": "x.py",
                },
            ]
        )

        ckpt_dir = tmp_path / "checkpoints"
        cfg = GitConfig(workers=2, allow_local_repos=True)

        first = enrich_with_git_diffs(df, cfg, checkpoint_dir=ckpt_dir)
        assert list(first["incoming_diff_status"]) == [
            "root_commit",
            "ok",
            "missing_sha",
            "precomputed",
        ]
        assert first.loc[3, "incoming_diff"] == "precomputed diff"
        assert list(ckpt_dir.glob("*.parquet"))

        # Re-running on already enriched df skips everything without cloning
        def _forbid_clone(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Should not clone on idempotent rerun or cached checkpoint!")

        monkeypatch.setattr(git_extractor, "_clone_bare_repo", _forbid_clone)

        idempotent = enrich_with_git_diffs(first, cfg, checkpoint_dir=ckpt_dir)
        pd.testing.assert_frame_equal(first, idempotent)

        # Re-running on original unenriched df with warm checkpoint dir also avoids cloning!
        from_ckpt = enrich_with_git_diffs(df, cfg, checkpoint_dir=ckpt_dir)
        pd.testing.assert_frame_equal(first, from_ckpt)

    def test_mixed_bad_url_timeout_and_valid_repo_with_zero_leaked_temp_dirs(
        self,
        local_git_repo: dict[str, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Isolate temp directory so we can verify zero leaked temp folders
        isolated_tmp = tmp_path / "temp_root"
        isolated_tmp.mkdir()
        monkeypatch.setenv("TMPDIR", str(isolated_tmp))
        monkeypatch.setattr("tempfile.tempdir", str(isolated_tmp))

        real_run = subprocess.run

        def _timeout_for_hung_repo(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            if any("hung-repo.git" in str(part) for part in cmd):
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 0.2))
            return real_run(cmd, *args, **kwargs)

        monkeypatch.setattr(git_extractor.subprocess, "run", _timeout_for_hung_repo)

        df = pd.DataFrame(
            [
                {
                    "repository": "local/good",
                    "clone_url": local_git_repo["url"],
                    "previous_commit_hash": local_git_repo["normal_sha"],
                    "incoming_diff_status": "skipped",
                },
                {
                    "repository": "evil/inject",
                    "clone_url": "ext::sh -c pwn",
                    "previous_commit_hash": "a" * 40,
                    "incoming_diff_status": "skipped",
                },
                {
                    "repository": "remote/hung",
                    "clone_url": "https://example.com/remote/hung-repo.git",
                    "previous_commit_hash": "b" * 40,
                    "incoming_diff_status": "skipped",
                },
                {
                    "repository": "local/good",
                    "clone_url": local_git_repo["url"],
                    "previous_commit_hash": "; rm -rf /",
                    "incoming_diff_status": "skipped",
                },
            ]
        )

        cfg = GitConfig(workers=2, clone_timeout_s=0.2, diff_timeout_s=5.0, allow_local_repos=True)
        out = enrich_with_git_diffs(df, cfg)

        assert out.loc[0, "incoming_diff_status"] == "ok"
        assert "+    return a + b + 1" in out.loc[0, "incoming_diff"]
        assert out.loc[1, "incoming_diff_status"] == "clone_failed"
        assert out.loc[2, "incoming_diff_status"] == "clone_failed"
        assert out.loc[3, "incoming_diff_status"] == "missing_sha"

        # Zero leaked temporary clone directories
        assert list(isolated_tmp.iterdir()) == []


class TestStage6Remediation:
    def test_bounded_streaming_caps_ram_on_multi_mb_diff(
        self,
        local_git_repo: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        repo_path = local_git_repo["path"]
        # Add a 3 MB commit on top of local_git_repo
        big_file = repo_path / "huge_payload.txt"
        line = "A" * 100 + "🚀\n"
        big_file.write_text(line * 30_000, encoding="utf-8")  # > 3 MB
        subprocess.run(["git", "add", "huge_payload.txt"], cwd=repo_path, check=True)
        subprocess.run(
            ["git", "commit", "-m", "add 3MB file"],
            cwd=repo_path,
            check=True,
            capture_output=True,
        )
        big_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        captured_byte_lens: list[int] = []
        real_bounded = _run_git_cmd_bounded

        def _spy_bounded(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            res = real_bounded(*args, **kwargs)
            captured_byte_lens.append(len(res.stdout.encode("utf-8")))
            return res

        monkeypatch.setattr(git_extractor, "_run_git_cmd_bounded", _spy_bounded)

        cfg = GitConfig(allow_local_repos=True, max_diff_bytes=4096)
        res = extract_commit_diff_and_stats(repo_path, big_sha, cfg)

        assert res["incoming_diff_status"] == "ok"
        assert res["files_changed"] == 1
        assert res["changed_paths"] == "huge_payload.txt"
        encoded = res["incoming_diff"].encode("utf-8", errors="strict")
        assert 0 < len(encoded) <= 4096
        assert len(captured_byte_lens) == 1
        # Strictly capped well below the 3 MB diff size
        assert captured_byte_lens[0] <= 4096 + _BOUNDED_DIFF_HEADROOM_BYTES
        assert captured_byte_lens[0] < 200_000

    def test_bounded_streaming_timeout_with_zero_output(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        real_popen = subprocess.Popen

        def _sleeping_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            return real_popen(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                stdout=kwargs.get("stdout"),
                stderr=kwargs.get("stderr"),
                shell=False,
            )

        monkeypatch.setattr(git_extractor.subprocess, "Popen", _sleeping_popen)

        with pytest.raises(subprocess.TimeoutExpired):
            _run_git_cmd_bounded(["status"], cwd=tmp_path, timeout_s=0.15, max_bytes=4096)

    def test_lockfile_pathspec_exclusions_passed_to_git_show(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Unit check on pathspec builder filtering unsafe names
        exclusions = _build_lockfile_exclusions(
            ["uv.lock", "../evil", "*.py", "-bad", "sub/file.lock", "package-lock.json", "uv.lock"]
        )
        assert exclusions == [
            ":(exclude)uv.lock",
            ":(glob,exclude)**/uv.lock",
            ":(exclude)package-lock.json",
            ":(glob,exclude)**/package-lock.json",
        ]

        # Integration check: 2 MB lockfile (both root & nested) must be excluded by git
        # before streaming so a small source file after it is NOT starved by max_diff_bytes!
        repo_dir = tmp_path / "lock_excl_repo"
        repo_dir.mkdir()
        for cmd in (
            ["git", "init", "-b", "main"],
            ["git", "config", "user.name", "Test"],
            ["git", "config", "user.email", "t@example.com"],
        ):
            subprocess.run(cmd, cwd=repo_dir, check=True, capture_output=True)
        (repo_dir / "a_first").mkdir()
        (repo_dir / "a_first" / "uv.lock").write_text("pkg = 'x'\n" * 200_000, encoding="utf-8")
        (repo_dir / "uv.lock").write_text("root = 'y'\n" * 50_000, encoding="utf-8")
        (repo_dir / "z_app.py").write_text("RESULT = 'visible_after_lockfile'\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
        subprocess.run(
            ["git", "commit", "-m", "huge lockfile and small code"],
            cwd=repo_dir,
            check=True,
            capture_output=True,
        )
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        recorded_args: list[list[str]] = []
        real_bounded = _run_git_cmd_bounded

        def _spy_bounded(args: list[str], *a: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
            recorded_args.append(list(args))
            return real_bounded(args, *a, **kw)

        monkeypatch.setattr(git_extractor, "_run_git_cmd_bounded", _spy_bounded)

        cfg = GitConfig(allow_local_repos=True, max_diff_bytes=4096)
        res = extract_commit_diff_and_stats(repo_dir, sha, cfg)

        assert res["incoming_diff_status"] == "root_commit"
        assert res["files_changed"] == 1
        assert res["changed_paths"] == "z_app.py"
        assert "RESULT = 'visible_after_lockfile'" in res["incoming_diff"]
        assert "uv.lock" not in res["incoming_diff"]

        assert len(recorded_args) == 1
        patch_args = recorded_args[0]
        assert "--no-ext-diff" in patch_args
        assert "--no-textconv" in patch_args
        sep_idx = patch_args.index("--")
        pathspecs = patch_args[sep_idx + 1 :]
        assert ":(exclude)uv.lock" in pathspecs
        assert ":(glob,exclude)**/uv.lock" in pathspecs

    @pytest.mark.parametrize(
        "cred_url",
        [
            "https://user:secret_token@github.com/org/repo.git",
            "http://secret_token@github.com/org/repo.git",
            "https://user:secret_token@github.com/org/repo.git; rm -rf /",
            "https://user:secret_token@github.com/org/repo.git\n--evil",
        ],
    )
    def test_credentialed_url_rejected_without_leaking_secret(
        self,
        cred_url: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with pytest.raises(ValueError) as exc_info:
            validate_clone_url(cred_url, allow_local_repos=False)
        assert "secret_token" not in str(exc_info.value)

        df = pd.DataFrame(
            [
                {
                    "repository": "org/cred-leak",
                    "clone_url": cred_url,
                    "previous_commit_hash": "a" * 40,
                    "incoming_diff_status": "skipped",
                }
            ]
        )
        with caplog.at_level(logging.WARNING, logger="ci_pipeline.io.git_extractor"):
            out = enrich_with_git_diffs(df, GitConfig(allow_local_repos=False))
        assert out.loc[0, "incoming_diff_status"] == "clone_failed"
        assert "secret_token" not in caplog.text

    @pytest.mark.parametrize(
        "repo_name",
        ["..", "...", ".hidden", "../../../etc/passwd", "--leading-dash--"],
    )
    def test_repo_checkpoint_path_sanitizes_dots_and_stays_inside_dir(
        self,
        tmp_path: Path,
        repo_name: str,
    ) -> None:
        ckpt_dir = tmp_path / "ckpts"
        ckpt_dir.mkdir()
        path = _repo_checkpoint_path(ckpt_dir, repo_name, "https://github.com/org/repo.git")
        assert not path.name.startswith(".")
        assert not path.name.startswith("-")
        assert path.resolve().parent == ckpt_dir.resolve()

    def test_git_env_scrubs_dangerous_vars_and_hardens_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for var in (
            "GIT_ASKPASS",
            "SSH_ASKPASS",
            "GIT_ALLOW_PROTOCOL",
            "GIT_EXTERNAL_DIFF",
            "GIT_CONFIG_PARAMETERS",
        ):
            monkeypatch.setenv(var, "/tmp/evil_hook")

        env = _git_env()
        for var in (
            "GIT_ASKPASS",
            "SSH_ASKPASS",
            "GIT_ALLOW_PROTOCOL",
            "GIT_EXTERNAL_DIFF",
            "GIT_CONFIG_PARAMETERS",
        ):
            assert var not in env

        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
        assert env["GIT_CONFIG_NOSYSTEM"] == "1"

        # Verify hardened base command flags
        base_str = " ".join(_GIT_BASE_CMD)
        assert "-c protocol.ext.allow=never" in base_str
        assert "-c core.hooksPath=/dev/null" in base_str
        assert "-c core.fsmonitor=false" in base_str
        assert "-c credential.helper=" in base_str
        assert "-c core.quotepath=false" in base_str
