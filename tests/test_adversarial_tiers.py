"""Adversarial QA verification suite covering Tier 2 hygiene, Tier 3 parity, and Tier 4 stress."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from pydantic import ValidationError
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    RobertaForSequenceClassification,
    T5ForConditionalGeneration,
)

from ci_pipeline.contracts import (
    PATCH_COLUMNS,
    FormatConfig,
    GitConfig,
    PipelineConfig,
    Stage1TrainConfig,
    Stage2ClfTrainConfig,
    Stage2PatchTrainConfig,
)
from ci_pipeline.data.formatter import (
    extract_prioritized_ci_log,
    format_stage1_series,
    format_stage2_series,
    parse_tagged_patches,
)
from ci_pipeline.eval.metrics import is_valid_unified_diff
from ci_pipeline.io import git_extractor
from ci_pipeline.io.git_extractor import (
    enrich_with_git_diffs,
    validate_clone_url,
    validate_commit_sha,
)
from ci_pipeline.io.loader import (
    extract_act0_fields,
    normalize_to_prepared_df,
    parse_nested_cell,
)
from ci_pipeline.models import runtime as runtime_mod
from ci_pipeline.models.runtime import resolve_device_profile, run_with_oom_backoff
from ci_pipeline.models.stage1 import predict_stage1, train_stage1
from ci_pipeline.models.stage2_clf import predict_stage2_clf, train_stage2_clf
from ci_pipeline.models.stage2_patch import predict_stage2_patch, train_stage2_patch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = WORKSPACE_ROOT / "src" / "ci_pipeline"
TESTS_ROOT = WORKSPACE_ROOT / "tests"
DEFAULT_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "default.yaml"
UV_LOCK_PATH = WORKSPACE_ROOT / "uv.lock"

VRAM_BUDGET_BYTES = int(3.5 * (1024**3))


def _snapshot_dir_hashes(directory: Path) -> dict[str, str]:
    """Return {relative_path: sha256_hex} for all files inside directory."""
    snapshot: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(directory))
            snapshot[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


# ---------------------------------------------------------------------------
# T2-05: Resource Hygiene (Zero leaked temporary bare-clone directories)
# ---------------------------------------------------------------------------


def test_t2_05_resource_hygiene_no_leaked_temp_dirs(
    local_git_repo: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel git extraction cleans up all temp bare-clone dirs on success and mid-batch error."""
    isolated_tmp = tmp_path / "isolated_tmp"
    isolated_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(isolated_tmp))

    df = pd.DataFrame(
        [
            {
                "record_id": "r1",
                "repository": "local/good-repo",
                "clone_url": local_git_repo["url"],
                "previous_commit_hash": local_git_repo["normal_sha"],
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "r2",
                "repository": "local/good-repo",
                "clone_url": local_git_repo["url"],
                "previous_commit_hash": "deadbeef" * 5,
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "r3",
                "repository": "local/missing-repo",
                "clone_url": str(tmp_path / "nonexistent_repo"),
                "previous_commit_hash": "abcdef1234567890",
                "incoming_diff_status": "skipped",
            },
        ]
    )

    cfg = GitConfig(workers=2, clone_timeout_s=10.0, diff_timeout_s=10.0, allow_local_repos=True)
    enriched = enrich_with_git_diffs(df, cfg)

    assert enriched.loc[0, "incoming_diff_status"] == "ok"
    assert enriched.loc[1, "incoming_diff_status"] == "missing_sha"
    assert enriched.loc[2, "incoming_diff_status"] == "clone_failed"

    leaked = list(isolated_tmp.glob("ci_pipeline_git_*"))
    assert leaked == [], f"Leaked temporary git clone directories: {leaked}"


# ---------------------------------------------------------------------------
# T3-01: Config & Lockfile Parity
# ---------------------------------------------------------------------------


def test_t3_01_config_and_lockfile_parity(tmp_path: Path) -> None:
    """configs/default.yaml validates cleanly, enforces 4GB defaults, and forbids extra keys."""
    assert DEFAULT_CONFIG_PATH.is_file()
    assert UV_LOCK_PATH.is_file()
    assert UV_LOCK_PATH.stat().st_size > 0

    cfg = PipelineConfig.from_yaml(DEFAULT_CONFIG_PATH)
    assert cfg.seed == 42
    assert cfg.git.allow_local_repos is False
    assert cfg.stage1.batch_size == 2
    assert cfg.stage1.grad_accum_steps == 8
    assert cfg.stage1.fp16 == "auto"
    assert cfg.stage1.gradient_checkpointing is True
    assert cfg.stage2_clf.class_weights == "balanced"
    assert cfg.stage2_clf.gradient_checkpointing is True
    assert cfg.stage2_patch.num_beams == 2
    assert cfg.stage2_patch.gradient_checkpointing is True

    # Top-level unknown key rejected
    bad_top = tmp_path / "bad_top.yaml"
    bad_top.write_text("seed: 42\nunexpected_top_key: true\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        PipelineConfig.from_yaml(bad_top)

    # Nested unknown keys rejected across every sub-config section
    for section in ("git", "ingest", "format", "split", "stage1", "stage2_clf", "stage2_patch"):
        bad_nested = tmp_path / f"bad_{section}.yaml"
        bad_nested.write_text(f"{section}:\n  forbid_me_key: 123\n", encoding="utf-8")
        with pytest.raises(ValidationError):
            PipelineConfig.from_yaml(bad_nested)


# ---------------------------------------------------------------------------
# T3-02: Security Boundary (Git Subprocess & Static AST Audit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malicious_url",
    [
        "ext::sh -c id",
        "EXT::sh -c touch /tmp/pwned",
        "--upload-pack=evil",
        " --config=core.sshCommand=evil",
        "file:///etc/passwd",
        "fd::1/repo",
        "ssh://git@evil.example/repo.git",
        "https://github.com/org/repo.git;rm -rf /",
        "https://github.com/org/repo.git$(id)",
        "https://github.com/org/repo.git\n--upload-pack=evil",
    ],
)
def test_t3_02_malicious_clone_urls_rejected(malicious_url: str) -> None:
    """Malicious git clone URLs are rejected before any subprocess invocation."""
    with pytest.raises(ValueError):
        validate_clone_url(malicious_url, allow_local_repos=False)


@pytest.mark.parametrize(
    "malformed_sha",
    [
        "; rm -rf /",
        "HEAD~1",
        "--all",
        "--upload-pack=evil",
        "abc123",  # < 7 chars
        "g" * 40,  # non-hex
        "a" * 41,  # > 40 chars
        "",
    ],
)
def test_t3_02_malformed_commit_shas_rejected(malformed_sha: str) -> None:
    """Malformed commit SHAs are rejected strictly by hex regex."""
    with pytest.raises(ValueError):
        validate_commit_sha(malformed_sha)


def test_t3_02_enrich_blocks_malicious_inputs_before_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """enrich_with_git_diffs rejects malicious URLs & SHAs without ever calling subprocess.run."""

    def _forbid_subprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"subprocess.run should never be called: args={args!r}")

    monkeypatch.setattr(git_extractor.subprocess, "run", _forbid_subprocess)

    df = pd.DataFrame(
        [
            {
                "record_id": "bad_url_1",
                "repository": "evil/ext",
                "clone_url": "ext::sh -c id",
                "previous_commit_hash": "a" * 40,
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "bad_url_2",
                "repository": "evil/flag",
                "clone_url": "--upload-pack=evil",
                "previous_commit_hash": "b" * 40,
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "bad_url_3",
                "repository": "evil/file",
                "clone_url": "file:///etc/passwd",
                "previous_commit_hash": "c" * 40,
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "bad_sha_1",
                "repository": "evil/sha1",
                "clone_url": "https://github.com/org/repo.git",
                "previous_commit_hash": "; rm -rf /",
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "bad_sha_2",
                "repository": "evil/sha2",
                "clone_url": "https://github.com/org/repo.git",
                "previous_commit_hash": "HEAD~1",
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "bad_sha_3",
                "repository": "evil/sha3",
                "clone_url": "https://github.com/org/repo.git",
                "previous_commit_hash": "--all",
                "incoming_diff_status": "skipped",
            },
        ]
    )

    cfg = GitConfig(workers=2, allow_local_repos=False)
    out = enrich_with_git_diffs(df, cfg)

    assert list(out["incoming_diff_status"].iloc[:3]) == [
        "clone_failed",
        "clone_failed",
        "clone_failed",
    ]
    assert list(out["incoming_diff_status"].iloc[3:]) == [
        "missing_sha",
        "missing_sha",
        "missing_sha",
    ]


def test_t3_02_static_ast_no_shell_true_or_eval() -> None:
    """AST audit of src/ci_pipeline/ confirms zero shell=True and zero eval()/exec() calls."""
    py_files = sorted(SRC_ROOT.rglob("*.py"))
    assert len(py_files) >= 10

    violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    violations.append(f"{py_file}:{node.lineno}: shell=True")
            # Detect bare eval(...) / exec(...) and builtins.eval(...) / builtins.exec(...)
            if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                violations.append(f"{py_file}:{node.lineno}: bare {node.func.id}()")
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"eval", "exec"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"builtins", "__builtins__"}
            ):
                violations.append(
                    f"{py_file}:{node.lineno}: {node.func.value.id}.{node.func.attr}()"
                )

    assert violations == [], "Security AST violations found:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# T3-03: Real CUDA + 4 GB VRAM Precision Parity
# ---------------------------------------------------------------------------


def test_t3_03_cuda_and_cpu_precision_parity(
    synthetic_prepared_df: pd.DataFrame,
    tiny_roberta_dir: Path,
    tiny_t5_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify CPU fp32 and real CUDA fp16 + gradient_checkpointing training/inference < 3.5 GB."""
    train_df = synthetic_prepared_df.iloc[:24].reset_index(drop=True)
    val_df = synthetic_prepared_df.iloc[24:].reset_index(drop=True)

    # Always verify CPU fp32 baseline parity
    s1_cpu_cfg = Stage1TrainConfig(
        model_name_or_path=str(tiny_roberta_dir),
        max_length=128,
        batch_size=2,
        eval_batch_size=4,
        grad_accum_steps=2,
        epochs=1,
        fp16="false",
        gradient_checkpointing=False,
    )
    cpu_res = train_stage1(
        train_df,
        val_df,
        cfg=s1_cpu_cfg,
        output_dir=tmp_path / "s1_cpu",
        seed=42,
        prefer_cuda=False,
    )
    assert cpu_res["device_profile"]["is_cuda"] is False
    assert cpu_res["device_profile"]["use_fp16"] is False
    assert all(math.isfinite(loss) for loss in cpu_res["train_loss_history"])

    # Real CUDA RTX A500 fp16 + gradient_checkpointing smoke runs across all 3 trainers
    assert torch.cuda.is_available(), "Expected CUDA GPU for T3-03 real VRAM parity check"
    cuda_profile = resolve_device_profile("auto", prefer_cuda=True)
    assert cuda_profile.is_cuda is True
    assert cuda_profile.use_fp16 is True
    assert cuda_profile.vram_mb > 0

    peak_vram_by_stage: dict[str, int] = {}

    # 1. Stage 1 on CUDA
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    s1_cuda_cfg = Stage1TrainConfig(
        model_name_or_path=str(tiny_roberta_dir),
        max_length=128,
        batch_size=2,
        eval_batch_size=4,
        grad_accum_steps=2,
        epochs=1,
        fp16="auto",
        gradient_checkpointing=True,
    )
    s1_out = tmp_path / "s1_cuda"
    s1_res = train_stage1(
        train_df,
        val_df,
        cfg=s1_cuda_cfg,
        output_dir=s1_out,
        seed=42,
        prefer_cuda=True,
    )
    s1_pred = predict_stage1(val_df, s1_out, batch_size=4, prefer_cuda=True)
    s1_peak = int(torch.cuda.max_memory_allocated())
    peak_vram_by_stage["stage1"] = s1_peak
    assert s1_res["device_profile"]["is_cuda"] is True
    assert s1_res["device_profile"]["use_fp16"] is True
    assert all(math.isfinite(loss) for loss in s1_res["train_loss_history"])
    assert len(s1_pred["probabilities"]) == len(val_df)
    assert 0 < s1_peak < VRAM_BUDGET_BYTES

    # 2. Stage 2 Classifier on CUDA
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    s2_clf_cfg = Stage2ClfTrainConfig(
        model_name_or_path=str(tiny_roberta_dir),
        max_length=128,
        batch_size=2,
        eval_batch_size=4,
        grad_accum_steps=2,
        epochs=1,
        fp16="auto",
        gradient_checkpointing=True,
        class_weights="balanced",
    )
    s2_clf_out = tmp_path / "s2_clf_cuda"
    s2_clf_res = train_stage2_clf(
        train_df,
        val_df,
        cfg=s2_clf_cfg,
        output_dir=s2_clf_out,
        seed=42,
        prefer_cuda=True,
    )
    s2_clf_pred = predict_stage2_clf(val_df, s2_clf_out, batch_size=4, prefer_cuda=True)
    s2_clf_peak = int(torch.cuda.max_memory_allocated())
    peak_vram_by_stage["stage2_clf"] = s2_clf_peak
    assert s2_clf_res["device_profile"]["is_cuda"] is True
    assert s2_clf_res["device_profile"]["use_fp16"] is True
    assert all(math.isfinite(loss) for loss in s2_clf_res["train_loss_history"])
    assert len(s2_clf_pred["predicted_subtypes"]) == len(val_df)
    assert 0 < s2_clf_peak < VRAM_BUDGET_BYTES

    # 3. Stage 2 Patch Generator on CUDA
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    s2_patch_cfg = Stage2PatchTrainConfig(
        model_name_or_path=str(tiny_t5_dir),
        max_source_length=128,
        max_target_length=64,
        batch_size=2,
        eval_batch_size=2,
        grad_accum_steps=2,
        epochs=1,
        fp16="auto",
        gradient_checkpointing=True,
        num_beams=2,
    )
    s2_patch_out = tmp_path / "s2_patch_cuda"
    s2_patch_res = train_stage2_patch(
        train_df,
        val_df,
        cfg=s2_patch_cfg,
        output_dir=s2_patch_out,
        seed=42,
        prefer_cuda=True,
    )
    s2_patch_pred = predict_stage2_patch(
        val_df, s2_patch_out, batch_size=2, max_new_tokens=16, prefer_cuda=True
    )
    s2_patch_peak = int(torch.cuda.max_memory_allocated())
    peak_vram_by_stage["stage2_patch"] = s2_patch_peak
    assert s2_patch_res["device"] == "cuda"
    assert s2_patch_res["used_fp16"] is True
    assert all(math.isfinite(loss) for loss in s2_patch_res["train_loss_history"])
    assert len(s2_patch_pred["raw_patches"]) == len(val_df)
    assert 0 < s2_patch_peak < VRAM_BUDGET_BYTES


# ---------------------------------------------------------------------------
# T3-04: End-to-End Leakage Sentinel Audit
# ---------------------------------------------------------------------------


def test_t3_04_end_to_end_leakage_sentinel_audit() -> None:
    """Inject T2 and act[0] sentinels; verify strict leakage firewall on strings and token IDs."""
    t2_sentinel = "LEAK_SENTINEL_T2_XYZ"
    act0_sentinel = "ACT0_SENTINEL_XYZ"

    actions_runs_nested = [
        # Slot 0 (act[0] - allowed in Stage 2 ONLY)
        [
            {
                "failed": True,
                "return_code": 1,
                "stdout": f"pytest failure {act0_sentinel} stdout",
                "stderr": f"error {act0_sentinel} stderr",
                "tests": [
                    {
                        "classname": "tests.test_app",
                        "name": "test_leak",
                        "results": [
                            {
                                "result": "Failure",
                                "type": "AssertionError",
                                "message": f"failed with {act0_sentinel}",
                            }
                        ],
                    }
                ],
            }
        ],
        # Slot 1 (future T2 - strictly forbidden)
        [
            {
                "failed": True,
                "return_code": 1,
                "stdout": f"slot1 {t2_sentinel}",
                "stderr": f"slot1 {t2_sentinel}",
                "tests": [
                    {
                        "classname": "slot1",
                        "name": "test_future",
                        "results": [{"result": "Failure", "message": t2_sentinel}],
                    }
                ],
            }
        ],
        # Slot 2 (future T2 - strictly forbidden)
        [
            {
                "failed": False,
                "return_code": 0,
                "stdout": f"slot2 {t2_sentinel}",
                "stderr": f"slot2 {t2_sentinel}",
            }
        ],
    ]

    raw_df = pd.DataFrame(
        [
            {
                "repository": "org/leak-audit",
                "language": "python",
                "clone_url": "https://github.com/org/leak-audit.git",
                "previous_commit_hash": "a" * 40,
                "previous_commit_message": "safe incoming commit message",
                "previous_commit_timestamp": "2024-05-01T12:00:00+00:00Z",
                "incoming_diff": (
                    "diff --git a/app.py b/app.py\n"
                    "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
                ),
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "app.py",
                "failure_type": "TYPE_A",
                # Every forbidden T2 column carries the T2 sentinel
                "commit_hash": t2_sentinel,
                "commit_message": f"fix {t2_sentinel}",
                "commit_timestamp": t2_sentinel,
                "time_to_patch": t2_sentinel,
                "bug_patch": f"diff --git a/a.py b/a.py\n+{t2_sentinel}",
                "test_patch": f"diff --git a/t.py b/t.py\n+{t2_sentinel}",
                "dependency_patch": f"diff --git a/p.toml b/p.toml\n+{t2_sentinel}",
                "workflow_patch": f"diff --git a/ci.yml b/ci.yml\n+{t2_sentinel}",
                "non_code_patch": f"diff --git a/README.md b/README.md\n+{t2_sentinel}",
                "change_type": t2_sentinel,
                "strategy": t2_sentinel,
                "issues": t2_sentinel,
                "filter_status": t2_sentinel,
                "actions_runs": json.dumps(actions_runs_nested),
            },
            {
                "repository": "org/leak-audit-precomputed",
                "language": "python",
                "clone_url": "https://github.com/org/leak-audit-precomputed.git",
                "previous_commit_hash": "b" * 40,
                "previous_commit_message": "safe incoming commit two",
                "previous_commit_timestamp": "2024-05-02T12:00:00+00:00",
                "incoming_diff": (
                    "diff --git a/app.py b/app.py\n"
                    "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-c\n+d\n"
                ),
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "app.py",
                "failure_type": "TYPE_B",
                "act0_present": True,
                "act0_failed": True,
                "act0_return_code": 1,
                "act0_stdout": f"ERROR {act0_sentinel}",
                "act0_stderr": f"FAIL {act0_sentinel}",
                "act0_test_summary": f"test_x FAILED {act0_sentinel}",
                "commit_hash": t2_sentinel,
                "commit_message": t2_sentinel,
                "bug_patch": t2_sentinel,
                "test_patch": t2_sentinel,
                "dependency_patch": t2_sentinel,
                "workflow_patch": t2_sentinel,
                "non_code_patch": t2_sentinel,
                "change_type": t2_sentinel,
                "strategy": t2_sentinel,
                "issues": t2_sentinel,
                "filter_status": t2_sentinel,
                "actions_runs": None,
            },
        ]
    )

    prepared = normalize_to_prepared_df(raw_df)
    assert len(prepared) == 2

    # actions_runs[1] and actions_runs[2] must never bleed into flattened act0_* columns
    for col in ("act0_stdout", "act0_stderr", "act0_test_summary"):
        for val in prepared[col].tolist():
            assert t2_sentinel not in val

    s1_texts = format_stage1_series(prepared)
    s2_texts = format_stage2_series(prepared)

    for text in s1_texts:
        assert t2_sentinel not in text
        assert act0_sentinel not in text

    for text in s2_texts:
        assert t2_sentinel not in text
        assert act0_sentinel in text

    # Token-level verification with a sentinel-aware WordLevel tokenizer
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        t2_sentinel: 2,
        act0_sentinel: 3,
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>")

    s1_ids = hf_tok(s1_texts, padding=True, return_tensors="pt")["input_ids"]
    s2_ids = hf_tok(s2_texts, padding=True, return_tensors="pt")["input_ids"]

    assert (s1_ids == vocab[t2_sentinel]).sum().item() == 0
    assert (s2_ids == vocab[t2_sentinel]).sum().item() == 0
    assert (s1_ids == vocab[act0_sentinel]).sum().item() == 0
    for row_idx in range(len(s2_texts)):
        assert (s2_ids[row_idx] == vocab[act0_sentinel]).sum().item() >= 1


# ---------------------------------------------------------------------------
# T4-01: Fuzzing & Dirty Payloads
# ---------------------------------------------------------------------------


def test_t4_01_fuzzing_dirty_payloads() -> None:
    """Fuzz loader and formatter with 60 dirty rows; verify safety, bounds, and < 5s runtime."""
    deep_json = "[" * 200 + "1" + "]" * 200
    truncated_json = '[{"failed": true, "stdout": "unterminated string'

    # Direct parse_nested_cell rejection checks
    with pytest.raises(ValueError, match="max_depth"):
        parse_nested_cell(deep_json)
    with pytest.raises(ValueError):
        parse_nested_cell(truncated_json)

    # 5 MB CI log blob and 2 MB minified JS diff
    huge_ci_log = ("ERROR: synthetic failure traceback line\n" * 135_000)[: 5 * 1024 * 1024]
    huge_minified_diff = (
        "diff --git a/dist/app.min.js b/dist/app.min.js\n"
        "--- a/dist/app.min.js\n+++ b/dist/app.min.js\n@@ -1,1 +1,1 @@\n+"
        + ("var a=1;function f(x){return x+1;}" * 62_000)
    )[: 2 * 1024 * 1024]

    rows: list[dict[str, Any]] = []
    for i in range(60):
        mode = i % 6
        if mode == 0:
            actions_cell: Any = deep_json
            msg = f"null\x00byte\x00commit {i}"
            diff = "diff --git a/a.py b/a.py\n+\x00null\x00line\n"
        elif mode == 1:
            actions_cell = truncated_json
            msg = f"surrogate \ud800 and \udfff commit {i}"
            diff = "diff --git a/s.py b/s.py\n+surrogate \ud800 end\n"
        elif mode == 2:
            actions_cell = json.dumps(
                [[{"failed": True, "return_code": 1, "stdout": "🔥🚀💥 Error\x00\ud800"}]]
            )
            msg = f"emoji 🔥🚀💥🧪 commit {i}"
            diff = "diff --git a/e.py b/e.py\n+emoji 🚀\n"
        elif mode == 3:
            # 5 MB CI log payload
            actions_cell = [[{"failed": True, "return_code": 2, "stdout": huge_ci_log}]]
            msg = f"huge log commit {i}"
            diff = "diff --git a/l.py b/l.py\n+x=1\n"
        elif mode == 4:
            # 2 MB minified JS diff
            actions_cell = [[{"failed": True, "return_code": 1, "stderr": "js test failed"}]]
            msg = f"minified js commit {i}"
            diff = huge_minified_diff
        else:
            actions_cell = "not valid json [[[{{{"
            msg = f"dirty mixed \x00 \ud800 🚀 {i}"
            diff = f"plain non-diff \x00 \ud800 {i}"

        rows.append(
            {
                "repository": f"org/fuzz-{i % 5}",
                "language": "Python\x00" if i % 2 == 0 else None,
                "previous_commit_hash": f"{i + 1:040x}",
                "previous_commit_message": msg,
                "previous_commit_timestamp": "not-a-timestamp\x00" if i % 3 == 0 else None,
                "incoming_diff": diff,
                "files_changed": 1,
                "lines_added": 2,
                "lines_deleted": 1,
                "changed_paths": "a.py, b\x00.py",
                "actions_runs": actions_cell,
                "failure_type": "TYPE_A" if i % 2 == 0 else "PASS",
            }
        )

    cfg = PipelineConfig()
    raw_df = pd.DataFrame(rows)

    start = time.perf_counter()
    # Direct extract_act0_fields fuzz on worst payloads
    deep_act0 = extract_act0_fields(deep_json, cfg.ingest)
    trunc_act0 = extract_act0_fields(truncated_json, cfg.ingest)
    huge_act0 = extract_act0_fields(
        [[{"failed": True, "return_code": 1, "stdout": huge_ci_log}]], cfg.ingest
    )
    prepared = normalize_to_prepared_df(raw_df, cfg)
    s1_texts = format_stage1_series(prepared, cfg.format)
    s2_texts = format_stage2_series(prepared, cfg.format)
    elapsed = time.perf_counter() - start

    assert deep_act0["act0_present"] is False
    assert trunc_act0["act0_present"] is False
    assert huge_act0["act0_present"] is True
    assert len(huge_act0["act0_stdout"]) <= cfg.ingest.max_stdout_chars

    assert len(prepared) == 60
    assert len(s1_texts) == 60
    assert len(s2_texts) == 60
    assert int(prepared["act0_stdout"].str.len().max()) <= cfg.ingest.max_stdout_chars

    max_s1_len = cfg.format.max_diff_chars_stage1 + cfg.format.max_msg_chars + 1024
    max_s2_len = (
        cfg.format.max_diff_chars_stage2
        + cfg.format.max_ci_log_chars
        + cfg.format.max_msg_chars
        + 1024
    )
    for text in s1_texts:
        assert "\x00" not in text
        text.encode("utf-8")
        assert len(text) <= max_s1_len
    for text in s2_texts:
        assert "\x00" not in text
        text.encode("utf-8")
        assert len(text) <= max_s2_len

    assert elapsed < 5.0, f"Dirty payload fuzzing took {elapsed:.3f}s (limit: 5.0s)"


# ---------------------------------------------------------------------------
# T4-02: ReDoS & Pathological Inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("repeated_error", "Error: " * 100_000),
        ("repeated_file_header", "--- a/" * 50_000),
        ("repeated_hunk_marker", "@@ " * 50_000),
    ],
)
def test_t4_02_redos_pathological_inputs(name: str, payload: str) -> None:
    """Pathological repeated strings execute in linear time (< 0.5s each)."""
    t0 = time.perf_counter()
    ci_log = extract_prioritized_ci_log(
        act0_present=True,
        act0_stdout=payload,
        act0_stderr=payload,
        act0_test_summary="",
        max_chars=1200,
    )
    dt_log = time.perf_counter() - t0
    assert dt_log < 0.5, f"{name}: extract_prioritized_ci_log took {dt_log:.3f}s"
    assert len(ci_log) <= 1200

    t1 = time.perf_counter()
    parsed = parse_tagged_patches(payload)
    dt_parse = time.perf_counter() - t1
    assert dt_parse < 0.5, f"{name}: parse_tagged_patches took {dt_parse:.3f}s"
    assert set(parsed.keys()) == set(PATCH_COLUMNS)

    t2 = time.perf_counter()
    valid = is_valid_unified_diff(payload)
    dt_diff = time.perf_counter() - t2
    assert dt_diff < 0.5, f"{name}: is_valid_unified_diff took {dt_diff:.3f}s"
    assert valid is False


# ---------------------------------------------------------------------------
# T4-03: Subprocess Timeout & Hung Git + Temp Hygiene
# ---------------------------------------------------------------------------


def test_t4_03_subprocess_timeout_hung_git_and_temp_hygiene(
    local_git_repo: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hung git subprocess times out cleanly without harming valid repos or leaking temp dirs."""
    # Create a real second local git repo dir so validate_clone_url accepts it
    hung_repo = tmp_path / "hung_repo"
    hung_repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=hung_repo, check=True, capture_output=True)

    isolated_tmp = tmp_path / "timeout_tmp"
    isolated_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(isolated_tmp))

    real_subprocess_run = subprocess.run
    hung_marker = str(hung_repo.resolve())

    def _run_with_hung_repo(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if any(hung_marker in str(tok) for tok in cmd):
            # Spawn a real sleeping child process so Python's subprocess timeout kills it cleanly
            return real_subprocess_run(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                capture_output=True,
                timeout=kwargs.get("timeout", 0.2),
                check=False,
            )
        return real_subprocess_run(cmd, *args, **kwargs)

    monkeypatch.setattr(git_extractor.subprocess, "run", _run_with_hung_repo)

    df = pd.DataFrame(
        [
            {
                "record_id": "hung_1",
                "repository": "org/hung-repo",
                "clone_url": str(hung_repo),
                "previous_commit_hash": "a" * 40,
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "valid_root",
                "repository": "org/valid-repo",
                "clone_url": local_git_repo["url"],
                "previous_commit_hash": local_git_repo["root_sha"],
                "incoming_diff_status": "skipped",
            },
            {
                "record_id": "valid_normal",
                "repository": "org/valid-repo",
                "clone_url": local_git_repo["url"],
                "previous_commit_hash": local_git_repo["normal_sha"],
                "incoming_diff_status": "skipped",
            },
        ]
    )

    cfg = GitConfig(
        workers=2,
        clone_timeout_s=0.2,
        diff_timeout_s=5.0,
        allow_local_repos=True,
    )
    enriched = enrich_with_git_diffs(df, cfg)

    assert enriched.loc[0, "incoming_diff_status"] == "clone_failed"
    assert enriched.loc[1, "incoming_diff_status"] == "root_commit"
    assert "app.py" in enriched.loc[1, "changed_paths"]
    assert enriched.loc[2, "incoming_diff_status"] == "ok"
    assert int(enriched.loc[2, "files_changed"]) == 1

    leaked = list(isolated_tmp.glob("ci_pipeline_git_*"))
    assert leaked == [], f"Leaked temporary git clone directories after timeout: {leaked}"


# ---------------------------------------------------------------------------
# T4-04: Persistent OOM Stress & Checkpoint Preservation
# ---------------------------------------------------------------------------


def test_t4_04_oom_backoff_frees_memory_outside_except(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_with_oom_backoff calls cleanup_cuda_memory outside the except block on retry."""
    cleanup_exc_states: list[tuple[Any, Any, Any]] = []
    real_cleanup = runtime_mod.cleanup_cuda_memory

    def _spy_cleanup() -> None:
        cleanup_exc_states.append(sys.exc_info())
        real_cleanup()

    monkeypatch.setattr(runtime_mod, "cleanup_cuda_memory", _spy_cleanup)

    attempts: list[int] = []

    def _flaky_step(bs: int) -> str:
        attempts.append(bs)
        if bs > 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return "ok"

    result, used_bs = run_with_oom_backoff(4, _flaky_step)
    assert result == "ok"
    assert used_bs == 1
    assert attempts == [4, 2, 1]
    assert len(cleanup_exc_states) == 2
    for exc_type, exc_val, exc_tb in cleanup_exc_states:
        assert exc_type is None
        assert exc_val is None
        assert exc_tb is None


def test_t4_04_all_trainers_oom_recovery_and_checkpoint_preservation(
    synthetic_prepared_df: pd.DataFrame,
    tiny_roberta_dir: Path,
    tiny_t5_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 3 trainers recover on transient OOM (bs>1) and keep checkpoints on persistent OOM."""
    train_df = synthetic_prepared_df.iloc[:12].reset_index(drop=True)
    val_df = synthetic_prepared_df.iloc[12:18].reset_index(drop=True)
    fmt_cfg = FormatConfig()

    orig_roberta_fwd = RobertaForSequenceClassification.forward
    orig_t5_fwd = T5ForConditionalGeneration.forward

    def _extract_batch_size(args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
        ids = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if args else None)
        if isinstance(ids, torch.Tensor) and ids.ndim >= 1:
            return int(ids.shape[0])
        return 1

    # --- Part 1: Transient OOM recovery when batch_size=4 (fails for micro_bs > 2) ---
    def _transient_roberta_oom(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self.training and _extract_batch_size(args, kwargs) > 2:
            raise torch.OutOfMemoryError("Simulated transient OOM on RoBERTa")
        return orig_roberta_fwd(self, *args, **kwargs)

    def _transient_t5_oom(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self.training and _extract_batch_size(args, kwargs) > 2:
            raise torch.OutOfMemoryError("Simulated transient OOM on T5")
        return orig_t5_fwd(self, *args, **kwargs)

    monkeypatch.setattr(RobertaForSequenceClassification, "forward", _transient_roberta_oom)
    monkeypatch.setattr(T5ForConditionalGeneration, "forward", _transient_t5_oom)

    s1_dir = tmp_path / "oom_s1"
    s1_res = train_stage1(
        train_df,
        val_df,
        cfg=Stage1TrainConfig(
            model_name_or_path=str(tiny_roberta_dir),
            max_length=64,
            batch_size=4,
            eval_batch_size=2,
            grad_accum_steps=1,
            epochs=1,
            fp16="false",
            gradient_checkpointing=False,
        ),
        output_dir=s1_dir,
        format_cfg=fmt_cfg,
        seed=42,
        prefer_cuda=False,
    )
    assert s1_res["effective_batch_size"] <= 2

    s2_clf_dir = tmp_path / "oom_s2_clf"
    s2_clf_res = train_stage2_clf(
        train_df,
        val_df,
        cfg=Stage2ClfTrainConfig(
            model_name_or_path=str(tiny_roberta_dir),
            max_length=64,
            batch_size=4,
            eval_batch_size=2,
            grad_accum_steps=1,
            epochs=1,
            fp16="false",
            gradient_checkpointing=False,
        ),
        output_dir=s2_clf_dir,
        format_cfg=fmt_cfg,
        seed=42,
        prefer_cuda=False,
    )
    assert s2_clf_res["effective_batch_size"] <= 2

    s2_patch_dir = tmp_path / "oom_s2_patch"
    s2_patch_res = train_stage2_patch(
        train_df,
        val_df,
        cfg=Stage2PatchTrainConfig(
            model_name_or_path=str(tiny_t5_dir),
            max_source_length=64,
            max_target_length=32,
            batch_size=4,
            eval_batch_size=2,
            grad_accum_steps=1,
            epochs=1,
            fp16="false",
            gradient_checkpointing=False,
            num_beams=1,
        ),
        output_dir=s2_patch_dir,
        format_cfg=fmt_cfg,
        seed=42,
        prefer_cuda=False,
    )
    assert s2_patch_res["effective_batch_size"] <= 2

    # Snapshot healthy checkpoints before persistent OOM attack
    s1_before = _snapshot_dir_hashes(s1_dir)
    s2_clf_before = _snapshot_dir_hashes(s2_clf_dir)
    s2_patch_before = _snapshot_dir_hashes(s2_patch_dir)
    assert len(s1_before) > 0
    assert len(s2_clf_before) > 0
    assert len(s2_patch_before) > 0

    # --- Part 2: Persistent OOM at batch_size=1 preserves existing checkpoints intact ---
    def _persistent_oom(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise torch.OutOfMemoryError("Simulated persistent OOM at batch_size=1")

    monkeypatch.setattr(RobertaForSequenceClassification, "forward", _persistent_oom)
    monkeypatch.setattr(T5ForConditionalGeneration, "forward", _persistent_oom)

    with pytest.raises(torch.OutOfMemoryError):
        train_stage1(
            train_df,
            val_df,
            cfg=Stage1TrainConfig(
                model_name_or_path=str(tiny_roberta_dir),
                max_length=64,
                batch_size=1,
                eval_batch_size=1,
                grad_accum_steps=1,
                epochs=1,
                fp16="false",
                gradient_checkpointing=False,
            ),
            output_dir=s1_dir,
            format_cfg=fmt_cfg,
            seed=42,
            prefer_cuda=False,
        )

    with pytest.raises(torch.OutOfMemoryError):
        train_stage2_clf(
            train_df,
            val_df,
            cfg=Stage2ClfTrainConfig(
                model_name_or_path=str(tiny_roberta_dir),
                max_length=64,
                batch_size=1,
                eval_batch_size=1,
                grad_accum_steps=1,
                epochs=1,
                fp16="false",
                gradient_checkpointing=False,
            ),
            output_dir=s2_clf_dir,
            format_cfg=fmt_cfg,
            seed=42,
            prefer_cuda=False,
        )

    with pytest.raises(torch.OutOfMemoryError):
        train_stage2_patch(
            train_df,
            val_df,
            cfg=Stage2PatchTrainConfig(
                model_name_or_path=str(tiny_t5_dir),
                max_source_length=64,
                max_target_length=32,
                batch_size=1,
                eval_batch_size=1,
                grad_accum_steps=1,
                epochs=1,
                fp16="false",
                gradient_checkpointing=False,
                num_beams=1,
            ),
            output_dir=s2_patch_dir,
            format_cfg=fmt_cfg,
            seed=42,
            prefer_cuda=False,
        )

    assert _snapshot_dir_hashes(s1_dir) == s1_before
    assert _snapshot_dir_hashes(s2_clf_dir) == s2_clf_before
    assert _snapshot_dir_hashes(s2_patch_dir) == s2_patch_before
    leaked_staging = list(tmp_path.glob("*.staging.*"))
    assert leaked_staging == [], f"Leaked checkpoint staging dirs: {leaked_staging}"


# ---------------------------------------------------------------------------
# T4-05: Silent Error & Test Integrity AST Audit
# ---------------------------------------------------------------------------


def test_t4_05_silent_error_and_test_integrity_ast_audit() -> None:
    """AST audit: zero bare/empty excepts in src/ and zero skips or assert True in tests/."""
    src_files = sorted(SRC_ROOT.rglob("*.py"))
    assert len(src_files) >= 10
    src_violations: list[str] = []

    for py_file in src_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None:
                src_violations.append(f"{py_file}:{node.lineno}: bare except:")
            non_doc_stmts = [
                stmt
                for stmt in node.body
                if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
            ]
            if not non_doc_stmts or all(isinstance(stmt, ast.Pass) for stmt in non_doc_stmts):
                src_violations.append(f"{py_file}:{node.lineno}: empty except ...: pass")

    assert src_violations == [], "Silent exception handlers found:\n" + "\n".join(src_violations)

    test_files = sorted(TESTS_ROOT.rglob("*.py"))
    assert len(test_files) >= 10
    test_violations: list[str] = []

    for py_file in test_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assert)
                and isinstance(node.test, ast.Constant)
                and node.test.value is True
            ):
                test_violations.append(f"{py_file}:{node.lineno}: vacuous `assert True`")
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "skip"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "pytest"
                ):
                    test_violations.append(f"{py_file}:{node.lineno}: pytest.skip() call")
            if isinstance(node, ast.Attribute) and node.attr in {"skip", "skipif"}:
                val = node.value
                if (
                    isinstance(val, ast.Attribute)
                    and val.attr == "mark"
                    and isinstance(val.value, ast.Name)
                    and val.value.id == "pytest"
                ):
                    test_violations.append(
                        f"{py_file}:{node.lineno}: pytest.mark.{node.attr} decorator"
                    )

    assert test_violations == [], "Test integrity violations found:\n" + "\n".join(test_violations)
