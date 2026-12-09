"""Frozen schemas, enums, leakage allowlists, and Pydantic configs for ci_pipeline."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LeakageError(ValueError):
    """Raised when a forbidden T2 / ground-truth or premature CI column enters model inputs."""


class FailureType(StrEnum):
    """Canonical failure labels aligned with pipeline.jpg."""

    PASS = "PASS"
    TYPE_A = "TYPE_A"  # Semantic Bug
    TYPE_B = "TYPE_B"  # Dependency
    TYPE_C = "TYPE_C"  # Pipeline Config
    TYPE_D = "TYPE_D"  # Flaky / Infra
    TYPE_E = "TYPE_E"  # Pre-Existing


FAILURE_SUBTYPES: tuple[FailureType, ...] = (
    FailureType.TYPE_A,
    FailureType.TYPE_B,
    FailureType.TYPE_C,
    FailureType.TYPE_D,
    FailureType.TYPE_E,
)

SUBTYPE_TO_ID: dict[str, int] = {ft.value: idx for idx, ft in enumerate(FAILURE_SUBTYPES)}
ID_TO_SUBTYPE: dict[int, str] = {idx: ft.value for idx, ft in enumerate(FAILURE_SUBTYPES)}

PATCH_COLUMNS: tuple[str, ...] = (
    "bug_patch",
    "test_patch",
    "dependency_patch",
    "workflow_patch",
    "non_code_patch",
)

PATCH_TAGS: dict[str, str] = {
    "bug_patch": "[BUG_PATCH]",
    "test_patch": "[TEST_PATCH]",
    "dependency_patch": "[DEPENDENCY_PATCH]",
    "workflow_patch": "[WORKFLOW_PATCH]",
    "non_code_patch": "[NON_CODE_PATCH]",
}

TAG_TO_PATCH_COLUMN: dict[str, str] = {tag: col for col, tag in PATCH_TAGS.items()}

NO_CI_LOG_TOKEN: str = "[NO_CI_LOG]"

# Strict leakage firewall allowlists (SPEC.md Section 6.2)
STAGE1_ALLOWED_COLS: frozenset[str] = frozenset(
    {
        "language",
        "previous_commit_message",
        "incoming_diff",
        "files_changed",
        "lines_added",
        "lines_deleted",
        "changed_paths",
    }
)

ACT0_COLS: frozenset[str] = frozenset(
    {
        "act0_present",
        "act0_failed",
        "act0_return_code",
        "act0_stdout",
        "act0_stderr",
        "act0_test_summary",
    }
)

STAGE2_ALLOWED_COLS: frozenset[str] = STAGE1_ALLOWED_COLS | ACT0_COLS

FORBIDDEN_INPUT_COLS: frozenset[str] = frozenset(
    {
        "commit_hash",
        "commit_message",
        "commit_timestamp",
        "time_to_patch",
        "bug_patch",
        "test_patch",
        "dependency_patch",
        "workflow_patch",
        "non_code_patch",
        "bug_patch_file_extensions",
        "test_patch_file_extensions",
        "dependency_patch_file_extensions",
        "workflow_patch_file_extensions",
        "non_code_patch_file_extensions",
        "change_type",
        "actions_runs",
        "strategy",
        "failure_type",
        "filter_status",
        "issues",
        "target_tagged_patch",
    }
)

PREPARED_SCHEMA_COLUMNS: tuple[str, ...] = (
    "record_id",
    "repository",
    "language",
    "clone_url",
    "previous_commit_hash",
    "previous_commit_message",
    "previous_commit_timestamp",
    "incoming_diff",
    "incoming_diff_status",
    "files_changed",
    "lines_added",
    "lines_deleted",
    "changed_paths",
    "act0_present",
    "act0_failed",
    "act0_return_code",
    "act0_stdout",
    "act0_stderr",
    "act0_test_summary",
    "failure_type",
    "filter_status",
    "bug_patch",
    "test_patch",
    "dependency_patch",
    "workflow_patch",
    "non_code_patch",
    "target_tagged_patch",
)

DEFAULT_LABEL_ALIASES: dict[str, str] = {
    "pass": FailureType.PASS.value,
    "normal_pass": FailureType.PASS.value,
    "type_a": FailureType.TYPE_A.value,
    "type_a: semantic bug": FailureType.TYPE_A.value,
    "semantic_bug": FailureType.TYPE_A.value,
    "semantic bug": FailureType.TYPE_A.value,
    "type_b": FailureType.TYPE_B.value,
    "type_b: dependency": FailureType.TYPE_B.value,
    "dependency": FailureType.TYPE_B.value,
    "type_c": FailureType.TYPE_C.value,
    "type_c: pipeline config": FailureType.TYPE_C.value,
    "pipeline_config": FailureType.TYPE_C.value,
    "pipeline config": FailureType.TYPE_C.value,
    "type_d": FailureType.TYPE_D.value,
    "type_d: flaky / infra": FailureType.TYPE_D.value,
    "flaky": FailureType.TYPE_D.value,
    "flaky / infra": FailureType.TYPE_D.value,
    "flaky_infra": FailureType.TYPE_D.value,
    "infra": FailureType.TYPE_D.value,
    "type_e": FailureType.TYPE_E.value,
    "type_e: pre-existing": FailureType.TYPE_E.value,
    "pre_existing": FailureType.TYPE_E.value,
    "pre-existing": FailureType.TYPE_E.value,
}


def normalize_failure_type(
    raw_value: object,
    aliases: dict[str, str] | None = None,
) -> FailureType:
    """Normalize raw failure_type values into canonical FailureType; fail loudly if unknown."""
    if raw_value is None:
        raise ValueError("failure_type cannot be None or missing")
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        raise ValueError(f"failure_type cannot be empty or null-like: {raw_value!r}")

    upper = text.upper()
    if upper in FailureType._value2member_map_:
        return FailureType(upper)

    lookup = {k.strip().lower(): v for k, v in (aliases or DEFAULT_LABEL_ALIASES).items()}
    key = text.lower()
    if key in lookup:
        mapped = lookup[key]
        if mapped in FailureType._value2member_map_:
            return FailureType(mapped)
        raise ValueError(f"Label alias {raw_value!r} -> {mapped!r} is not a valid FailureType")

    raise ValueError(
        f"Unknown failure_type {raw_value!r}. Expected one of {[e.value for e in FailureType]} "
        f"or a configured alias."
    )


def compute_record_id(
    repository: str,
    previous_commit_hash: str,
    commit_hash: str = "",
) -> str:
    """Compute a deterministic SHA-256 record identifier."""
    payload = f"{repository.strip()}:{previous_commit_hash.strip()}:{commit_hash.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def is_risky_label(failure_type: str | FailureType) -> int:
    """Convert canonical failure_type to Stage 1 binary label (0=PASS, 1=RISKY/BUG)."""
    canonical = (
        failure_type
        if isinstance(failure_type, FailureType)
        else normalize_failure_type(failure_type)
    )
    return 0 if canonical == FailureType.PASS else 1


class GitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workers: int = Field(default=4, ge=1, le=32)
    clone_timeout_s: float = Field(default=120.0, gt=0)
    diff_timeout_s: float = Field(default=30.0, gt=0)
    max_diff_bytes: int = Field(default=524_288, ge=1024)
    allow_local_repos: bool = False
    ignored_lockfiles: list[str] = Field(
        default_factory=lambda: [
            "package-lock.json",
            "yarn.lock",
            "pnpm-lock.yaml",
            "poetry.lock",
            "uv.lock",
            "Cargo.lock",
            "go.sum",
            "composer.lock",
            "Gemfile.lock",
            "Pipfile.lock",
        ]
    )


class IngestConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_stdout_chars: int = Field(default=200_000, ge=256)
    max_stderr_chars: int = Field(default=100_000, ge=256)
    max_json_cell_bytes: int = Field(default=10_485_760, ge=1024)


class FormatConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_msg_chars: int = Field(default=512, ge=32)
    max_ci_log_chars: int = Field(default=1200, ge=64)
    max_diff_chars_stage1: int = Field(default=8000, ge=64)
    max_diff_chars_stage2: int = Field(default=6000, ge=64)
    max_paths: int = Field(default=32, ge=1)


class SplitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["repo", "time"] = "repo"
    train_ratio: float = Field(default=0.70, gt=0, lt=1)
    val_ratio: float = Field(default=0.15, gt=0, lt=1)
    test_ratio: float = Field(default=0.15, gt=0, lt=1)
    allow_single_repo_fallback: bool = False

    @model_validator(mode="after")
    def _validate_ratios(self) -> SplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class Stage1TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name_or_path: str = "microsoft/codebert-base"
    max_length: int = Field(default=512, ge=16, le=4096)
    batch_size: int = Field(default=2, ge=1)
    eval_batch_size: int = Field(default=4, ge=1)
    grad_accum_steps: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    epochs: int = Field(default=3, ge=1)
    fp16: Literal["auto", "true", "false"] | bool = "auto"
    gradient_checkpointing: bool = True
    max_grad_norm: float = Field(default=1.0, gt=0)
    threshold_metric: Literal["f1", "recall"] = "f1"
    freeze_encoder: bool = False
    supcon_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    supcon_temperature: float = Field(default=0.1, gt=0.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)


class Stage2ClfTrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name_or_path: str = "microsoft/codebert-base"
    max_length: int = Field(default=512, ge=16, le=4096)
    batch_size: int = Field(default=2, ge=1)
    eval_batch_size: int = Field(default=4, ge=1)
    grad_accum_steps: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    epochs: int = Field(default=4, ge=1)
    fp16: Literal["auto", "true", "false"] | bool = "auto"
    gradient_checkpointing: bool = True
    max_grad_norm: float = Field(default=1.0, gt=0)
    class_weights: Literal["balanced", "none"] = "balanced"
    freeze_encoder: bool = False
    supcon_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    supcon_temperature: float = Field(default=0.1, gt=0.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)


class Stage2PatchTrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name_or_path: str = "Salesforce/codet5-small"
    max_source_length: int = Field(default=512, ge=16, le=4096)
    max_target_length: int = Field(default=256, ge=16, le=2048)
    batch_size: int = Field(default=2, ge=1)
    eval_batch_size: int = Field(default=2, ge=1)
    grad_accum_steps: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=5e-5, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    epochs: int = Field(default=4, ge=1)
    fp16: Literal["auto", "true", "false"] | bool = "auto"
    gradient_checkpointing: bool = True
    max_grad_norm: float = Field(default=1.0, gt=0)
    num_beams: int = Field(default=2, ge=1)


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    git: GitConfig = Field(default_factory=GitConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    format: FormatConfig = Field(default_factory=FormatConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    stage1: Stage1TrainConfig = Field(default_factory=Stage1TrainConfig)
    stage2_clf: Stage2ClfTrainConfig = Field(default_factory=Stage2ClfTrainConfig)
    stage2_patch: Stage2PatchTrainConfig = Field(default_factory=Stage2PatchTrainConfig)
    label_aliases: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_LABEL_ALIASES))

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
        return cls.model_validate(raw)
