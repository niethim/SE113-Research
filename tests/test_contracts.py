"""Unit tests for frozen contracts, enums, leakage allowlists, and config validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ci_pipeline.contracts import (
    ACT0_COLS,
    FORBIDDEN_INPUT_COLS,
    ID_TO_SUBTYPE,
    STAGE1_ALLOWED_COLS,
    STAGE2_ALLOWED_COLS,
    SUBTYPE_TO_ID,
    FailureType,
    PipelineConfig,
    SplitConfig,
    compute_record_id,
    is_risky_label,
    normalize_failure_type,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def test_leakage_allowlists_are_strictly_disjoint_from_forbidden_cols() -> None:
    assert STAGE1_ALLOWED_COLS.isdisjoint(FORBIDDEN_INPUT_COLS)
    assert STAGE2_ALLOWED_COLS.isdisjoint(FORBIDDEN_INPUT_COLS)
    assert STAGE1_ALLOWED_COLS.isdisjoint(ACT0_COLS)
    assert STAGE1_ALLOWED_COLS < STAGE2_ALLOWED_COLS


def test_subtype_id_mappings_bijective() -> None:
    assert len(SUBTYPE_TO_ID) == 5
    assert FailureType.PASS.value not in SUBTYPE_TO_ID
    for label, idx in SUBTYPE_TO_ID.items():
        assert ID_TO_SUBTYPE[idx] == label


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("PASS", FailureType.PASS),
        ("normal_pass", FailureType.PASS),
        ("TYPE_A", FailureType.TYPE_A),
        ("TYPE_A: Semantic Bug", FailureType.TYPE_A),
        ("semantic bug", FailureType.TYPE_A),
        ("Dependency", FailureType.TYPE_B),
        ("TYPE_C: Pipeline Config", FailureType.TYPE_C),
        ("Flaky / Infra", FailureType.TYPE_D),
        ("Pre-Existing", FailureType.TYPE_E),
    ],
)
def test_normalize_failure_type_aliases(raw: str, expected: FailureType) -> None:
    assert normalize_failure_type(raw) == expected


@pytest.mark.parametrize("bad_value", [None, "", "   ", "nan", "UNKNOWN_BUG", "TYPE_Z"])
def test_normalize_failure_type_rejects_invalid_values(bad_value: object) -> None:
    with pytest.raises(ValueError):
        normalize_failure_type(bad_value)


def test_is_risky_label_binary_mapping() -> None:
    assert is_risky_label(FailureType.PASS) == 0
    for ft in (
        FailureType.TYPE_A,
        FailureType.TYPE_B,
        FailureType.TYPE_C,
        FailureType.TYPE_D,
        FailureType.TYPE_E,
    ):
        assert is_risky_label(ft) == 1


def test_compute_record_id_is_deterministic() -> None:
    rid1 = compute_record_id("org/repo", "aaa111", "bbb222")
    rid2 = compute_record_id("org/repo ", " aaa111", "bbb222 ")
    rid3 = compute_record_id("org/repo", "aaa111", "ccc333")
    assert rid1 == rid2
    assert rid1 != rid3
    assert len(rid1) == 32


def test_default_yaml_config_loads_and_validates() -> None:
    cfg = PipelineConfig.from_yaml(DEFAULT_CONFIG_PATH)
    assert cfg.seed == 42
    assert cfg.stage1.batch_size == 2
    assert cfg.stage1.gradient_checkpointing is True
    assert cfg.stage2_patch.model_name_or_path == "Salesforce/codet5-small"


def test_split_config_rejects_bad_ratios_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        SplitConfig(train_ratio=0.5, val_ratio=0.3, test_ratio=0.3)
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate({"unknown_top_level_key": 123})
