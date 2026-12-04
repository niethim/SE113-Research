"""Tier 1 unit tests for Stage 2 CodeT5 tagged patch generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from ci_pipeline.contracts import (
    NO_CI_LOG_TOKEN,
    PATCH_COLUMNS,
    FailureType,
    FormatConfig,
    Stage2PatchTrainConfig,
)
from ci_pipeline.models import stage2_patch
from ci_pipeline.models.stage2_patch import (
    filter_patch_training_rows,
    load_stage2_patch,
    predict_stage2_patch,
    prepare_seq2seq_labels,
    train_stage2_patch,
)


def _tiny_cfg(tiny_t5_dir: Path, **overrides: Any) -> Stage2PatchTrainConfig:
    defaults: dict[str, Any] = {
        "model_name_or_path": str(tiny_t5_dir),
        "max_source_length": 64,
        "max_target_length": 24,
        "batch_size": 2,
        "eval_batch_size": 2,
        "grad_accum_steps": 1,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "epochs": 1,
        "fp16": "false",
        "gradient_checkpointing": True,
        "max_grad_norm": 1.0,
        "num_beams": 2,
    }
    defaults.update(overrides)
    return Stage2PatchTrainConfig(**defaults)


def test_filter_patch_training_rows_excludes_pass_and_empty(
    synthetic_prepared_df: pd.DataFrame,
) -> None:
    df = synthetic_prepared_df.copy()
    # Blank out one failing row's target_tagged_patch to ensure empty patches are excluded.
    failing_idx = df.index[df["failure_type"] != FailureType.PASS.value].tolist()[0]
    df.loc[failing_idx, "target_tagged_patch"] = "   "

    filtered = filter_patch_training_rows(df)

    non_pass_mask = synthetic_prepared_df["failure_type"] != FailureType.PASS.value
    expected_count = int(non_pass_mask.sum()) - 1
    assert len(filtered) == expected_count
    assert (filtered["failure_type"] != FailureType.PASS.value).all()
    assert all(str(v).strip() != "" for v in filtered["target_tagged_patch"])


def test_filter_patch_training_rows_falls_back_when_target_col_missing(
    synthetic_prepared_df: pd.DataFrame,
) -> None:
    df = synthetic_prepared_df.drop(columns=["target_tagged_patch"]).copy()
    # Clear all 5 patch columns on one failing row so fallback also filters it out.
    failing_idx = df.index[df["failure_type"] != FailureType.PASS.value].tolist()[0]
    for col in PATCH_COLUMNS:
        df.loc[failing_idx, col] = ""

    filtered = filter_patch_training_rows(df)

    non_pass_mask = synthetic_prepared_df["failure_type"] != FailureType.PASS.value
    expected_count = int(non_pass_mask.sum()) - 1
    assert len(filtered) == expected_count
    assert (filtered["failure_type"] != FailureType.PASS.value).all()


@pytest.mark.parametrize("mode", ["empty_df", "only_pass", "empty_patches"])
def test_filter_patch_training_rows_raises_on_zero_trainable(
    synthetic_prepared_df: pd.DataFrame,
    mode: str,
) -> None:
    if mode == "empty_df":
        df = synthetic_prepared_df.iloc[:0].copy()
    elif mode == "only_pass":
        df = synthetic_prepared_df[
            synthetic_prepared_df["failure_type"] == FailureType.PASS.value
        ].copy()
    else:
        df = synthetic_prepared_df.copy()
        df["target_tagged_patch"] = ""

    with pytest.raises(ValueError, match="trainable patch"):
        filter_patch_training_rows(df)


def test_filter_patch_training_rows_validates_failure_type_column(
    synthetic_prepared_df: pd.DataFrame,
) -> None:
    no_label = synthetic_prepared_df.drop(columns=["failure_type"])
    with pytest.raises(ValueError, match="failure_type"):
        filter_patch_training_rows(no_label)

    bad_label = synthetic_prepared_df.iloc[:2].copy()
    bad_label.loc[bad_label.index[0], "failure_type"] = "MYSTERY_ERROR"
    with pytest.raises(ValueError, match="Unknown failure_type"):
        filter_patch_training_rows(bad_label)


def test_prepare_seq2seq_labels_masks_pad_tokens_with_minus_100() -> None:
    raw = torch.tensor([[5, 12, 0, 0], [7, 8, 9, 0]], dtype=torch.long)
    original_copy = raw.clone()

    labels = prepare_seq2seq_labels(raw, pad_token_id=0)

    assert torch.equal(raw, original_copy)
    expected = torch.tensor([[5, 12, -100, -100], [7, 8, 9, -100]], dtype=torch.long)
    assert torch.equal(labels, expected)


def test_prepare_seq2seq_labels_preserves_eos_when_pad_equals_eos_with_attention_mask() -> None:
    # EOS == PAD == 2: row 0 has genuine EOS at index 2 + pad at index 3; row 1 ends with EOS at 3.
    eos_and_pad_id = 2
    raw = torch.tensor(
        [[5, 12, eos_and_pad_id, eos_and_pad_id], [7, 8, 9, eos_and_pad_id]],
        dtype=torch.long,
    )
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long)
    original_copy = raw.clone()

    labels = prepare_seq2seq_labels(
        raw,
        pad_token_id=eos_and_pad_id,
        attention_mask=attention_mask,
    )

    assert torch.equal(raw, original_copy)
    expected = torch.tensor(
        [[5, 12, eos_and_pad_id, -100], [7, 8, 9, eos_and_pad_id]],
        dtype=torch.long,
    )
    assert torch.equal(labels, expected)


def test_train_stage2_patch_preserves_eos_when_pad_aliased_to_eos(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = synthetic_prepared_df.iloc[:8].copy()
    failing = df.index[df["failure_type"] != FailureType.PASS.value].tolist()
    df.loc[failing[0], "target_tagged_patch"] = "[BUG_PATCH]\nfix"
    df.loc[failing[1], "target_tagged_patch"] = (
        "[BUG_PATCH]\ndiff --git a/app.py b/app.py --- a/app.py +++ b/app.py @@ -1,2 +1,2 @@ return"
    )

    orig_tok_load = stage2_patch.AutoTokenizer.from_pretrained
    orig_model_load = stage2_patch.AutoModelForSeq2SeqLM.from_pretrained
    eos_id_holder: list[int] = []
    seen_labels: list[torch.Tensor] = []

    class _EosAppendingTokenizerProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __call__(self, *c_args: Any, **c_kwargs: Any) -> Any:
            enc = self._inner(*c_args, **c_kwargs)
            if "text_target" in c_kwargs:
                ids = enc["input_ids"]
                mask = enc["attention_mask"]
                eos_id = int(self._inner.eos_token_id)
                new_ids = torch.full((ids.shape[0], ids.shape[1] + 1), eos_id, dtype=ids.dtype)
                new_mask = torch.zeros((mask.shape[0], mask.shape[1] + 1), dtype=mask.dtype)
                for row_i in range(ids.shape[0]):
                    real_len = int(mask[row_i].sum().item())
                    new_ids[row_i, :real_len] = ids[row_i, :real_len]
                    new_ids[row_i, real_len] = eos_id
                    new_mask[row_i, : real_len + 1] = 1
                enc["input_ids"] = new_ids
                enc["attention_mask"] = new_mask
            return enc

    def aliased_tok_loader(*args: Any, **kwargs: Any) -> Any:
        tok = orig_tok_load(*args, **kwargs)
        tok.pad_token = tok.eos_token
        assert tok.pad_token_id == tok.eos_token_id
        eos_id_holder.append(int(tok.eos_token_id))
        return _EosAppendingTokenizerProxy(tok)

    def spy_model_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_model_load(*args, **kwargs)
        orig_forward = model.forward

        def spy_forward(*f_args: Any, **f_kwargs: Any) -> Any:
            if "labels" in f_kwargs and f_kwargs["labels"] is not None:
                seen_labels.append(f_kwargs["labels"].detach().cpu().clone())
            return orig_forward(*f_args, **f_kwargs)

        model.forward = spy_forward  # type: ignore[method-assign]
        return model

    monkeypatch.setattr(stage2_patch.AutoTokenizer, "from_pretrained", aliased_tok_loader)
    monkeypatch.setattr(stage2_patch.AutoModelForSeq2SeqLM, "from_pretrained", spy_model_loader)

    out_dir = tmp_path / "eos_pad_alias_ckpt"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=len(failing), grad_accum_steps=1)
    train_stage2_patch(df, df.iloc[:0], cfg, out_dir, seed=42, prefer_cuda=False)

    assert eos_id_holder and seen_labels
    eos_id = eos_id_holder[0]
    batch_labels = seen_labels[0]
    # Every sequence must retain its genuine EOS token even though pad_token_id == eos_token_id,
    # while trailing padded positions are masked to -100.
    assert (batch_labels == -100).any().item()
    for row in batch_labels:
        assert (row == eos_id).any().item()


def test_train_save_reload_parity_and_deterministic_prediction(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    train_df = synthetic_prepared_df.iloc[:24].copy()
    val_df = synthetic_prepared_df.iloc[24:].copy()
    out_dir = tmp_path / "stage2_patch_ckpt"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=2, batch_size=2, grad_accum_steps=2)

    summary = train_stage2_patch(
        train_df=train_df,
        val_df=val_df,
        cfg=cfg,
        output_dir=out_dir,
        format_cfg=FormatConfig(max_ci_log_chars=256, max_diff_chars_stage2=512),
        seed=42,
        prefer_cuda=False,
    )

    assert len(summary["train_loss_history"]) == 2
    assert all(isinstance(v, float) and v >= 0.0 for v in summary["train_loss_history"])
    assert summary["val_metrics"]["total_samples"] == int(
        (val_df["failure_type"] != FailureType.PASS.value).sum()
    )

    meta_path = out_dir / "stage2_patch_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in (
        "max_source_length",
        "max_target_length",
        "num_beams",
        "format_cfg",
        "val_metrics",
        "seed",
    ):
        assert key in meta
    assert meta["max_source_length"] == cfg.max_source_length
    assert meta["max_target_length"] == cfg.max_target_length
    assert meta["num_beams"] == cfg.num_beams
    assert meta["seed"] == 42

    model, tokenizer, loaded_meta = load_stage2_patch(out_dir, prefer_cuda=False)
    assert not model.training
    assert model.config.use_cache is True
    assert loaded_meta["seed"] == 42
    assert tokenizer.pad_token_id is not None

    pred_1 = predict_stage2_patch(val_df.iloc[:4], out_dir, batch_size=2, prefer_cuda=False)
    pred_2 = predict_stage2_patch(val_df.iloc[:4], out_dir, batch_size=2, prefer_cuda=False)

    assert pred_1 == pred_2
    assert len(pred_1["raw_patches"]) == 4
    assert len(pred_1["parsed_patches"]) == 4
    for parsed in pred_1["parsed_patches"]:
        assert tuple(parsed.keys()) == PATCH_COLUMNS
        assert all(isinstance(v, str) for v in parsed.values())


def test_training_is_deterministic_across_seeded_runs(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    train_df = synthetic_prepared_df.iloc[:12].copy()
    val_df = synthetic_prepared_df.iloc[12:18].copy()
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2, grad_accum_steps=1)

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    sum_a = train_stage2_patch(train_df, val_df, cfg, dir_a, seed=123, prefer_cuda=False)
    sum_b = train_stage2_patch(train_df, val_df, cfg, dir_b, seed=123, prefer_cuda=False)

    assert sum_a["train_loss_history"] == pytest.approx(sum_b["train_loss_history"], rel=1e-6)
    pred_a = predict_stage2_patch(val_df.iloc[:3], dir_a, prefer_cuda=False)
    pred_b = predict_stage2_patch(val_df.iloc[:3], dir_b, prefer_cuda=False)
    assert pred_a == pred_b


def test_training_masks_pad_tokens_and_blocks_t2_leakage(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = synthetic_prepared_df.iloc[:8].copy()
    df["commit_message"] = "LEAK_SENTINEL_T2"
    df["change_type"] = "LEAK_SENTINEL_T2"
    df["strategy"] = "LEAK_SENTINEL_T2"
    df["issues"] = "LEAK_SENTINEL_T2"
    # Make one row have no CI log to verify [NO_CI_LOG] fallback and one row have a short target
    # while another has a long target so padding occurs in the target batch.
    failing_indices = df.index[df["failure_type"] != FailureType.PASS.value].tolist()
    df.loc[failing_indices[0], "act0_present"] = False
    df.loc[failing_indices[0], "act0_stdout"] = ""
    df.loc[failing_indices[0], "act0_stderr"] = ""
    df.loc[failing_indices[0], "act0_test_summary"] = ""
    df.loc[failing_indices[0], "target_tagged_patch"] = "[BUG_PATCH]\nfix"
    df.loc[failing_indices[1], "target_tagged_patch"] = (
        "[BUG_PATCH]\ndiff --git a/app.py b/app.py --- a/app.py +++ b/app.py @@ -1,2 +1,2 @@ return"
    )

    seen_sources: list[str] = []
    seen_labels: list[torch.Tensor] = []
    seen_use_cache_during_train: list[bool | None] = []

    orig_format = stage2_patch.format_stage2_series

    def spy_format(frame: pd.DataFrame, cfg: FormatConfig | None = None) -> list[str]:
        texts = orig_format(frame, cfg)
        seen_sources.extend(texts)
        return texts

    monkeypatch.setattr(stage2_patch, "format_stage2_series", spy_format)

    orig_from_pretrained = stage2_patch.AutoModelForSeq2SeqLM.from_pretrained

    def wrapped_from_pretrained(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)
        orig_forward = model.forward

        def spy_forward(*f_args: Any, **f_kwargs: Any) -> Any:
            if "labels" in f_kwargs and f_kwargs["labels"] is not None:
                seen_labels.append(f_kwargs["labels"].detach().cpu().clone())
                seen_use_cache_during_train.append(getattr(model.config, "use_cache", None))
            return orig_forward(*f_args, **f_kwargs)

        model.forward = spy_forward  # type: ignore[method-assign]
        return model

    monkeypatch.setattr(
        stage2_patch.AutoModelForSeq2SeqLM,
        "from_pretrained",
        wrapped_from_pretrained,
    )

    out_dir = tmp_path / "leak_check_ckpt"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=len(failing_indices), grad_accum_steps=1)
    train_stage2_patch(df, df.iloc[:0], cfg, out_dir, seed=7, prefer_cuda=False)

    assert seen_sources
    assert all("LEAK_SENTINEL_T2" not in s for s in seen_sources)
    assert any(NO_CI_LOG_TOKEN in s for s in seen_sources)
    assert any("pytest error failed" in s for s in seen_sources)
    assert seen_use_cache_during_train and all(v is False for v in seen_use_cache_during_train)
    assert seen_labels and any((lbl == -100).any().item() for lbl in seen_labels)
    assert all((lbl != 0).all().item() for lbl in seen_labels)


def test_predict_stage2_patch_parses_five_category_dict(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "parse_ckpt"
    train_df = synthetic_prepared_df.iloc[:12].copy()
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2)
    train_stage2_patch(train_df, train_df.iloc[:0], cfg, out_dir, seed=42, prefer_cuda=False)

    structured_text = (
        "[BUG_PATCH]\n"
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-def\n+return\n"
        "[TEST_PATCH]\n"
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-test\n+fix"
    )

    orig_load = stage2_patch.load_stage2_patch

    def fake_load(model_dir: str | Path, prefer_cuda: bool = True) -> Any:
        model, tokenizer, meta = orig_load(model_dir, prefer_cuda=prefer_cuda)
        monkeypatch.setattr(
            tokenizer,
            "batch_decode",
            lambda ids, skip_special_tokens=True: [structured_text for _ in range(len(ids))],
        )
        return model, tokenizer, meta

    monkeypatch.setattr(stage2_patch, "load_stage2_patch", fake_load)

    result = predict_stage2_patch(
        synthetic_prepared_df.iloc[:2],
        out_dir,
        batch_size=2,
        max_new_tokens=16,
        num_beams=1,
        prefer_cuda=False,
    )

    assert len(result["raw_patches"]) == 2
    assert len(result["parsed_patches"]) == 2
    first = result["parsed_patches"][0]
    assert set(first.keys()) == set(PATCH_COLUMNS)
    assert "a/app.py" in first["bug_patch"]
    assert "-test" in first["test_patch"]
    assert first["dependency_patch"] == ""
    assert first["workflow_patch"] == ""
    assert first["non_code_patch"] == ""


def test_edge_cases_empty_df_small_batch_missing_target_col_and_missing_dir(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    # Single failing row with batch_size=4 and missing target_tagged_patch column + empty val_df
    one_failing = (
        synthetic_prepared_df[synthetic_prepared_df["failure_type"] != FailureType.PASS.value]
        .iloc[:1]
        .drop(columns=["target_tagged_patch"])
        .copy()
    )
    pass_only_val = synthetic_prepared_df[
        synthetic_prepared_df["failure_type"] == FailureType.PASS.value
    ].iloc[:2]

    out_dir = tmp_path / "edge_ckpt"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=4, grad_accum_steps=2)
    summary = train_stage2_patch(
        train_df=one_failing,
        val_df=pass_only_val,
        cfg=cfg,
        output_dir=out_dir,
        seed=11,
        prefer_cuda=False,
    )
    assert summary["train_samples"] == 1
    assert summary["val_samples"] == 0
    assert summary["val_metrics"]["total_samples"] == 0

    empty_pred = predict_stage2_patch(
        synthetic_prepared_df.iloc[:0],
        out_dir,
        prefer_cuda=False,
    )
    assert empty_pred == {"raw_patches": [], "parsed_patches": []}

    with pytest.raises(FileNotFoundError):
        load_stage2_patch(tmp_path / "does_not_exist", prefer_cuda=False)

    with pytest.raises(ValueError, match="batch_size"):
        predict_stage2_patch(one_failing, out_dir, batch_size=0, prefer_cuda=False)


def test_nan_loss_guard_raises_and_does_not_write_corrupt_checkpoint(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_calls = 0
    orig_cleanup = stage2_patch.cleanup_cuda_memory

    def spy_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1
        orig_cleanup()

    monkeypatch.setattr(stage2_patch, "cleanup_cuda_memory", spy_cleanup)

    orig_from_pretrained = stage2_patch.AutoModelForSeq2SeqLM.from_pretrained

    def nan_model_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)

        class _NanOut:
            loss = torch.tensor(float("nan"), requires_grad=True)

        model.forward = lambda *a, **kw: _NanOut()  # type: ignore[method-assign]
        return model

    monkeypatch.setattr(
        stage2_patch.AutoModelForSeq2SeqLM,
        "from_pretrained",
        nan_model_loader,
    )

    out_dir = tmp_path / "nan_ckpt"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2)
    with pytest.raises(FloatingPointError, match="Non-finite loss"):
        train_stage2_patch(
            synthetic_prepared_df.iloc[:6],
            synthetic_prepared_df.iloc[:0],
            cfg,
            out_dir,
            prefer_cuda=False,
        )

    assert cleanup_calls >= 1
    assert not (out_dir / "stage2_patch_meta.json").exists()


def test_oom_backoff_recovers_when_batch_size_gt_1_and_fails_cleanly_at_1(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:10].copy()
    orig_from_pretrained = stage2_patch.AutoModelForSeq2SeqLM.from_pretrained

    # Case 1: OOM when batch_size == 2, recovers cleanly at batch_size == 1.
    def oom_once_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)
        orig_forward = model.forward

        def flaky_forward(*f_args: Any, **f_kwargs: Any) -> Any:
            input_ids = f_kwargs["input_ids"]
            if input_ids.shape[0] > 1:
                raise torch.OutOfMemoryError("Simulated CUDA OOM at batch_size > 1")
            return orig_forward(*f_args, **f_kwargs)

        model.forward = flaky_forward  # type: ignore[method-assign]
        return model

    monkeypatch.setattr(
        stage2_patch.AutoModelForSeq2SeqLM,
        "from_pretrained",
        oom_once_loader,
    )

    out_ok = tmp_path / "oom_recovered"
    cfg_bs2 = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2, grad_accum_steps=1)
    summary = train_stage2_patch(train_df, train_df.iloc[:0], cfg_bs2, out_ok, prefer_cuda=False)
    assert summary["effective_batch_size"] == 1
    assert (out_ok / "stage2_patch_meta.json").exists()

    # Case 2: OOM persists at batch_size == 1 -> raises cleanly without touching existing meta.
    sentinel_meta = '{"sentinel": true}\n'
    out_fail = tmp_path / "oom_fail"
    out_fail.mkdir(parents=True, exist_ok=True)
    (out_fail / "stage2_patch_meta.json").write_text(sentinel_meta, encoding="utf-8")

    def always_oom_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)

        def always_oom(*f_args: Any, **f_kwargs: Any) -> Any:
            raise torch.OutOfMemoryError("Simulated persistent CUDA OOM")

        model.forward = always_oom  # type: ignore[method-assign]
        return model

    monkeypatch.setattr(
        stage2_patch.AutoModelForSeq2SeqLM,
        "from_pretrained",
        always_oom_loader,
    )

    cfg_bs1 = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=1, grad_accum_steps=1)
    with pytest.raises(torch.OutOfMemoryError):
        train_stage2_patch(train_df, train_df.iloc[:0], cfg_bs1, out_fail, prefer_cuda=False)

    assert (out_fail / "stage2_patch_meta.json").read_text(encoding="utf-8") == sentinel_meta


def test_filter_handles_none_and_nan_target_patches(
    synthetic_prepared_df: pd.DataFrame,
) -> None:
    df = synthetic_prepared_df.iloc[:6].copy()
    failing = df.index[df["failure_type"] != FailureType.PASS.value].tolist()
    df.loc[failing[0], "target_tagged_patch"] = None
    df.loc[failing[1], "target_tagged_patch"] = float("nan")

    filtered = filter_patch_training_rows(df)
    assert len(filtered) == len(failing) - 2


def test_predict_validation_errors_missing_meta_and_leakage_guard(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "pred_guard_ckpt"
    train_stage2_patch(
        synthetic_prepared_df.iloc[:10],
        synthetic_prepared_df.iloc[:0],
        _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2),
        out_dir,
        prefer_cuda=False,
    )

    with pytest.raises(ValueError, match="max_new_tokens"):
        predict_stage2_patch(
            synthetic_prepared_df.iloc[:2],
            out_dir,
            max_new_tokens=0,
            prefer_cuda=False,
        )

    with pytest.raises(ValueError, match="num_beams"):
        predict_stage2_patch(
            synthetic_prepared_df.iloc[:2],
            out_dir,
            num_beams=0,
            prefer_cuda=False,
        )

    with pytest.raises(FileNotFoundError):
        predict_stage2_patch(
            synthetic_prepared_df.iloc[:1],
            tmp_path / "missing_dir",
            prefer_cuda=False,
        )

    # Corrupt directory missing stage2_patch_meta.json fails loudly on load.
    broken_dir = tmp_path / "broken_ckpt"
    broken_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="stage2_patch_meta.json"):
        load_stage2_patch(broken_dir, prefer_cuda=False)

    # Confirm predict_stage2_patch never exposes T2 sentinel columns to model inputs.
    leaky_df = synthetic_prepared_df.iloc[:2].copy()
    leaky_df["commit_message"] = "LEAK_SENTINEL_T2"
    leaky_df["target_tagged_patch"] = "LEAK_SENTINEL_T2"
    captured: list[str] = []
    orig_format = stage2_patch.format_stage2_series

    def spy_format(frame: pd.DataFrame, cfg: FormatConfig | None = None) -> list[str]:
        texts = orig_format(frame, cfg)
        captured.extend(texts)
        return texts

    monkeypatch.setattr(stage2_patch, "format_stage2_series", spy_format)
    predict_stage2_patch(leaky_df, out_dir, batch_size=2, prefer_cuda=False)
    assert len(captured) == 2
    assert all("LEAK_SENTINEL_T2" not in s for s in captured)


def test_cuda_fp16_smoke_when_available(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Exercise fp16='auto' + gradient_checkpointing on CUDA if present, else CPU fallback."""
    out_dir = tmp_path / "device_parity_ckpt"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2, fp16="auto")
    summary = train_stage2_patch(
        train_df=synthetic_prepared_df.iloc[:10],
        val_df=synthetic_prepared_df.iloc[10:14],
        cfg=cfg,
        output_dir=out_dir,
        seed=42,
        prefer_cuda=True,
    )
    if torch.cuda.is_available():
        assert summary["device"] == "cuda"
        assert summary["used_fp16"] is bool(torch.cuda.is_bf16_supported())
    else:
        assert summary["device"] == "cpu"
        assert summary["used_fp16"] is False

    preds = predict_stage2_patch(
        synthetic_prepared_df.iloc[:2],
        out_dir,
        batch_size=2,
        prefer_cuda=True,
    )
    assert len(preds["raw_patches"]) == 2
    assert len(preds["parsed_patches"]) == 2


def test_stage2_patch_loader_rejects_pickle_only_checkpoint_without_safetensors(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "stage2_patch_safetensors_only"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2)
    train_stage2_patch(
        synthetic_prepared_df.iloc[:8].copy(),
        synthetic_prepared_df.iloc[:0].copy(),
        cfg,
        out_dir,
        seed=42,
        prefer_cuda=False,
    )

    safetensors_path = out_dir / "model.safetensors"
    assert safetensors_path.exists()
    safetensors_path.unlink()
    (out_dir / "pytorch_model.bin").write_bytes(b"fake-pickle-weights")

    with pytest.raises(OSError):
        load_stage2_patch(out_dir, prefer_cuda=False)


def test_stage2_patch_oom_inside_scaler_step_resets_grad_scaler_and_retries(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:8].copy()
    out_dir = tmp_path / "stage2_patch_scaler_oom"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2, grad_accum_steps=1)

    orig_grad_scaler = torch.amp.GradScaler
    step_calls = 0
    oom_triggered = 0

    def flaky_grad_scaler(*args: Any, **kwargs: Any) -> Any:
        scaler = orig_grad_scaler("cpu", enabled=True)
        orig_step = scaler.step

        def flaky_step(optimizer: Any, *s_args: Any, **s_kwargs: Any) -> Any:
            nonlocal step_calls, oom_triggered
            step_calls += 1
            if step_calls == 1:
                oom_triggered += 1
                raise torch.OutOfMemoryError("Simulated CUDA OOM inside scaler.step")
            return orig_step(optimizer, *s_args, **s_kwargs)

        scaler.step = flaky_step  # type: ignore[method-assign]
        return scaler

    monkeypatch.setattr(torch.amp, "GradScaler", flaky_grad_scaler)

    summary = train_stage2_patch(
        train_df,
        train_df.iloc[:0],
        cfg,
        out_dir,
        seed=42,
        prefer_cuda=False,
    )
    assert oom_triggered == 1
    assert step_calls >= 2
    assert summary["effective_batch_size"] == 1
    assert (out_dir / "stage2_patch_meta.json").exists()


def test_stage2_patch_persists_device_profile_and_predict_honors_use_fp16_false_on_cuda(
    tiny_t5_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "stage2_patch_fp32_meta"
    cfg = _tiny_cfg(tiny_t5_dir, epochs=1, batch_size=2, fp16="false")
    train_stage2_patch(
        synthetic_prepared_df.iloc[:8].copy(),
        synthetic_prepared_df.iloc[:0].copy(),
        cfg,
        out_dir,
        seed=42,
        prefer_cuda=False,
    )

    meta_path = out_dir / "stage2_patch_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "device_profile" in meta
    dp = meta["device_profile"]
    for key in ("is_cuda", "vram_mb", "use_fp16", "low_vram_mode", "amp_dtype"):
        assert key in dp
    assert dp["use_fp16"] is False
    assert dp["amp_dtype"] == "torch.float32"

    # Verify _resolve_inference_amp honors saved device_profile even on a CUDA device.
    cuda_dev = torch.device("cuda")
    assert stage2_patch._resolve_inference_amp(meta, device=cuda_dev) == (False, torch.float32)

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    bf16_meta = {"device_profile": {"use_fp16": True, "amp_dtype": "torch.bfloat16"}}
    assert stage2_patch._resolve_inference_amp(bf16_meta, device=cuda_dev) == (True, torch.bfloat16)

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert stage2_patch._resolve_inference_amp(bf16_meta, device=cuda_dev) == (False, torch.float32)

    fp16_meta = {"device_profile": {"use_fp16": True, "amp_dtype": "torch.float16"}}
    assert stage2_patch._resolve_inference_amp(fp16_meta, device=cuda_dev) == (True, torch.float16)

    # End-to-end check: autocast must stay disabled for use_fp16=False even on CUDA.
    autocast_calls: list[tuple[str, bool, Any]] = []
    orig_autocast = torch.amp.autocast

    def spy_autocast(device_type: str, *args: Any, **kwargs: Any) -> Any:
        autocast_calls.append((device_type, bool(kwargs.get("enabled")), kwargs.get("dtype")))
        return orig_autocast(device_type, *args, **kwargs)

    monkeypatch.setattr(torch.amp, "autocast", spy_autocast)

    preds = predict_stage2_patch(
        synthetic_prepared_df.iloc[:2],
        out_dir,
        batch_size=2,
        prefer_cuda=True,
    )
    assert len(preds["raw_patches"]) == 2
    assert autocast_calls
    assert all(enabled is False and dtype == torch.float32 for _, enabled, dtype in autocast_calls)
