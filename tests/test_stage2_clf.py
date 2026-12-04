"""Tier 1 unit tests for Stage 2 5-class failure subtyping classifier (CodeBERT)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from ci_pipeline.contracts import (
    FAILURE_SUBTYPES,
    ID_TO_SUBTYPE,
    NO_CI_LOG_TOKEN,
    SUBTYPE_TO_ID,
    FailureType,
    FormatConfig,
    Stage2ClfTrainConfig,
)
from ci_pipeline.models.stage2_clf import (
    compute_balanced_class_weights,
    filter_bug_rows,
    load_stage2_clf,
    predict_stage2_clf,
    train_stage2_clf,
)

EXPECTED_SUBTYPE_ORDER = [ft.value for ft in FAILURE_SUBTYPES]


def _make_stage2_cfg(model_dir: Path, **overrides: Any) -> Stage2ClfTrainConfig:
    params: dict[str, Any] = {
        "model_name_or_path": str(model_dir),
        "max_length": 64,
        "batch_size": 2,
        "eval_batch_size": 4,
        "grad_accum_steps": 2,
        "learning_rate": 1e-3,
        "epochs": 2,
        "fp16": "false",
        "gradient_checkpointing": True,
        "class_weights": "balanced",
    }
    params.update(overrides)
    return Stage2ClfTrainConfig(**params)


def test_filter_bug_rows_drops_pass_normalizes_aliases_and_rejects_unknown(
    synthetic_prepared_df: pd.DataFrame,
) -> None:
    filtered = filter_bug_rows(synthetic_prepared_df)
    assert len(filtered) == 30
    assert FailureType.PASS.value not in set(filtered["failure_type"])
    assert set(filtered["failure_type"]).issubset(set(SUBTYPE_TO_ID))

    alias_df = pd.DataFrame(
        {
            "failure_type": [
                "pass",
                "TYPE_A: Semantic Bug",
                "dependency",
                "flaky",
            ],
            "incoming_diff": ["", "a", "b", "c"],
        }
    )
    cleaned = filter_bug_rows(alias_df)
    assert cleaned["failure_type"].tolist() == ["TYPE_A", "TYPE_B", "TYPE_D"]

    bad_df = pd.DataFrame({"failure_type": ["TOTALLY_UNKNOWN_LABEL"]})
    with pytest.raises(ValueError, match="Unknown failure_type"):
        filter_bug_rows(bad_df)


def test_compute_balanced_class_weights_handles_imbalance_and_absent_classes() -> None:
    equal_weights = compute_balanced_class_weights([0, 1, 2, 3, 4], num_classes=5)
    assert equal_weights.shape == (5,)
    assert torch.allclose(equal_weights, torch.ones(5, dtype=torch.float32))

    # Absent classes (1, 3, 4) keep weight 1.0 without division by zero or NaN
    sparse_weights = compute_balanced_class_weights([0, 0, 0, 2], num_classes=5)
    assert sparse_weights.shape == (5,)
    assert torch.isfinite(sparse_weights).all()
    assert float(sparse_weights[2]) > float(sparse_weights[0])
    assert float(sparse_weights[0]) == pytest.approx(4.0 / (2.0 * 3.0))
    assert float(sparse_weights[2]) == pytest.approx(4.0 / (2.0 * 1.0))
    for missing_idx in (1, 3, 4):
        assert float(sparse_weights[missing_idx]) == pytest.approx(1.0)

    empty_weights = compute_balanced_class_weights([], num_classes=5)
    assert torch.allclose(empty_weights, torch.ones(5, dtype=torch.float32))

    with pytest.raises(ValueError, match="out of range"):
        compute_balanced_class_weights([0, 7], num_classes=5)


def test_train_and_predict_stage2_clf_end_to_end_and_reload_parity(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    train_df = synthetic_prepared_df.iloc[:18].reset_index(drop=True)
    val_df = synthetic_prepared_df.iloc[18:27].reset_index(drop=True)
    test_df = synthetic_prepared_df.iloc[27:].reset_index(drop=True)

    cfg = _make_stage2_cfg(tiny_roberta_dir)
    fmt_cfg = FormatConfig(max_ci_log_chars=256, max_diff_chars_stage2=512)
    out_dir_a = tmp_path / "stage2_clf_a"
    out_dir_b = tmp_path / "stage2_clf_b"

    summary_a = train_stage2_clf(
        train_df=train_df,
        val_df=val_df,
        cfg=cfg,
        output_dir=out_dir_a,
        format_cfg=fmt_cfg,
        seed=42,
        prefer_cuda=False,
    )
    summary_b = train_stage2_clf(
        train_df=train_df,
        val_df=val_df,
        cfg=cfg,
        output_dir=out_dir_b,
        format_cfg=fmt_cfg,
        seed=42,
        prefer_cuda=False,
    )

    meta_path = out_dir_a / "stage2_clf_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("id2label", "label2id", "max_length", "format_cfg", "val_metrics", "seed"):
        assert key in meta
    assert meta["label2id"] == SUBTYPE_TO_ID
    assert {int(k): v for k, v in meta["id2label"].items()} == ID_TO_SUBTYPE
    assert meta["seed"] == 42
    assert meta["format_cfg"]["max_ci_log_chars"] == 256
    assert len(summary_a["train_loss_history"]) == 2
    assert all(torch.isfinite(torch.tensor(v)) for v in summary_a["train_loss_history"])
    # Val metrics should exclude PASS rows
    expected_val_bugs = int((val_df["failure_type"] != FailureType.PASS.value).sum())
    assert summary_a["val_metrics"]["total_samples"] == expected_val_bugs

    model, tokenizer, loaded_meta = load_stage2_clf(out_dir_a, prefer_cuda=False)
    assert model.config.num_labels == 5
    assert tokenizer is not None
    assert loaded_meta["label2id"] == SUBTYPE_TO_ID

    preds_a1 = predict_stage2_clf(test_df, out_dir_a, batch_size=3, prefer_cuda=False)
    preds_a2 = predict_stage2_clf(test_df, out_dir_a, batch_size=3, prefer_cuda=False)
    preds_b = predict_stage2_clf(test_df, out_dir_b, batch_size=3, prefer_cuda=False)

    assert preds_a1["labels"] == EXPECTED_SUBTYPE_ORDER
    assert len(preds_a1["predicted_subtypes"]) == len(test_df)
    assert len(preds_a1["probabilities"]) == len(test_df)
    for subtype, prob_vec in zip(
        preds_a1["predicted_subtypes"],
        preds_a1["probabilities"],
        strict=True,
    ):
        assert subtype in SUBTYPE_TO_ID
        assert len(prob_vec) == 5
        assert sum(prob_vec) == pytest.approx(1.0, abs=1e-4)
        assert all(0.0 <= p <= 1.0 for p in prob_vec)
        assert subtype == EXPECTED_SUBTYPE_ORDER[max(range(5), key=lambda i: prob_vec[i])]

    # Reload parity & cross-run determinism
    assert preds_a1 == preds_a2
    for row_a, row_b in zip(preds_a1["probabilities"], preds_b["probabilities"], strict=True):
        assert row_a == pytest.approx(row_b, abs=1e-6)
    assert preds_a1["predicted_subtypes"] == preds_b["predicted_subtypes"]
    assert summary_a["val_metrics"]["macro_f1"] == pytest.approx(
        summary_b["val_metrics"]["macro_f1"]
    )


def test_stage2_clf_includes_act0_logs_and_blocks_t2_leakage(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:18].copy()
    val_df = synthetic_prepared_df.iloc[18:24].copy()
    out_dir = tmp_path / "stage2_leak_check"
    cfg = _make_stage2_cfg(tiny_roberta_dir, epochs=1)
    train_stage2_clf(train_df, val_df, cfg, out_dir, seed=9, prefer_cuda=False)

    test_df = synthetic_prepared_df.iloc[24:28].copy().reset_index(drop=True)
    test_df.loc[0, "act0_present"] = True
    test_df.loc[0, "act0_stdout"] = "ACT0_CI_SIGNAL_PRESENT error timeout"
    test_df.loc[1, "act0_present"] = False
    test_df.loc[1, "act0_stdout"] = ""
    test_df.loc[1, "act0_stderr"] = ""
    test_df.loc[1, "act0_test_summary"] = ""

    perturbed = test_df.copy()
    perturbed["commit_message"] = "T2_LEAK_SENTINEL"
    perturbed["bug_patch"] = "T2_LEAK_SENTINEL diff"
    perturbed["target_tagged_patch"] = "[BUG_PATCH]\nT2_LEAK_SENTINEL"
    perturbed["failure_type"] = "TYPE_E"

    seen_texts: list[str] = []
    orig_format = __import__(
        "ci_pipeline.models.stage2_clf", fromlist=["format_stage2_series"]
    ).format_stage2_series

    def spy_format(df: pd.DataFrame, format_cfg: FormatConfig | None = None) -> list[str]:
        texts = orig_format(df, format_cfg)
        seen_texts.extend(texts)
        return texts

    monkeypatch.setattr("ci_pipeline.models.stage2_clf.format_stage2_series", spy_format)

    pred_clean = predict_stage2_clf(test_df, out_dir, batch_size=2, prefer_cuda=False)
    pred_perturbed = predict_stage2_clf(perturbed, out_dir, batch_size=2, prefer_cuda=False)

    assert "ACT0_CI_SIGNAL_PRESENT" in seen_texts[0]
    assert NO_CI_LOG_TOKEN in seen_texts[1]
    assert all("T2_LEAK_SENTINEL" not in t for t in seen_texts)
    assert pred_clean["predicted_subtypes"] == pred_perturbed["predicted_subtypes"]
    for row_c, row_p in zip(
        pred_clean["probabilities"], pred_perturbed["probabilities"], strict=True
    ):
        assert row_c == pytest.approx(row_p, abs=1e-7)


def test_stage2_clf_zero_bug_rows_raises_and_small_split_and_empty_predict(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    cfg = _make_stage2_cfg(tiny_roberta_dir, batch_size=4, epochs=1)
    pass_only = synthetic_prepared_df[
        synthetic_prepared_df["failure_type"] == FailureType.PASS.value
    ].copy()
    empty_df = synthetic_prepared_df.iloc[:0].copy()

    with pytest.raises(ValueError, match="bug rows|TYPE_A"):
        train_stage2_clf(pass_only, empty_df, cfg, tmp_path / "pass_only", prefer_cuda=False)

    with pytest.raises(ValueError, match="bug rows|empty|TYPE_A"):
        train_stage2_clf(empty_df, empty_df, cfg, tmp_path / "empty_run", prefer_cuda=False)

    # Single bug row with batch_size=4 (4 absent classes, len < batch_size, PASS-only val_df)
    one_bug = synthetic_prepared_df[
        synthetic_prepared_df["failure_type"] == FailureType.TYPE_C.value
    ].iloc[:1]
    out_dir = tmp_path / "single_bug_run"
    summary = train_stage2_clf(one_bug, pass_only, cfg, out_dir, seed=13, prefer_cuda=False)
    assert len(summary["train_loss_history"]) == 1
    assert summary["val_metrics"]["total_samples"] == 0
    assert (out_dir / "stage2_clf_meta.json").exists()

    empty_preds = predict_stage2_clf(empty_df, out_dir, batch_size=4, prefer_cuda=False)
    assert empty_preds == {
        "predicted_subtypes": [],
        "probabilities": [],
        "labels": EXPECTED_SUBTYPE_ORDER,
    }


def test_stage2_clf_nan_loss_guard_and_cleanup(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:12].copy()
    val_df = synthetic_prepared_df.iloc[12:18].copy()
    out_dir = tmp_path / "stage2_nan"
    cfg = _make_stage2_cfg(tiny_roberta_dir, epochs=1, class_weights="none")

    cleanup_calls = 0

    def spy_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    monkeypatch.setattr("ci_pipeline.models.stage2_clf.cleanup_cuda_memory", spy_cleanup)
    monkeypatch.setattr(
        torch.nn.CrossEntropyLoss,
        "forward",
        lambda self, input, target: torch.tensor(float("inf"), requires_grad=True),
    )

    with pytest.raises(FloatingPointError, match="stage2_clf"):
        train_stage2_clf(train_df, val_df, cfg, out_dir, seed=42, prefer_cuda=False)

    assert not (out_dir / "stage2_clf_meta.json").exists()
    assert cleanup_calls >= 1


def test_stage2_clf_oom_backoff_integration_halves_micro_batch(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:12].copy()
    val_df = synthetic_prepared_df.iloc[12:18].copy()
    out_dir = tmp_path / "stage2_oom"
    cfg = _make_stage2_cfg(tiny_roberta_dir, batch_size=4, epochs=1, grad_accum_steps=2)

    from transformers import RobertaForSequenceClassification

    orig_forward = RobertaForSequenceClassification.forward
    seen_batch_sizes: list[int] = []

    def flaky_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids") if "input_ids" in kwargs else args[0]
        bs = int(input_ids.shape[0])
        if self.training:
            seen_batch_sizes.append(bs)
            if bs > 1:
                raise torch.OutOfMemoryError("Simulated CUDA OOM at batch_size > 1")
        return orig_forward(self, *args, **kwargs)

    monkeypatch.setattr(RobertaForSequenceClassification, "forward", flaky_forward)

    summary = train_stage2_clf(train_df, val_df, cfg, out_dir, seed=42, prefer_cuda=False)
    assert 4 in seen_batch_sizes
    assert 2 in seen_batch_sizes
    assert 1 in seen_batch_sizes
    assert summary["effective_batch_size"] == 1
    assert (out_dir / "stage2_clf_meta.json").exists()


def test_stage2_clf_load_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_stage2_clf(tmp_path / "missing_stage2_dir", prefer_cuda=False)


def _disable_model_dropout(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def test_stage2_clf_mid_window_oom_recovery_has_zero_gradient_contamination(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bug_df = filter_bug_rows(synthetic_prepared_df)
    train_df = bug_df.iloc[:4].copy().reset_index(drop=True)
    val_df = bug_df.iloc[4:8].copy().reset_index(drop=True)

    from transformers import AutoModelForSequenceClassification

    orig_from_pretrained = AutoModelForSequenceClassification.from_pretrained

    def deterministic_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)
        _disable_model_dropout(model)
        return model

    monkeypatch.setattr(
        "ci_pipeline.models.stage2_clf.AutoModelForSequenceClassification.from_pretrained",
        deterministic_loader,
    )

    ref_dir = tmp_path / "stage2_clf_ref"
    ref_cfg = _make_stage2_cfg(
        tiny_roberta_dir,
        batch_size=1,
        grad_accum_steps=4,
        epochs=1,
        class_weights="none",
        gradient_checkpointing=False,
    )
    ref_summary = train_stage2_clf(train_df, val_df, ref_cfg, ref_dir, seed=19, prefer_cuda=False)

    bs2_calls = 0

    def flaky_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)
        _disable_model_dropout(model)
        orig_forward = model.forward

        def flaky_forward(*f_args: Any, **f_kwargs: Any) -> Any:
            nonlocal bs2_calls
            input_ids = f_kwargs.get("input_ids") if "input_ids" in f_kwargs else f_args[0]
            if model.training and int(input_ids.shape[0]) == 2:
                bs2_calls += 1
                if bs2_calls == 2:
                    raise torch.OutOfMemoryError("Simulated mid-window CUDA OOM on 2nd micro-batch")
            return orig_forward(*f_args, **f_kwargs)

        model.forward = flaky_forward  # type: ignore[method-assign]
        return model

    monkeypatch.setattr(
        "ci_pipeline.models.stage2_clf.AutoModelForSequenceClassification.from_pretrained",
        flaky_loader,
    )

    oom_dir = tmp_path / "stage2_clf_mid_oom"
    oom_cfg = _make_stage2_cfg(
        tiny_roberta_dir,
        batch_size=2,
        grad_accum_steps=2,
        epochs=1,
        class_weights="none",
        gradient_checkpointing=False,
    )
    oom_summary = train_stage2_clf(train_df, val_df, oom_cfg, oom_dir, seed=19, prefer_cuda=False)

    assert bs2_calls == 2
    assert oom_summary["effective_batch_size"] == 1
    assert oom_summary["train_loss_history"] == pytest.approx(
        ref_summary["train_loss_history"], abs=1e-5
    )

    ref_preds = predict_stage2_clf(val_df, ref_dir, batch_size=2, prefer_cuda=False)
    oom_preds = predict_stage2_clf(val_df, oom_dir, batch_size=2, prefer_cuda=False)
    for row_ref, row_oom in zip(
        ref_preds["probabilities"], oom_preds["probabilities"], strict=True
    ):
        assert row_oom == pytest.approx(row_ref, abs=1e-5)


def test_stage2_clf_partial_window_uses_exact_sample_mean_scaling(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bug_df = filter_bug_rows(synthetic_prepared_df)
    train_df = bug_df.iloc[:3].copy().reset_index(drop=True)
    val_df = bug_df.iloc[4:8].copy().reset_index(drop=True)

    from transformers import AutoModelForSequenceClassification

    orig_from_pretrained = AutoModelForSequenceClassification.from_pretrained

    def deterministic_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)
        _disable_model_dropout(model)
        return model

    monkeypatch.setattr(
        "ci_pipeline.models.stage2_clf.AutoModelForSequenceClassification.from_pretrained",
        deterministic_loader,
    )

    full_dir = tmp_path / "stage2_clf_full_3"
    full_cfg = _make_stage2_cfg(
        tiny_roberta_dir,
        batch_size=3,
        grad_accum_steps=1,
        epochs=1,
        class_weights="none",
        gradient_checkpointing=False,
    )
    full_summary = train_stage2_clf(
        train_df, val_df, full_cfg, full_dir, seed=29, prefer_cuda=False
    )

    partial_dir = tmp_path / "stage2_clf_partial_2x2"
    partial_cfg = _make_stage2_cfg(
        tiny_roberta_dir,
        batch_size=2,
        grad_accum_steps=2,
        epochs=1,
        class_weights="none",
        gradient_checkpointing=False,
    )
    partial_summary = train_stage2_clf(
        train_df, val_df, partial_cfg, partial_dir, seed=29, prefer_cuda=False
    )

    assert partial_summary["train_loss_history"] == pytest.approx(
        full_summary["train_loss_history"], abs=1e-5
    )
    full_preds = predict_stage2_clf(val_df, full_dir, batch_size=2, prefer_cuda=False)
    partial_preds = predict_stage2_clf(val_df, partial_dir, batch_size=2, prefer_cuda=False)
    for row_full, row_partial in zip(
        full_preds["probabilities"], partial_preds["probabilities"], strict=True
    ):
        assert row_partial == pytest.approx(row_full, abs=1e-5)


def test_stage2_clf_persistent_oom_at_batch_size_1_preserves_existing_checkpoint(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:8].copy()
    val_df = synthetic_prepared_df.iloc[8:12].copy()
    out_dir = tmp_path / "stage2_clf_existing_ckpt"
    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel_meta = '{"sentinel": "stage2_clf_keep"}\n'
    sentinel_weights = "sentinel-weights"
    (out_dir / "stage2_clf_meta.json").write_text(sentinel_meta, encoding="utf-8")
    (out_dir / "config.json").write_text(sentinel_weights, encoding="utf-8")

    from transformers import RobertaForSequenceClassification

    def always_oom(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise torch.OutOfMemoryError("Simulated persistent CUDA OOM at batch_size=1")

    monkeypatch.setattr(RobertaForSequenceClassification, "forward", always_oom)

    cfg = _make_stage2_cfg(tiny_roberta_dir, batch_size=1, grad_accum_steps=1, epochs=1)
    with pytest.raises(torch.OutOfMemoryError, match="batch_size=1"):
        train_stage2_clf(train_df, val_df, cfg, out_dir, seed=42, prefer_cuda=False)

    assert (out_dir / "stage2_clf_meta.json").read_text(encoding="utf-8") == sentinel_meta
    assert (out_dir / "config.json").read_text(encoding="utf-8") == sentinel_weights
    staging_leftovers = [p for p in tmp_path.iterdir() if ".staging." in p.name]
    assert staging_leftovers == []


def test_stage2_clf_loader_rejects_pickle_only_checkpoint_without_safetensors(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "stage2_clf_safetensors_only"
    cfg = _make_stage2_cfg(tiny_roberta_dir, epochs=1, batch_size=2)
    train_stage2_clf(
        synthetic_prepared_df.iloc[:10].copy(),
        synthetic_prepared_df.iloc[10:16].copy(),
        cfg,
        out_dir,
        seed=42,
        prefer_cuda=False,
    )

    meta = json.loads((out_dir / "stage2_clf_meta.json").read_text(encoding="utf-8"))
    assert "amp_dtype" in meta["device_profile"]

    safetensors_path = out_dir / "model.safetensors"
    assert safetensors_path.exists()
    safetensors_path.unlink()
    (out_dir / "pytorch_model.bin").write_bytes(b"fake-pickle-weights")

    with pytest.raises(OSError):
        load_stage2_clf(out_dir, prefer_cuda=False)


def test_stage2_clf_oom_inside_scaler_step_resets_grad_scaler_and_retries(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bug_df = filter_bug_rows(synthetic_prepared_df)
    train_df = bug_df.iloc[:4].copy()
    val_df = bug_df.iloc[4:8].copy()
    out_dir = tmp_path / "stage2_clf_scaler_oom"
    cfg = _make_stage2_cfg(tiny_roberta_dir, batch_size=2, grad_accum_steps=1, epochs=1)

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

    summary = train_stage2_clf(train_df, val_df, cfg, out_dir, seed=42, prefer_cuda=False)
    assert oom_triggered == 1
    assert step_calls >= 2
    assert summary["effective_batch_size"] == 1
    assert (out_dir / "stage2_clf_meta.json").exists()
