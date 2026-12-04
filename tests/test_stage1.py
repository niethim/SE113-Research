"""Tier 1 unit tests for Stage 1 binary defect screener (CodeBERT)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from ci_pipeline.contracts import FormatConfig, Stage1TrainConfig
from ci_pipeline.models.stage1 import (
    compute_stage1_class_weights,
    load_stage1_model,
    predict_stage1,
    train_stage1,
)


def _make_stage1_cfg(model_dir: Path, **overrides: Any) -> Stage1TrainConfig:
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
        "threshold_metric": "f1",
    }
    params.update(overrides)
    return Stage1TrainConfig(**params)


def test_compute_stage1_class_weights_balanced_and_single_class_fallback() -> None:
    weights = compute_stage1_class_weights([0, 0, 0, 1])
    assert weights is not None
    assert weights.shape == (2,)
    assert torch.isfinite(weights).all()
    assert float(weights[1]) > float(weights[0])
    assert float(weights[0]) == pytest.approx(4.0 / (2.0 * 3.0))
    assert float(weights[1]) == pytest.approx(4.0 / (2.0 * 1.0))

    assert compute_stage1_class_weights([1, 1, 1]) is None
    assert compute_stage1_class_weights([0, 0]) is None
    assert compute_stage1_class_weights([]) is None


def test_train_and_predict_stage1_end_to_end_and_reload_parity(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    train_df = synthetic_prepared_df.iloc[:18].reset_index(drop=True)
    val_df = synthetic_prepared_df.iloc[18:27].reset_index(drop=True)
    test_df = synthetic_prepared_df.iloc[27:].reset_index(drop=True)

    cfg = _make_stage1_cfg(tiny_roberta_dir)
    fmt_cfg = FormatConfig(max_diff_chars_stage1=512)
    out_dir_a = tmp_path / "stage1_run_a"
    out_dir_b = tmp_path / "stage1_run_b"

    summary_a = train_stage1(
        train_df=train_df,
        val_df=val_df,
        cfg=cfg,
        output_dir=out_dir_a,
        format_cfg=fmt_cfg,
        seed=42,
        prefer_cuda=False,
    )
    summary_b = train_stage1(
        train_df=train_df,
        val_df=val_df,
        cfg=cfg,
        output_dir=out_dir_b,
        format_cfg=fmt_cfg,
        seed=42,
        prefer_cuda=False,
    )

    meta_path = out_dir_a / "stage1_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("threshold", "max_length", "format_cfg", "val_metrics", "seed", "device_profile"):
        assert key in meta
    assert meta["seed"] == 42
    assert meta["max_length"] == 64
    assert meta["format_cfg"]["max_diff_chars_stage1"] == 512
    assert 0.0 <= meta["threshold"] <= 1.0
    assert all(torch.isfinite(torch.tensor(loss)) for loss in summary_a["train_loss_history"])
    assert len(summary_a["train_loss_history"]) == 2
    assert summary_a["val_metrics"]["support_pos"] + summary_a["val_metrics"]["support_neg"] == len(
        val_df
    )

    model, tokenizer, loaded_meta = load_stage1_model(out_dir_a, prefer_cuda=False)
    assert model is not None
    assert tokenizer is not None
    assert loaded_meta["threshold"] == meta["threshold"]

    preds_a1 = predict_stage1(test_df, out_dir_a, batch_size=3, prefer_cuda=False)
    preds_a2 = predict_stage1(test_df, out_dir_a, batch_size=3, prefer_cuda=False)
    preds_b = predict_stage1(test_df, out_dir_b, batch_size=3, prefer_cuda=False)

    assert len(preds_a1["probabilities"]) == len(test_df)
    assert len(preds_a1["predictions"]) == len(test_df)
    assert len(preds_a1["labels"]) == len(test_df)
    assert preds_a1["threshold"] == pytest.approx(meta["threshold"])

    for prob, pred, lbl in zip(
        preds_a1["probabilities"],
        preds_a1["predictions"],
        preds_a1["labels"],
        strict=True,
    ):
        assert 0.0 <= prob <= 1.0
        expected_pred = 1 if prob >= preds_a1["threshold"] else 0
        assert pred == expected_pred
        assert lbl == ("RISKY" if expected_pred == 1 else "NON-RISKY")

    # Reload parity & cross-run determinism
    assert preds_a1 == preds_a2
    assert preds_a1["probabilities"] == pytest.approx(preds_b["probabilities"], abs=1e-6)
    assert preds_a1["predictions"] == preds_b["predictions"]
    assert summary_a["threshold"] == pytest.approx(summary_b["threshold"])


def test_stage1_leakage_firewall_never_touches_act0_or_t2_columns(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:12].copy()
    val_df = synthetic_prepared_df.iloc[12:18].copy()
    out_dir = tmp_path / "stage1_leak_check"
    cfg = _make_stage1_cfg(tiny_roberta_dir, epochs=1)

    train_stage1(train_df, val_df, cfg, out_dir, seed=7, prefer_cuda=False)

    clean_test = synthetic_prepared_df.iloc[18:24].copy()
    perturbed_test = clean_test.copy()
    perturbed_test["act0_stdout"] = "ACT0_LEAK_SENTINEL error failed timeout"
    perturbed_test["act0_stderr"] = "ACT0_LEAK_SENTINEL traceback"
    perturbed_test["act0_test_summary"] = "ACT0_LEAK_SENTINEL test_fail"
    perturbed_test["act0_failed"] = ~perturbed_test["act0_failed"]
    perturbed_test["bug_patch"] = "T2_LEAK_SENTINEL diff --git a/x.py b/x.py"
    perturbed_test["commit_message"] = "T2_LEAK_SENTINEL fix bug"
    perturbed_test["failure_type"] = "TYPE_E"

    seen_texts: list[str] = []
    orig_format = __import__(
        "ci_pipeline.models.stage1", fromlist=["format_stage1_series"]
    ).format_stage1_series

    def spy_format(df: pd.DataFrame, format_cfg: FormatConfig | None = None) -> list[str]:
        texts = orig_format(df, format_cfg)
        seen_texts.extend(texts)
        return texts

    monkeypatch.setattr("ci_pipeline.models.stage1.format_stage1_series", spy_format)

    pred_clean = predict_stage1(clean_test, out_dir, batch_size=2, prefer_cuda=False)
    pred_perturbed = predict_stage1(perturbed_test, out_dir, batch_size=2, prefer_cuda=False)

    assert len(seen_texts) == 2 * len(clean_test)
    assert all("ACT0_LEAK_SENTINEL" not in t for t in seen_texts)
    assert all("T2_LEAK_SENTINEL" not in t for t in seen_texts)
    assert pred_clean["probabilities"] == pytest.approx(pred_perturbed["probabilities"], abs=1e-7)
    assert pred_clean["predictions"] == pred_perturbed["predictions"]


def test_stage1_empty_train_raises_and_tiny_single_class_split_succeeds(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    empty_df = synthetic_prepared_df.iloc[:0].copy()
    cfg = _make_stage1_cfg(tiny_roberta_dir, batch_size=4, epochs=1)

    with pytest.raises(ValueError, match="empty|at least one"):
        train_stage1(empty_df, empty_df, cfg, tmp_path / "empty_run", prefer_cuda=False)

    # Single-row, single-class training split with len(train_df) < cfg.batch_size and empty val_df
    one_row = synthetic_prepared_df[synthetic_prepared_df["failure_type"] == "TYPE_A"].iloc[:1]
    out_dir = tmp_path / "one_row_run"
    summary = train_stage1(one_row, empty_df, cfg, out_dir, seed=11, prefer_cuda=False)
    assert len(summary["train_loss_history"]) == 1
    assert summary["threshold"] == pytest.approx(0.5)
    assert (out_dir / "stage1_meta.json").exists()

    # Predict on empty DataFrame returns empty lists cleanly
    empty_preds = predict_stage1(empty_df, out_dir, batch_size=4, prefer_cuda=False)
    assert empty_preds == {
        "probabilities": [],
        "predictions": [],
        "labels": [],
        "threshold": 0.5,
    }


def test_stage1_nan_loss_guard_fails_loudly_and_cleans_up_memory(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:6].copy()
    val_df = synthetic_prepared_df.iloc[6:10].copy()
    out_dir = tmp_path / "stage1_nan"
    cfg = _make_stage1_cfg(tiny_roberta_dir, epochs=1)

    cleanup_calls = 0

    def spy_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    monkeypatch.setattr("ci_pipeline.models.stage1.cleanup_cuda_memory", spy_cleanup)
    monkeypatch.setattr(
        torch.nn.CrossEntropyLoss,
        "forward",
        lambda self, input, target: torch.tensor(float("nan"), requires_grad=True),
    )

    with pytest.raises(FloatingPointError, match="stage1"):
        train_stage1(train_df, val_df, cfg, out_dir, seed=42, prefer_cuda=False)

    assert not (out_dir / "stage1_meta.json").exists()
    assert cleanup_calls >= 1


def test_stage1_oom_backoff_integration_halves_micro_batch_and_completes(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:6].copy()
    val_df = synthetic_prepared_df.iloc[6:10].copy()
    out_dir = tmp_path / "stage1_oom"
    cfg = _make_stage1_cfg(tiny_roberta_dir, batch_size=4, epochs=1, grad_accum_steps=2)

    from transformers import RobertaForSequenceClassification

    orig_forward = RobertaForSequenceClassification.forward
    seen_batch_sizes: list[int] = []

    def flaky_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids") if "input_ids" in kwargs else args[0]
        bs = int(input_ids.shape[0])
        if self.training:
            seen_batch_sizes.append(bs)
            if bs > 2:
                raise torch.OutOfMemoryError("Simulated CUDA OOM at batch_size > 2")
        return orig_forward(self, *args, **kwargs)

    monkeypatch.setattr(RobertaForSequenceClassification, "forward", flaky_forward)

    summary = train_stage1(train_df, val_df, cfg, out_dir, seed=42, prefer_cuda=False)
    assert 4 in seen_batch_sizes
    assert 2 in seen_batch_sizes
    assert summary["effective_batch_size"] == 2
    assert (out_dir / "stage1_meta.json").exists()


def test_stage1_recall_calibration_and_missing_dir_error(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    train_df = synthetic_prepared_df.iloc[:12].copy()
    val_df = synthetic_prepared_df.iloc[12:24].copy()
    out_dir = tmp_path / "stage1_recall"
    cfg = _make_stage1_cfg(tiny_roberta_dir, epochs=1, threshold_metric="recall")

    summary = train_stage1(train_df, val_df, cfg, out_dir, seed=5, prefer_cuda=False)
    assert 0.0 <= summary["threshold"] <= 1.0

    with pytest.raises(FileNotFoundError):
        load_stage1_model(tmp_path / "does_not_exist", prefer_cuda=False)


def _disable_model_dropout(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def test_stage1_mid_window_oom_recovery_has_zero_gradient_contamination(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:4].copy().reset_index(drop=True)
    val_df = synthetic_prepared_df.iloc[4:8].copy().reset_index(drop=True)

    from transformers import AutoModelForSequenceClassification

    orig_from_pretrained = AutoModelForSequenceClassification.from_pretrained

    def deterministic_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)
        _disable_model_dropout(model)
        return model

    monkeypatch.setattr(
        "ci_pipeline.models.stage1.AutoModelForSequenceClassification.from_pretrained",
        deterministic_loader,
    )

    # Clean reference run: 4-sample window executed at micro_bs=1 (grad_accum_steps=4).
    ref_dir = tmp_path / "stage1_ref"
    ref_cfg = _make_stage1_cfg(
        tiny_roberta_dir,
        batch_size=1,
        grad_accum_steps=4,
        epochs=1,
        gradient_checkpointing=False,
    )
    ref_summary = train_stage1(train_df, val_df, ref_cfg, ref_dir, seed=17, prefer_cuda=False)

    # Mid-window OOM run: bs=2, grad_accum=2 -> 1st micro-batch succeeds, 2nd OOMs, retries at bs=1.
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
        "ci_pipeline.models.stage1.AutoModelForSequenceClassification.from_pretrained",
        flaky_loader,
    )

    oom_dir = tmp_path / "stage1_mid_oom"
    oom_cfg = _make_stage1_cfg(
        tiny_roberta_dir,
        batch_size=2,
        grad_accum_steps=2,
        epochs=1,
        gradient_checkpointing=False,
    )
    oom_summary = train_stage1(train_df, val_df, oom_cfg, oom_dir, seed=17, prefer_cuda=False)

    assert bs2_calls == 2
    assert oom_summary["effective_batch_size"] == 1
    assert oom_summary["train_loss_history"] == pytest.approx(
        ref_summary["train_loss_history"], abs=1e-5
    )

    ref_preds = predict_stage1(val_df, ref_dir, batch_size=2, prefer_cuda=False)
    oom_preds = predict_stage1(val_df, oom_dir, batch_size=2, prefer_cuda=False)
    assert oom_preds["probabilities"] == pytest.approx(ref_preds["probabilities"], abs=1e-5)


def test_stage1_partial_window_uses_exact_sample_mean_scaling(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 3 single-class rows -> unweighted CrossEntropyLoss so micro-batch weighting is exact.
    train_df = (
        synthetic_prepared_df[synthetic_prepared_df["failure_type"] == "TYPE_A"]
        .iloc[:3]
        .copy()
        .reset_index(drop=True)
    )
    val_df = synthetic_prepared_df.iloc[18:22].copy().reset_index(drop=True)

    from transformers import AutoModelForSequenceClassification

    orig_from_pretrained = AutoModelForSequenceClassification.from_pretrained

    def deterministic_loader(*args: Any, **kwargs: Any) -> Any:
        model = orig_from_pretrained(*args, **kwargs)
        _disable_model_dropout(model)
        return model

    monkeypatch.setattr(
        "ci_pipeline.models.stage1.AutoModelForSequenceClassification.from_pretrained",
        deterministic_loader,
    )

    full_dir = tmp_path / "stage1_full_3"
    full_cfg = _make_stage1_cfg(
        tiny_roberta_dir,
        batch_size=3,
        grad_accum_steps=1,
        epochs=1,
        gradient_checkpointing=False,
    )
    full_summary = train_stage1(train_df, val_df, full_cfg, full_dir, seed=23, prefer_cuda=False)

    partial_dir = tmp_path / "stage1_partial_2x2"
    partial_cfg = _make_stage1_cfg(
        tiny_roberta_dir,
        batch_size=2,
        grad_accum_steps=2,
        epochs=1,
        gradient_checkpointing=False,
    )
    partial_summary = train_stage1(
        train_df, val_df, partial_cfg, partial_dir, seed=23, prefer_cuda=False
    )

    assert partial_summary["train_loss_history"] == pytest.approx(
        full_summary["train_loss_history"], abs=1e-5
    )
    full_preds = predict_stage1(val_df, full_dir, batch_size=2, prefer_cuda=False)
    partial_preds = predict_stage1(val_df, partial_dir, batch_size=2, prefer_cuda=False)
    assert partial_preds["probabilities"] == pytest.approx(full_preds["probabilities"], abs=1e-5)


def test_stage1_persistent_oom_at_batch_size_1_preserves_existing_checkpoint(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:4].copy()
    val_df = synthetic_prepared_df.iloc[4:8].copy()
    out_dir = tmp_path / "stage1_existing_ckpt"
    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel_meta = '{"sentinel": "stage1_keep"}\n'
    sentinel_weights = "sentinel-weights"
    (out_dir / "stage1_meta.json").write_text(sentinel_meta, encoding="utf-8")
    (out_dir / "config.json").write_text(sentinel_weights, encoding="utf-8")

    from transformers import RobertaForSequenceClassification

    def always_oom(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise torch.OutOfMemoryError("Simulated persistent CUDA OOM at batch_size=1")

    monkeypatch.setattr(RobertaForSequenceClassification, "forward", always_oom)

    cfg = _make_stage1_cfg(tiny_roberta_dir, batch_size=1, grad_accum_steps=1, epochs=1)
    with pytest.raises(torch.OutOfMemoryError, match="batch_size=1"):
        train_stage1(train_df, val_df, cfg, out_dir, seed=42, prefer_cuda=False)

    assert (out_dir / "stage1_meta.json").read_text(encoding="utf-8") == sentinel_meta
    assert (out_dir / "config.json").read_text(encoding="utf-8") == sentinel_weights
    staging_leftovers = [p for p in tmp_path.iterdir() if ".staging." in p.name]
    assert staging_leftovers == []


def test_stage1_loader_rejects_pickle_only_checkpoint_without_safetensors(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "stage1_safetensors_only"
    cfg = _make_stage1_cfg(tiny_roberta_dir, epochs=1, batch_size=2)
    train_stage1(
        synthetic_prepared_df.iloc[:6].copy(),
        synthetic_prepared_df.iloc[6:10].copy(),
        cfg,
        out_dir,
        seed=42,
        prefer_cuda=False,
    )

    meta = json.loads((out_dir / "stage1_meta.json").read_text(encoding="utf-8"))
    assert "amp_dtype" in meta["device_profile"]

    safetensors_path = out_dir / "model.safetensors"
    assert safetensors_path.exists()
    safetensors_path.unlink()
    (out_dir / "pytorch_model.bin").write_bytes(b"fake-pickle-weights")

    with pytest.raises(OSError):
        load_stage1_model(out_dir, prefer_cuda=False)


def test_stage1_oom_inside_scaler_step_resets_grad_scaler_and_retries(
    tiny_roberta_dir: Path,
    synthetic_prepared_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df = synthetic_prepared_df.iloc[:4].copy()
    val_df = synthetic_prepared_df.iloc[4:8].copy()
    out_dir = tmp_path / "stage1_scaler_oom"
    cfg = _make_stage1_cfg(tiny_roberta_dir, batch_size=2, grad_accum_steps=1, epochs=1)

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

    summary = train_stage1(train_df, val_df, cfg, out_dir, seed=42, prefer_cuda=False)
    assert oom_triggered == 1
    assert step_calls >= 2
    assert summary["effective_batch_size"] == 1
    assert (out_dir / "stage1_meta.json").exists()
