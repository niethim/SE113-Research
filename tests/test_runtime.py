"""Unit tests for 4 GB VRAM runtime utilities, determinism, OOM backoff, and atomic writes."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import T5Config, T5ForConditionalGeneration

from ci_pipeline.models.runtime import (
    DeviceProfile,
    atomic_write_json,
    atomic_write_text,
    check_finite_loss,
    cleanup_cuda_memory,
    enable_memory_savers,
    resolve_device_profile,
    run_with_oom_backoff,
    save_checkpoint_atomically,
    set_global_seed,
)


def test_set_global_seed_produces_deterministic_random_numpy_and_torch() -> None:
    set_global_seed(1234)
    assert os.environ["PYTHONHASHSEED"] == "1234"
    py_first = [random.random() for _ in range(3)]
    np_first = np.random.rand(4).tolist()
    torch_first = torch.randn(4).tolist()

    set_global_seed(1234)
    py_second = [random.random() for _ in range(3)]
    np_second = np.random.rand(4).tolist()
    torch_second = torch.randn(4).tolist()

    assert py_first == py_second
    assert np_first == np_second
    assert torch_first == torch_second


def test_resolve_device_profile_cpu_never_enables_cuda_fp16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    for fp16_setting in ("auto", "true", "false", True, False):
        profile = resolve_device_profile(fp16_setting=fp16_setting, prefer_cuda=True)
        assert isinstance(profile, DeviceProfile)
        assert profile.device == torch.device("cpu")
        assert profile.is_cuda is False
        assert profile.vram_mb == 0
        assert profile.use_fp16 is False
        assert profile.low_vram_mode is False


def test_resolve_device_profile_mocked_4gb_rtx_a500_enables_low_vram_and_fp16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=4096 * 1024 * 1024),
    )

    auto_profile = resolve_device_profile(fp16_setting="auto", prefer_cuda=True)
    assert auto_profile.device.type == "cuda"
    assert auto_profile.is_cuda is True
    assert auto_profile.vram_mb == 4096
    assert auto_profile.use_fp16 is True
    assert auto_profile.low_vram_mode is True
    assert auto_profile.amp_dtype == torch.bfloat16
    assert auto_profile.use_grad_scaler is False

    fp32_profile = resolve_device_profile(fp16_setting="false", prefer_cuda=True)
    assert fp32_profile.is_cuda is True
    assert fp32_profile.use_fp16 is False
    assert fp32_profile.low_vram_mode is True
    assert fp32_profile.amp_dtype == torch.float32
    assert fp32_profile.use_grad_scaler is False

    cpu_forced = resolve_device_profile(fp16_setting="true", prefer_cuda=False)
    assert cpu_forced.device == torch.device("cpu")
    assert cpu_forced.is_cuda is False
    assert cpu_forced.use_fp16 is False
    assert cpu_forced.low_vram_mode is False
    assert cpu_forced.amp_dtype == torch.float32
    assert cpu_forced.use_grad_scaler is False


def test_resolve_device_profile_mocked_16gb_gpu_disables_low_vram_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=16384 * 1024 * 1024),
    )

    profile = resolve_device_profile(fp16_setting=True, prefer_cuda=True)
    assert profile.is_cuda is True
    assert profile.vram_mb == 16384
    assert profile.use_fp16 is True
    assert profile.low_vram_mode is False
    assert profile.amp_dtype == torch.bfloat16
    assert profile.use_grad_scaler is False


def test_resolve_device_profile_ampere_bf16_and_pre_ampere_codet5_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=4096 * 1024 * 1024),
    )

    # Ampere GPU (bf16 supported): selects bfloat16 with GradScaler disabled.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    ampere = resolve_device_profile(
        fp16_setting="auto",
        prefer_cuda=True,
        prefer_bf16_or_fp32=True,
    )
    assert ampere.use_fp16 is True
    assert ampere.amp_dtype == torch.bfloat16
    assert ampere.use_grad_scaler is False

    # Pre-Ampere GPU (no bf16): prefer_bf16_or_fp32=True under auto falls back to fp32.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    pre_ampere_codet5 = resolve_device_profile(
        fp16_setting="auto",
        prefer_cuda=True,
        prefer_bf16_or_fp32=True,
    )
    assert pre_ampere_codet5.use_fp16 is False
    assert pre_ampere_codet5.amp_dtype == torch.float32
    assert pre_ampere_codet5.use_grad_scaler is False

    # Pre-Ampere GPU without prefer_bf16_or_fp32: uses float16 + GradScaler enabled.
    pre_ampere_codebert = resolve_device_profile(
        fp16_setting="auto",
        prefer_cuda=True,
        prefer_bf16_or_fp32=False,
    )
    assert pre_ampere_codebert.use_fp16 is True
    assert pre_ampere_codebert.amp_dtype == torch.float16
    assert pre_ampere_codebert.use_grad_scaler is True


def test_resolve_device_profile_rejects_invalid_fp16_setting() -> None:
    with pytest.raises(ValueError, match="fp16_setting"):
        resolve_device_profile(fp16_setting="invalid_mode")  # type: ignore[arg-type]


def test_enable_memory_savers_enables_grad_checkpointing_and_disables_use_cache() -> None:
    cfg = T5Config(
        vocab_size=32,
        d_model=16,
        d_kv=8,
        d_ff=32,
        num_layers=1,
        num_heads=2,
        use_cache=True,
    )
    model = T5ForConditionalGeneration(cfg)
    assert model.config.use_cache is True

    enable_memory_savers(model, gradient_checkpointing=False)
    assert model.config.use_cache is True

    enable_memory_savers(model, gradient_checkpointing=True)
    assert model.config.use_cache is False
    assert model.is_gradient_checkpointing is True


def test_enable_memory_savers_handles_plain_torch_module() -> None:
    plain_module = torch.nn.Linear(4, 2)
    enable_memory_savers(plain_module, gradient_checkpointing=True)


def test_cleanup_cuda_memory_calls_empty_cache_only_when_cuda_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    cleanup_cuda_memory()
    assert calls == []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cleanup_cuda_memory()
    assert calls == ["empty"]


def test_check_finite_loss_returns_float_for_valid_tensor() -> None:
    loss = torch.tensor(0.425, requires_grad=True)
    val = check_finite_loss(loss, step=7, stage="stage1")
    assert isinstance(val, float)
    assert val == pytest.approx(0.425, rel=1e-6)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_check_finite_loss_raises_floating_point_error_on_non_finite(bad_value: float) -> None:
    loss = torch.tensor(bad_value)
    with pytest.raises(FloatingPointError, match="stage2_patch"):
        check_finite_loss(loss, step=12, stage="stage2_patch")


def test_run_with_oom_backoff_recovers_by_halving_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_calls = 0

    def fake_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    monkeypatch.setattr("ci_pipeline.models.runtime.cleanup_cuda_memory", fake_cleanup)

    attempts: list[int] = []

    def step_fn(bs: int) -> str:
        attempts.append(bs)
        if bs > 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return f"ok-{bs}"

    result, effective_bs = run_with_oom_backoff(batch_size=8, step_fn=step_fn)
    assert result == "ok-2"
    assert effective_bs == 2
    assert attempts == [8, 4, 2]
    assert cleanup_calls == 2


def test_run_with_oom_backoff_handles_runtime_error_oom_message() -> None:
    attempts: list[int] = []

    def step_fn(bs: int) -> int:
        attempts.append(bs)
        if bs > 1:
            raise RuntimeError("CUDA error: out of memory when allocating tensor")
        return 99

    result, effective_bs = run_with_oom_backoff(batch_size=2, step_fn=step_fn)
    assert result == 99
    assert effective_bs == 1
    assert attempts == [2, 1]


def test_run_with_oom_backoff_reraises_loudly_at_batch_size_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_calls = 0

    def fake_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    monkeypatch.setattr("ci_pipeline.models.runtime.cleanup_cuda_memory", fake_cleanup)

    def always_oom(bs: int) -> None:
        raise torch.OutOfMemoryError(f"OOM even at batch_size={bs}")

    with pytest.raises(torch.OutOfMemoryError, match="batch_size=1"):
        run_with_oom_backoff(batch_size=2, step_fn=always_oom)
    assert cleanup_calls == 2


def test_run_with_oom_backoff_does_not_swallow_non_oom_runtime_errors() -> None:
    attempts: list[int] = []

    def bad_step(bs: int) -> None:
        attempts.append(bs)
        raise RuntimeError("shape mismatch in matmul")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        run_with_oom_backoff(batch_size=4, step_fn=bad_step)
    assert attempts == [4]


def test_run_with_oom_backoff_rejects_non_positive_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        run_with_oom_backoff(batch_size=0, step_fn=lambda bs: bs)


def test_atomic_write_text_and_json_create_dirs_and_replace_cleanly(tmp_path: Path) -> None:
    text_path = tmp_path / "nested" / "report.md"
    out_text = atomic_write_text("# First\n", text_path)
    assert out_text == text_path
    assert text_path.read_text(encoding="utf-8") == "# First\n"

    atomic_write_text("# Updated\n", text_path)
    assert text_path.read_text(encoding="utf-8") == "# Updated\n"
    leftover_tmps = [p for p in text_path.parent.iterdir() if p.suffix == ".tmp"]
    assert leftover_tmps == []

    json_path = tmp_path / "nested" / "metrics.json"
    payload = {"accuracy": 0.95, "labels": ["TYPE_A", "TYPE_B"]}
    out_json = atomic_write_json(payload, json_path)
    assert out_json == json_path
    assert json.loads(json_path.read_text(encoding="utf-8")) == payload


def test_atomic_write_json_rejects_nan_values(tmp_path: Path) -> None:
    json_path = tmp_path / "bad.json"
    with pytest.raises(ValueError):
        atomic_write_json({"score": float("nan")}, json_path)
    assert not json_path.exists()


def test_set_global_seed_also_seeds_cuda_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    seeded: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: seeded.append(s))
    set_global_seed(77)
    assert len(seeded) >= 1
    assert all(s == 77 for s in seeded)


def test_atomic_write_text_cleans_up_temp_file_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_replace(src: object, dst: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    target = tmp_path / "failed.txt"
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_text("content", target)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_save_checkpoint_atomically_writes_safetensors_and_removes_stale_bin(
    tiny_t5_dir: Path,
    tmp_path: Path,
) -> None:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tiny_t5_dir, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        tiny_t5_dir,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    )

    out_dir = tmp_path / "atomic_ckpt"
    out_dir.mkdir(parents=True, exist_ok=True)
    stale_bin = out_dir / "pytorch_model.bin"
    stale_bin.write_bytes(b"stale-pickle-payload")
    assert stale_bin.exists()

    saved_dir = save_checkpoint_atomically(
        output_dir=out_dir,
        model=model,
        tokenizer=tokenizer,
        meta_filename="checkpoint_meta.json",
        meta={"version": 1},
    )

    assert saved_dir == out_dir.resolve()
    assert (out_dir / "model.safetensors").exists()
    assert not stale_bin.exists()
    assert json.loads((out_dir / "checkpoint_meta.json").read_text(encoding="utf-8")) == {
        "version": 1
    }

