"""4 GB VRAM runtime utilities, deterministic seeding, OOM backoff, and atomic file writes."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

LOW_VRAM_THRESHOLD_MB = 6144


@dataclass(frozen=True)
class DeviceProfile:
    """Resolved execution device and 4 GB VRAM memory-safety flags."""

    device: torch.device
    is_cuda: bool
    vram_mb: int
    use_fp16: bool
    low_vram_mode: bool
    amp_dtype: torch.dtype = torch.float32
    use_grad_scaler: bool = False


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, PyTorch (CPU & CUDA), cuDNN determinism, and PYTHONHASHSEED."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _parse_fp16_setting(fp16_setting: Literal["auto", "true", "false"] | bool) -> bool:
    if isinstance(fp16_setting, bool):
        return fp16_setting
    if isinstance(fp16_setting, str):
        normalized = fp16_setting.strip().lower()
        if normalized in {"auto", "true", "auto_cuda"}:
            return True
        if normalized == "false":
            return False
    raise ValueError(
        f"Invalid fp16_setting {fp16_setting!r}. Expected 'auto', 'true', 'false', or bool."
    )


def resolve_device_profile(
    fp16_setting: Literal["auto", "true", "false"] | bool = "auto",
    prefer_cuda: bool = True,
    prefer_bf16_or_fp32: bool = False,
) -> DeviceProfile:
    """Detect CUDA device + VRAM capacity and resolve safe AMP dtype / low-VRAM flags.

    When ``prefer_bf16_or_fp32=True`` (recommended for T5/CodeT5 seq2seq models that
    overflow fp16 dynamic range), uses ``bfloat16`` on GPUs that support it (e.g. Ampere
    RTX A500) and falls back to ``fp32`` under ``fp16='auto'`` on older GPUs lacking bf16.
    """
    wants_amp = _parse_fp16_setting(fp16_setting)
    is_auto = isinstance(fp16_setting, str) and fp16_setting.strip().lower() in {
        "auto",
        "auto_cuda",
    }
    is_cuda = bool(prefer_cuda and torch.cuda.is_available())
    if is_cuda:
        device = torch.device("cuda")
        vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024**2))
    else:
        device = torch.device("cpu")
        vram_mb = 0

    low_vram_mode = bool(is_cuda and vram_mb <= LOW_VRAM_THRESHOLD_MB)
    bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
    bf16_supported = bool(is_cuda and callable(bf16_fn) and bf16_fn())

    if is_cuda and wants_amp:
        if bf16_supported:
            use_amp = True
            amp_dtype = torch.bfloat16
        elif prefer_bf16_or_fp32 and is_auto:
            use_amp = False
            amp_dtype = torch.float32
        else:
            use_amp = True
            amp_dtype = torch.float16
    else:
        use_amp = False
        amp_dtype = torch.float32

    use_grad_scaler = bool(use_amp and amp_dtype == torch.float16)
    return DeviceProfile(
        device=device,
        is_cuda=is_cuda,
        vram_mb=vram_mb,
        use_fp16=use_amp,
        low_vram_mode=low_vram_mode,
        amp_dtype=amp_dtype,
        use_grad_scaler=use_grad_scaler,
    )


def enable_memory_savers(model: torch.nn.Module, gradient_checkpointing: bool) -> None:
    """Enable gradient checkpointing and disable seq2seq KV cache when supported."""
    if not gradient_checkpointing:
        return
    enable_fn = getattr(model, "gradient_checkpointing_enable", None)
    if callable(enable_fn):
        enable_fn()
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "use_cache"):
        config.use_cache = False


def cleanup_cuda_memory() -> None:
    """Run Python GC and release cached CUDA allocator blocks when CUDA is active."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_finite_loss(loss: torch.Tensor, step: int, stage: str) -> float:
    """Validate scalar loss is finite (not NaN/Inf) before backward or checkpointing."""
    loss_val = float(loss.detach().cpu().item())
    if not math.isfinite(loss_val):
        raise FloatingPointError(
            f"Non-finite loss ({loss_val}) detected at step {step} in stage '{stage}'"
        )
    return loss_val


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to 10% of peak learning rate."""
    total = max(1, int(total_steps))
    warmup = max(0, int(round(total * warmup_ratio)))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    bank_embeddings: torch.Tensor | None = None,
    bank_labels: torch.Tensor | None = None,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Supervised Contrastive Loss (Khosla et al., 2020) with optional detached anchor bank."""
    anchors = torch.nn.functional.normalize(embeddings.float(), p=2, dim=-1)
    if bank_embeddings is not None and bank_labels is not None and bank_embeddings.numel() > 0:
        all_emb = torch.cat([anchors, bank_embeddings.detach().float()], dim=0)
        all_lbl = torch.cat([labels, bank_labels.detach()], dim=0)
    else:
        all_emb = anchors
        all_lbl = labels

    n_anc = anchors.shape[0]
    n_all = all_emb.shape[0]
    if n_all < 2:
        return anchors.new_tensor(0.0)

    sim = torch.matmul(anchors, all_emb.T) / max(float(temperature), 1e-4)
    self_mask = torch.zeros((n_anc, n_all), dtype=torch.bool, device=anchors.device)
    self_mask.scatter_(1, torch.arange(n_anc, device=anchors.device).unsqueeze(1), True)

    sim_masked = sim.masked_fill(self_mask, float("-inf"))
    logits_max, _ = sim_masked.max(dim=1, keepdim=True)
    logits = sim - logits_max.detach()
    exp_logits = torch.exp(logits).masked_fill(self_mask, 0.0)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))

    pos_mask = (labels.unsqueeze(1) == all_lbl.unsqueeze(0)) & (~self_mask)
    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return anchors.new_tensor(0.0)

    mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_counts[valid].float()
    return -mean_log_prob_pos.mean()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def run_with_oom_backoff[T](batch_size: int, step_fn: Callable[[int], T]) -> tuple[T, int]:
    """Run step_fn(batch_size), halving batch_size on CUDA OOM down to 1 before re-raising."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    current_bs = batch_size
    while True:
        oom_retry = False
        try:
            result = step_fn(current_bs)
            return result, current_bs
        except BaseException as exc:
            if not _is_oom_error(exc):
                raise
            if current_bs <= 1:
                cleanup_cuda_memory()
                raise
            oom_retry = True
        # Exit except block before GC/empty_cache so exc.__traceback__ drops CUDA frame refs.
        if oom_retry:
            cleanup_cuda_memory()
            current_bs = max(1, current_bs // 2)


def atomic_write_text(text: str, path: str | Path) -> Path:
    """Atomically write UTF-8 text via a same-directory temp file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(data: Any, path: str | Path) -> Path:
    """Atomically write strict JSON (disallowing NaN/Inf) via temp file and os.replace."""
    serialized = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(serialized, path)


def save_checkpoint_atomically(
    output_dir: str | Path,
    model: Any,
    tokenizer: Any,
    meta_filename: str,
    meta: dict[str, Any],
) -> Path:
    """Stage safetensors model, tokenizer, and metadata in a sibling temp dir, then swap."""
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{target_dir.name}.staging.", dir=target_dir.parent)
    )
    try:
        model.save_pretrained(staging_dir, safe_serialization=True)
        tokenizer.save_pretrained(staging_dir)
        atomic_write_json(meta, staging_dir / meta_filename)
        staged_files = sorted(p for p in staging_dir.iterdir() if p.is_file())
        meta_first = [p for p in staged_files if p.name != meta_filename]
        meta_last = [p for p in staged_files if p.name == meta_filename]
        for src in meta_first + meta_last:
            os.replace(src, target_dir / src.name)
        # Remove any stale pickle weight file so local checkpoints stay strictly safetensors.
        stale_bin = target_dir / "pytorch_model.bin"
        if stale_bin.exists():
            stale_bin.unlink(missing_ok=True)
        return target_dir
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
