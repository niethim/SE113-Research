"""Stage 2 CodeT5 tagged patch generator: training, checkpoint I/O, and deterministic inference."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from ci_pipeline.contracts import (
    FailureType,
    FormatConfig,
    Stage2PatchTrainConfig,
    normalize_failure_type,
)
from ci_pipeline.data.formatter import (
    format_stage2_series,
    format_tagged_patches,
    parse_tagged_patches,
)
from ci_pipeline.eval.metrics import compute_patch_metrics
from ci_pipeline.models.runtime import (
    DeviceProfile,
    build_warmup_cosine_scheduler,
    check_finite_loss,
    cleanup_cuda_memory,
    enable_memory_savers,
    resolve_device_profile,
    run_with_oom_backoff,
    save_checkpoint_atomically,
    set_global_seed,
)

META_FILENAME = "stage2_patch_meta.json"
_AMP_DTYPE_MAP: dict[str, torch.dtype] = {
    "torch.bfloat16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
    "float16": torch.float16,
    "torch.float32": torch.float32,
    "float32": torch.float32,
}


def _profile_to_dict(profile: DeviceProfile) -> dict[str, Any]:
    return {
        "device": str(profile.device),
        "is_cuda": profile.is_cuda,
        "vram_mb": profile.vram_mb,
        "use_fp16": profile.use_fp16,
        "low_vram_mode": profile.low_vram_mode,
        "amp_dtype": str(profile.amp_dtype),
    }


def _parse_amp_dtype(raw: Any) -> torch.dtype | None:
    if isinstance(raw, torch.dtype):
        return raw
    if isinstance(raw, str):
        return _AMP_DTYPE_MAP.get(raw.strip().lower())
    return None


def _resolve_inference_amp(
    meta: dict[str, Any],
    device: torch.device,
) -> tuple[bool, torch.dtype]:
    if device.type != "cuda":
        return False, torch.float32
    saved_profile = meta.get("device_profile")
    if isinstance(saved_profile, dict):
        saved_use_fp16 = bool(saved_profile.get("use_fp16", False))
        if not saved_use_fp16:
            return False, torch.float32
        saved_dtype = _parse_amp_dtype(saved_profile.get("amp_dtype"))
        if saved_dtype == torch.float32:
            return False, torch.float32
        if saved_dtype == torch.bfloat16:
            bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
            if callable(bf16_fn) and bf16_fn():
                return True, torch.bfloat16
            return False, torch.float32
        if saved_dtype == torch.float16:
            return True, torch.float16
    fallback = resolve_device_profile("auto", prefer_cuda=True, prefer_bf16_or_fp32=True)
    return fallback.use_fp16, fallback.amp_dtype


def _safe_target_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    if not isinstance(value, (list, tuple, dict)):
        try:
            is_na = pd.isna(value)
        except (TypeError, ValueError):
            return str(value).strip()
        if isinstance(is_na, bool) and is_na:
            return ""
        if not hasattr(is_na, "__len__") and bool(is_na):
            return ""
    return str(value).strip()


def _extract_target_patches(df: pd.DataFrame) -> list[str]:
    """Extract ground-truth tagged patches from target_tagged_patch or fall back to 5 patch cols."""
    if df.empty:
        return []
    if "target_tagged_patch" in df.columns:
        return [_safe_target_str(v) for v in df["target_tagged_patch"].tolist()]
    return [format_tagged_patches(row).strip() for row in df.to_dict(orient="records")]


def _filter_patch_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows to failure_type != PASS and non-empty ground-truth tagged patch."""
    if df.empty:
        return df.iloc[:0].copy()
    if "failure_type" not in df.columns:
        raise ValueError("Missing required column 'failure_type' for Stage 2 patch filtering.")

    targets = _extract_target_patches(df)
    keep_positions: list[int] = []
    for pos, (raw_ft, target) in enumerate(
        zip(df["failure_type"].tolist(), targets, strict=True)
    ):
        canonical = normalize_failure_type(raw_ft)
        if canonical != FailureType.PASS and target:
            keep_positions.append(pos)

    if not keep_positions:
        return df.iloc[:0].copy()
    return df.iloc[keep_positions].reset_index(drop=True).copy()


def filter_patch_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Filter strictly to failing rows with non-empty ground-truth tagged patches.

    Raises ValueError if zero trainable patch rows exist.
    """
    filtered = _filter_patch_rows(df)
    if filtered.empty:
        raise ValueError(
            "Zero trainable patch rows found: requires failure_type != 'PASS' "
            "and a non-empty ground-truth tagged patch."
        )
    return filtered


def prepare_seq2seq_labels(
    target_input_ids: torch.Tensor,
    pad_token_id: int | None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Clone target token IDs and replace pad positions with -100 so they are ignored by CE loss."""
    labels = target_input_ids.clone()
    if attention_mask is not None:
        labels[attention_mask == 0] = -100
    elif pad_token_id is not None:
        labels[labels == pad_token_id] = -100
    return labels


def _ensure_pad_token(tokenizer: Any) -> int | None:
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer.pad_token_id


def _run_accum_window(
    model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    profile: DeviceProfile,
    cfg: Stage2PatchTrainConfig,
    pad_token_id: int | None,
    train_sources: list[str],
    train_targets: list[str],
    window_indices: list[int],
    micro_bs: int,
    step_base: int,
) -> tuple[float, int]:
    """Run one gradient-accumulation window at micro_bs with NaN/Inf loss checking."""
    optimizer.zero_grad(set_to_none=True)
    micro_batches = [
        window_indices[i : i + micro_bs] for i in range(0, len(window_indices), micro_bs)
    ]
    win_len = float(len(window_indices))
    weighted_loss_sum = 0.0
    local_step = step_base
    unscaled = False

    try:
        for batch_idxs in micro_batches:
            local_step += 1
            src_batch = [train_sources[i] for i in batch_idxs]
            tgt_batch = [train_targets[i] for i in batch_idxs]

            src_enc = tokenizer(
                src_batch,
                max_length=cfg.max_source_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            tgt_enc = tokenizer(
                text_target=tgt_batch,
                max_length=cfg.max_target_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )

            input_ids = src_enc["input_ids"].to(profile.device)
            attention_mask = src_enc["attention_mask"].to(profile.device)
            tgt_attention_mask = (
                tgt_enc["attention_mask"].to(profile.device)
                if "attention_mask" in tgt_enc
                else None
            )
            labels = prepare_seq2seq_labels(
                tgt_enc["input_ids"].to(profile.device),
                pad_token_id=pad_token_id,
                attention_mask=tgt_attention_mask,
            )

            with torch.amp.autocast("cuda", enabled=profile.use_fp16, dtype=profile.amp_dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                raw_loss = outputs.loss

            loss_val = check_finite_loss(
                raw_loss,
                step=local_step,
                stage="stage2_patch",
            )
            weight = len(batch_idxs) / win_len
            weighted_loss_sum += loss_val * weight
            scaler.scale(raw_loss * weight).backward()

        if scaler.is_enabled():
            unscaled = True
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        unscaled = False
        optimizer.zero_grad(set_to_none=True)
        return weighted_loss_sum, local_step
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        if unscaled and scaler.is_enabled():
            try:
                scaler.update()
            except AssertionError:
                scaler.update(new_scale=scaler.get_scale())
        raise


def _generate_raw_patches(
    model: Any,
    tokenizer: Any,
    sources: list[str],
    device: torch.device,
    batch_size: int,
    max_source_length: int,
    max_new_tokens: int,
    num_beams: int,
    use_fp16: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> list[str]:
    """Generate raw tagged patch strings deterministically in OOM-safe mini-batches."""
    if not sources:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    predictions: list[str] = []
    current_bs = batch_size
    start = 0

    with torch.no_grad():
        while start < len(sources):
            chunk = sources[start : start + current_bs]

            def _gen_chunk(micro_bs: int, _chunk: list[str] = chunk) -> list[str]:
                out_texts: list[str] = []
                for sub_start in range(0, len(_chunk), micro_bs):
                    sub_texts = _chunk[sub_start : sub_start + micro_bs]
                    enc = tokenizer(
                        sub_texts,
                        max_length=max_source_length,
                        truncation=True,
                        padding=True,
                        return_tensors="pt",
                    )
                    input_ids = enc["input_ids"].to(device)
                    attention_mask = enc["attention_mask"].to(device)
                    with torch.amp.autocast("cuda", enabled=use_fp16, dtype=amp_dtype):
                        gen_ids = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=max_new_tokens,
                            num_beams=num_beams,
                            do_sample=False,
                        )
                    decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                    out_texts.extend(text.strip() for text in decoded)
                return out_texts

            chunk_preds, used_bs = run_with_oom_backoff(current_bs, _gen_chunk)
            predictions.extend(chunk_preds)
            start += len(chunk)
            current_bs = used_bs

    return predictions


def train_stage2_patch(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: Stage2PatchTrainConfig,
    output_dir: str | Path,
    format_cfg: FormatConfig | None = None,
    seed: int = 42,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    """Train Stage 2 CodeT5 tagged patch generator with 4 GB VRAM guardrails and atomic save."""
    set_global_seed(seed)
    profile = resolve_device_profile(
        cfg.fp16,
        prefer_cuda=prefer_cuda,
        prefer_bf16_or_fp32=True,
    )
    fmt_cfg = format_cfg or FormatConfig()

    filtered_train = filter_patch_training_rows(train_df)
    filtered_val = _filter_patch_rows(val_df)

    # Strictly project source inputs through the Stage 2 leakage firewall (never reads T2 cols).
    train_sources = format_stage2_series(filtered_train, fmt_cfg)
    train_targets = _extract_target_patches(filtered_train)

    val_sources = format_stage2_series(filtered_val, fmt_cfg)
    val_targets = _extract_target_patches(filtered_val)

    out_path = Path(output_dir)
    model: Any = None
    tokenizer: Any = None
    optimizer: torch.optim.Optimizer | None = None
    scaler: Any = None

    try:
        is_local_model = Path(cfg.model_name_or_path).exists()
        tok_kwargs: dict[str, Any] = {"trust_remote_code": False}
        model_kwargs: dict[str, Any] = {"trust_remote_code": False}
        if is_local_model:
            tok_kwargs["local_files_only"] = True
            model_kwargs["local_files_only"] = True
            model_kwargs["use_safetensors"] = True

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, **tok_kwargs)
        pad_token_id = _ensure_pad_token(tokenizer)
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name_or_path, **model_kwargs)
        model.to(profile.device)
        enable_memory_savers(model, cfg.gradient_checkpointing)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=profile.use_grad_scaler)

        n_train = len(train_sources)
        current_bs = cfg.batch_size
        global_step = 0
        epoch_losses: list[float] = []
        steps_per_epoch = max(
            1,
            (n_train + (cfg.batch_size * cfg.grad_accum_steps) - 1)
            // (cfg.batch_size * cfg.grad_accum_steps),
        )
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            total_steps=steps_per_epoch * cfg.epochs,
            warmup_ratio=0.1,
        )

        for epoch in range(cfg.epochs):
            model.train()
            if cfg.gradient_checkpointing and hasattr(model.config, "use_cache"):
                model.config.use_cache = False

            gen = torch.Generator()
            gen.manual_seed(seed + epoch)
            perm = torch.randperm(n_train, generator=gen).tolist()

            epoch_loss_sum = 0.0
            idx = 0
            while idx < n_train:
                window_size = current_bs * cfg.grad_accum_steps
                window_indices = perm[idx : idx + window_size]
                init_bs = min(current_bs, len(window_indices))

                (win_loss, global_step), used_bs = run_with_oom_backoff(
                    init_bs,
                    lambda micro_bs, _win=window_indices, _step=global_step: _run_accum_window(
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scaler=scaler,
                        profile=profile,
                        cfg=cfg,
                        pad_token_id=pad_token_id,
                        train_sources=train_sources,
                        train_targets=train_targets,
                        window_indices=_win,
                        micro_bs=micro_bs,
                        step_base=_step,
                    ),
                )
                if used_bs < init_bs:
                    current_bs = used_bs
                scheduler.step()
                epoch_loss_sum += win_loss * len(window_indices)
                idx += len(window_indices)

            epoch_losses.append(epoch_loss_sum / float(n_train))

        # Re-enable KV cache for validation generation and saved checkpoint defaults.
        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True

        if val_sources:
            val_preds = _generate_raw_patches(
                model=model,
                tokenizer=tokenizer,
                sources=val_sources,
                device=profile.device,
                batch_size=cfg.eval_batch_size,
                max_source_length=cfg.max_source_length,
                max_new_tokens=cfg.max_target_length,
                num_beams=cfg.num_beams,
                use_fp16=profile.use_fp16,
                amp_dtype=profile.amp_dtype,
            )
            val_metrics = compute_patch_metrics(val_targets, val_preds)
        else:
            val_metrics = compute_patch_metrics([], [])

        meta: dict[str, Any] = {
            "max_source_length": cfg.max_source_length,
            "max_target_length": cfg.max_target_length,
            "num_beams": cfg.num_beams,
            "format_cfg": fmt_cfg.model_dump(),
            "val_metrics": val_metrics,
            "seed": seed,
            "device_profile": _profile_to_dict(profile),
        }
        save_checkpoint_atomically(
            output_dir=out_path,
            model=model,
            tokenizer=tokenizer,
            meta_filename=META_FILENAME,
            meta=meta,
        )

        return {
            "output_dir": str(out_path),
            "device": str(profile.device),
            "used_fp16": profile.use_fp16,
            "effective_batch_size": current_bs,
            "train_samples": n_train,
            "val_samples": len(val_sources),
            "train_loss_history": epoch_losses,
            "val_metrics": val_metrics,
            "seed": seed,
        }
    finally:
        optimizer = None
        scaler = None
        model = None
        tokenizer = None
        cleanup_cuda_memory()


def load_stage2_patch(
    model_dir: str | Path,
    prefer_cuda: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load a saved Stage 2 CodeT5 patch generator, tokenizer, and metadata in eval mode."""
    model_path = Path(model_dir)
    meta_path = model_path / META_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(f"Stage 2 patch checkpoint directory does not exist: {model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing Stage 2 patch metadata file: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    profile = resolve_device_profile("auto", prefer_cuda=prefer_cuda, prefer_bf16_or_fp32=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    _ensure_pad_token(tokenizer)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.to(profile.device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    return model, tokenizer, meta


def predict_stage2_patch(
    df: pd.DataFrame,
    model_dir: str | Path,
    batch_size: int = 2,
    max_new_tokens: int | None = None,
    num_beams: int | None = None,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    """Generate raw tagged patch strings and parsed 5-key patch dicts for Stage 2 rows."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Stage 2 patch checkpoint directory does not exist: {model_path}")

    if df.empty:
        return {"raw_patches": [], "parsed_patches": []}

    model: Any = None
    tokenizer: Any = None
    try:
        model, tokenizer, meta = load_stage2_patch(model_path, prefer_cuda=prefer_cuda)
        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True

        fmt_cfg = (
            FormatConfig.model_validate(meta["format_cfg"])
            if "format_cfg" in meta
            else FormatConfig()
        )
        sources = format_stage2_series(df, fmt_cfg)

        max_source_length = int(meta.get("max_source_length", 512))
        gen_max_new_tokens = int(
            max_new_tokens if max_new_tokens is not None else meta.get("max_target_length", 256)
        )
        gen_num_beams = int(num_beams if num_beams is not None else meta.get("num_beams", 2))
        if gen_max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {gen_max_new_tokens}")
        if gen_num_beams < 1:
            raise ValueError(f"num_beams must be >= 1, got {gen_num_beams}")

        device = next(model.parameters()).device
        use_fp16, amp_dtype = _resolve_inference_amp(meta, device=device)

        raw_patches = _generate_raw_patches(
            model=model,
            tokenizer=tokenizer,
            sources=sources,
            device=device,
            batch_size=batch_size,
            max_source_length=max_source_length,
            max_new_tokens=gen_max_new_tokens,
            num_beams=gen_num_beams,
            use_fp16=use_fp16,
            amp_dtype=amp_dtype,
        )
        parsed_patches = [parse_tagged_patches(raw) for raw in raw_patches]
        return {
            "raw_patches": raw_patches,
            "parsed_patches": parsed_patches,
        }
    finally:
        model = None
        tokenizer = None
        cleanup_cuda_memory()
