"""Stage 1 binary defect screener (CodeBERT): training, calibration, persistence & inference."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ci_pipeline.contracts import FormatConfig, Stage1TrainConfig, is_risky_label
from ci_pipeline.data.formatter import format_stage1_series
from ci_pipeline.eval.metrics import calibrate_stage1_threshold, compute_stage1_metrics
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
    supervised_contrastive_loss,
)

STAGE1_META_FILENAME = "stage1_meta.json"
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


def _resolve_inference_profile(meta: dict[str, Any], prefer_cuda: bool) -> DeviceProfile:
    saved_profile = meta.get("device_profile") or {}
    saved_fp16 = bool(saved_profile.get("use_fp16", False))
    profile = resolve_device_profile(fp16_setting=saved_fp16, prefer_cuda=prefer_cuda)
    if not (profile.is_cuda and saved_fp16):
        return profile
    saved_dtype = _parse_amp_dtype(saved_profile.get("amp_dtype"))
    if saved_dtype is None:
        return profile
    if saved_dtype == torch.float32:
        return DeviceProfile(
            device=profile.device,
            is_cuda=profile.is_cuda,
            vram_mb=profile.vram_mb,
            use_fp16=False,
            low_vram_mode=profile.low_vram_mode,
            amp_dtype=torch.float32,
            use_grad_scaler=False,
        )
    if saved_dtype == torch.bfloat16:
        bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
        if not (callable(bf16_fn) and bf16_fn()):
            return profile
    return DeviceProfile(
        device=profile.device,
        is_cuda=profile.is_cuda,
        vram_mb=profile.vram_mb,
        use_fp16=True,
        low_vram_mode=profile.low_vram_mode,
        amp_dtype=saved_dtype,
        use_grad_scaler=(saved_dtype == torch.float16),
    )


def _extract_binary_labels(df: pd.DataFrame, split_name: str) -> list[int]:
    if "failure_type" not in df.columns:
        raise ValueError(f"{split_name} DataFrame is missing required 'failure_type' column")
    return [is_risky_label(val) for val in df["failure_type"].tolist()]


def compute_stage1_class_weights(labels: Sequence[int]) -> torch.Tensor | None:
    """Compute balanced inverse-frequency weights for binary classification, or None if 1 class."""
    n_total = len(labels)
    if n_total == 0:
        return None
    n_neg = sum(1 for lbl in labels if int(lbl) == 0)
    n_pos = n_total - n_neg
    if n_neg == 0 or n_pos == 0:
        return None
    w_neg = n_total / (2.0 * n_neg)
    w_pos = n_total / (2.0 * n_pos)
    return torch.tensor([w_neg, w_pos], dtype=torch.float32)


def _predict_positive_probs(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    max_length: int,
    batch_size: int,
    profile: DeviceProfile,
) -> list[float]:
    if not texts:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    model.eval()
    probs: list[float] = []
    effective_bs = batch_size
    idx = 0
    n_items = len(texts)

    with torch.no_grad():
        while idx < n_items:
            chunk_bs = min(effective_bs, n_items - idx)

            def _infer_step(bs: int, start: int = idx) -> list[float]:
                batch_texts = list(texts[start : start + bs])
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(profile.device) for k, v in encoded.items()}
                with torch.amp.autocast("cuda", enabled=profile.use_fp16, dtype=profile.amp_dtype):
                    outputs = model(**encoded)
                batch_probs = torch.softmax(outputs.logits.float(), dim=-1)[:, 1]
                return [float(p) for p in batch_probs.detach().cpu().tolist()]

            batch_probs, used_bs = run_with_oom_backoff(chunk_bs, _infer_step)
            if used_bs < chunk_bs:
                effective_bs = used_bs
            probs.extend(batch_probs)
            idx += used_bs

    return probs


def train_stage1(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: Stage1TrainConfig,
    output_dir: str | Path,
    format_cfg: FormatConfig | None = None,
    seed: int = 42,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    """Fine-tune Stage 1 binary screener, calibrate threshold on val split, and save artifacts."""
    if len(train_df) == 0:
        raise ValueError("train_df must contain at least one row for Stage 1 training")

    resolved_format_cfg = format_cfg or FormatConfig()
    set_global_seed(seed)
    profile = resolve_device_profile(cfg.fp16, prefer_cuda=prefer_cuda)

    train_texts = format_stage1_series(train_df, resolved_format_cfg)
    train_labels = _extract_binary_labels(train_df, "train_df")

    val_texts = format_stage1_series(val_df, resolved_format_cfg) if len(val_df) > 0 else []
    val_labels = _extract_binary_labels(val_df, "val_df") if len(val_df) > 0 else []

    model: Any = None
    tokenizer: Any = None
    optimizer: Any = None
    criterion: Any = None
    weight_tensor: Any = None
    scaler: Any = None
    try:
        is_local_model = Path(cfg.model_name_or_path).exists()
        tok_kwargs: dict[str, Any] = {"trust_remote_code": False}
        model_kwargs: dict[str, Any] = {
            "num_labels": 2,
            "ignore_mismatched_sizes": True,
            "trust_remote_code": False,
        }
        if is_local_model:
            tok_kwargs["local_files_only"] = True
            model_kwargs["local_files_only"] = True
            model_kwargs["use_safetensors"] = True

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, **tok_kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name_or_path,
            **model_kwargs,
        )
        if cfg.freeze_encoder:
            base_model = getattr(model, "base_model", None)
            if base_model is not None:
                for param in base_model.parameters():
                    param.requires_grad = False
        else:
            enable_memory_savers(model, cfg.gradient_checkpointing)
        model.to(profile.device)

        class_weights = compute_stage1_class_weights(train_labels)
        weight_tensor = class_weights.to(profile.device) if class_weights is not None else None
        criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=profile.use_grad_scaler)

        n_train = len(train_texts)
        effective_batch_size = cfg.batch_size
        global_step = 0
        epoch_mean_losses: list[float] = []

        steps_per_epoch = max(1, (n_train + (cfg.batch_size * cfg.grad_accum_steps) - 1) // (cfg.batch_size * cfg.grad_accum_steps))
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            total_steps=steps_per_epoch * cfg.epochs,
            warmup_ratio=cfg.warmup_ratio,
        )
        use_supcon = cfg.supcon_weight > 0.0
        bank_max = 64
        best_val_score = -1.0
        best_state_dict: dict[str, torch.Tensor] | None = None

        for epoch in range(cfg.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            perm = list(range(n_train))
            random.Random(seed + epoch).shuffle(perm)

            epoch_loss_sum = 0.0
            idx = 0
            bank_embs: list[torch.Tensor] = []
            bank_lbls: list[torch.Tensor] = []

            while idx < n_train:
                window_size = effective_batch_size * cfg.grad_accum_steps
                window_indices = perm[idx : idx + window_size]
                init_micro_bs = min(effective_batch_size, len(window_indices))

                def _run_window(
                    micro_bs: int,
                    win_indices: list[int] = window_indices,
                    step_base: int = global_step,
                ) -> tuple[float, int, list[torch.Tensor], list[torch.Tensor]]:
                    optimizer.zero_grad(set_to_none=True)
                    win_len = float(len(win_indices))
                    weighted_loss_sum = 0.0
                    local_step = step_base
                    unscaled = False
                    new_embs: list[torch.Tensor] = []
                    new_lbls: list[torch.Tensor] = []
                    try:
                        for offset in range(0, len(win_indices), micro_bs):
                            local_step += 1
                            batch_idxs = win_indices[offset : offset + micro_bs]
                            batch_texts = [train_texts[i] for i in batch_idxs]
                            encoded = tokenizer(
                                batch_texts,
                                padding=True,
                                truncation=True,
                                max_length=cfg.max_length,
                                return_tensors="pt",
                            )
                            encoded = {k: v.to(profile.device) for k, v in encoded.items()}
                            batch_targets = torch.tensor(
                                [train_labels[i] for i in batch_idxs],
                                dtype=torch.long,
                                device=profile.device,
                            )
                            with torch.amp.autocast(
                                "cuda",
                                enabled=profile.use_fp16,
                                dtype=profile.amp_dtype,
                            ):
                                outputs = model(**encoded, output_hidden_states=use_supcon)
                                ce_loss = criterion(outputs.logits, batch_targets)
                                if use_supcon:
                                    cls_emb = outputs.hidden_states[-1][:, 0, :]
                                    b_e = torch.cat(bank_embs, dim=0) if bank_embs else None
                                    b_l = torch.cat(bank_lbls, dim=0) if bank_lbls else None
                                    sc_loss = supervised_contrastive_loss(
                                        cls_emb,
                                        batch_targets,
                                        bank_embeddings=b_e,
                                        bank_labels=b_l,
                                        temperature=cfg.supcon_temperature,
                                    )
                                    loss = (1.0 - cfg.supcon_weight) * ce_loss + cfg.supcon_weight * sc_loss
                                    new_embs.append(cls_emb.detach())
                                    new_lbls.append(batch_targets.detach())
                                else:
                                    loss = ce_loss

                            loss_val = check_finite_loss(loss, step=local_step, stage="stage1")
                            weight = len(batch_idxs) / win_len
                            scaled_loss = loss * weight
                            scaler.scale(scaled_loss).backward()
                            weighted_loss_sum += loss_val * weight

                        if scaler.is_enabled():
                            unscaled = True
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()
                        unscaled = False
                        optimizer.zero_grad(set_to_none=True)
                        return weighted_loss_sum, local_step, new_embs, new_lbls
                    except BaseException:
                        optimizer.zero_grad(set_to_none=True)
                        if unscaled and scaler.is_enabled():
                            try:
                                scaler.update()
                            except AssertionError:
                                scaler.update(new_scale=scaler.get_scale())
                        raise

                (win_loss, global_step, added_embs, added_lbls), used_bs = run_with_oom_backoff(
                    init_micro_bs,
                    _run_window,
                )
                if used_bs < init_micro_bs:
                    effective_batch_size = used_bs

                if use_supcon and added_embs:
                    bank_embs.extend(added_embs)
                    bank_lbls.extend(added_lbls)
                    while sum(t.shape[0] for t in bank_embs) > bank_max and len(bank_embs) > 1:
                        bank_embs.pop(0)
                        bank_lbls.pop(0)

                idx += len(window_indices)
                epoch_loss_sum += win_loss * len(window_indices)

            epoch_mean_losses.append(epoch_loss_sum / float(n_train))

            if val_texts:
                ep_val_probs = _predict_positive_probs(
                    model=model,
                    tokenizer=tokenizer,
                    texts=val_texts,
                    max_length=cfg.max_length,
                    batch_size=cfg.eval_batch_size,
                    profile=profile,
                )
                ep_cal = calibrate_stage1_threshold(
                    val_labels,
                    ep_val_probs,
                    metric=cfg.threshold_metric,
                )
                ep_metrics = compute_stage1_metrics(
                    val_labels,
                    ep_val_probs,
                    threshold=float(ep_cal["threshold"]),
                )
                ep_score = float(ep_metrics.get("pr_auc") or 0.0) * 0.5 + float(ep_metrics["f1"]) * 0.5
                if ep_score > best_val_score:
                    best_val_score = ep_score
                    best_state_dict = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

        if best_state_dict is not None:
            model.load_state_dict({k: v.to(profile.device) for k, v in best_state_dict.items()})

        if val_texts:
            val_probs = _predict_positive_probs(
                model=model,
                tokenizer=tokenizer,
                texts=val_texts,
                max_length=cfg.max_length,
                batch_size=cfg.eval_batch_size,
                profile=profile,
            )
            calibration = calibrate_stage1_threshold(
                val_labels,
                val_probs,
                metric=cfg.threshold_metric,
            )
            threshold = float(calibration["threshold"])
            val_metrics = compute_stage1_metrics(val_labels, val_probs, threshold=threshold)
        else:
            threshold = 0.5
            val_metrics = compute_stage1_metrics([], [], threshold=threshold)

        out_path = Path(output_dir)
        meta: dict[str, Any] = {
            "threshold": threshold,
            "threshold_metric": cfg.threshold_metric,
            "max_length": cfg.max_length,
            "format_cfg": resolved_format_cfg.model_dump(),
            "val_metrics": val_metrics,
            "seed": seed,
            "device_profile": _profile_to_dict(profile),
            "train_loss_history": epoch_mean_losses,
            "effective_batch_size": effective_batch_size,
            "model_name_or_path": cfg.model_name_or_path,
            "freeze_encoder": cfg.freeze_encoder,
            "supcon_weight": cfg.supcon_weight,
        }
        save_checkpoint_atomically(
            output_dir=out_path,
            model=model,
            tokenizer=tokenizer,
            meta_filename=STAGE1_META_FILENAME,
            meta=meta,
        )
        return {**meta, "output_dir": str(out_path)}
    finally:
        optimizer = None
        criterion = None
        weight_tensor = None
        scaler = None
        model = None
        tokenizer = None
        cleanup_cuda_memory()


def load_stage1_model(
    model_dir: str | Path,
    prefer_cuda: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load saved Stage 1 model, tokenizer, and stage1_meta.json."""
    model_path = Path(model_dir)
    meta_path = model_path / STAGE1_META_FILENAME
    if not meta_path.exists():
        raise FileNotFoundError(f"Stage 1 metadata not found at {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    profile = _resolve_inference_profile(meta, prefer_cuda=prefer_cuda)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.to(profile.device)
    model.eval()
    return model, tokenizer, meta


def predict_stage1(
    df: pd.DataFrame,
    model_dir: str | Path,
    batch_size: int = 4,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    """Run Stage 1 screening inference using the saved threshold and leak-free formatter."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    model: Any = None
    tokenizer: Any = None
    try:
        model, tokenizer, meta = load_stage1_model(model_dir, prefer_cuda=prefer_cuda)
        threshold = float(meta["threshold"])
        if df.empty:
            return {
                "probabilities": [],
                "predictions": [],
                "labels": [],
                "threshold": threshold,
            }

        profile = _resolve_inference_profile(meta, prefer_cuda=prefer_cuda)
        format_cfg = (
            FormatConfig.model_validate(meta["format_cfg"])
            if meta.get("format_cfg")
            else FormatConfig()
        )
        max_length = int(meta.get("max_length", 512))

        texts = format_stage1_series(df, format_cfg)
        probs = _predict_positive_probs(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            max_length=max_length,
            batch_size=batch_size,
            profile=profile,
        )
        predictions = [1 if p >= threshold else 0 for p in probs]
        labels = ["RISKY" if pred == 1 else "NON-RISKY" for pred in predictions]
        return {
            "probabilities": probs,
            "predictions": predictions,
            "labels": labels,
            "threshold": threshold,
        }
    finally:
        model = None
        tokenizer = None
        cleanup_cuda_memory()
