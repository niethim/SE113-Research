"""CLI orchestrator for the two-stage leak-free CI defect screening & patch pipeline."""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer
from sklearn.metrics import f1_score

from ci_pipeline.contracts import (
    FORBIDDEN_INPUT_COLS,
    PATCH_COLUMNS,
    FailureType,
    GitConfig,
    PipelineConfig,
    SplitConfig,
    Stage1TrainConfig,
    Stage2ClfTrainConfig,
    Stage2PatchTrainConfig,
    is_risky_label,
    normalize_failure_type,
)
from ci_pipeline.data.formatter import format_tagged_patches
from ci_pipeline.data.splitter import load_splits, save_splits, split_dataset
from ci_pipeline.eval.metrics import (
    compute_patch_metrics,
    compute_stage1_metrics,
    compute_stage2_clf_metrics,
    export_eval_reports,
    route_two_stage_predictions,
)
from ci_pipeline.io.git_extractor import enrich_with_git_diffs
from ci_pipeline.io.loader import (
    extract_act0_fields,
    load_raw_table,
    normalize_to_prepared_df,
    save_parquet,
)
from ci_pipeline.models.stage1 import predict_stage1, train_stage1
from ci_pipeline.models.stage2_clf import filter_bug_rows, predict_stage2_clf, train_stage2_clf
from ci_pipeline.models.stage2_patch import predict_stage2_patch, train_stage2_patch

app = typer.Typer(
    help="Two-stage leak-free CI defect screening, failure subtyping, and patch generation CLI.",
    no_args_is_help=True,
)

logger = logging.getLogger("ci_pipeline.cli")
_SUPPORTED_PREDICT_OUTPUT_EXTS: frozenset[str] = frozenset({".parquet", ".csv"})
_OPTIONAL_ID_COLUMNS: tuple[str, ...] = ("record_id", "repository", "previous_commit_hash")


class _JsonStderrFormatter(logging.Formatter):
    """Structured JSON formatter for machine-parseable CLI logs on stderr."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        structured = getattr(record, "structured_fields", None)
        if isinstance(structured, dict):
            payload.update(structured)
        return json.dumps(payload, default=str, sort_keys=True)


def _configure_logging() -> None:
    """Attach an idempotent structured JSON stderr handler to the package logger."""
    pkg_logger = logging.getLogger("ci_pipeline")
    pkg_logger.setLevel(logging.INFO)
    if not any(getattr(h, "_ci_pipeline_json_handler", False) for h in pkg_logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JsonStderrFormatter())
        handler._ci_pipeline_json_handler = True  # type: ignore[attr-defined]
        pkg_logger.addHandler(handler)
    pkg_logger.propagate = False


def _log_event(
    level: int,
    event: str,
    *,
    run_id: str,
    command: str,
    **fields: Any,
) -> None:
    _configure_logging()
    logger.log(
        level,
        event,
        extra={
            "structured_fields": {
                "event": event,
                "entry_point": "cli",
                "command": command,
                "run_id": run_id,
                **fields,
            }
        },
    )


def _load_config(config_path: Path | None) -> PipelineConfig:
    if config_path is None:
        return PipelineConfig()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")
    return PipelineConfig.from_yaml(config_path)


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isnan(value):
        return default
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "y"}:
            return True
        if low in {"false", "0", "no", "n", "", "nan", "none", "null"}:
            return False
    try:
        is_na = pd.isna(value)
    except (TypeError, ValueError):
        return bool(value)
    if isinstance(is_na, bool) and is_na:
        return default
    if not hasattr(is_na, "__len__") and bool(is_na):
        return default
    return bool(value)


def _safe_str_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    try:
        is_na = pd.isna(value)
    except (TypeError, ValueError):
        return str(value).strip()
    if isinstance(is_na, bool) and is_na:
        return ""
    if not hasattr(is_na, "__len__") and bool(is_na):
        return ""
    return str(value).strip()


def _save_csv_atomic(df: pd.DataFrame, output_path: Path) -> Path:
    """Atomically write a DataFrame to CSV via a same-directory temp file + os.replace."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _validate_checkpoint_dirs(*dirs: tuple[str, Path]) -> None:
    for name, path in dirs:
        if not path.exists() or not path.is_dir():
            raise FileNotFoundError(f"{name} checkpoint directory does not exist: {path}")


def _extract_ground_truth_patch_targets(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    if "target_tagged_patch" in df.columns:
        return [_safe_str_scalar(v) for v in df["target_tagged_patch"].tolist()]
    return [format_tagged_patches(row).strip() for row in df.to_dict(orient="records")]


def _prepare_inference_dataframe(raw_df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Prepare labeled or unlabeled inference DataFrame without leaking any target columns."""
    work_df = raw_df.copy()

    if "actions_runs" in work_df.columns and "act0_present" not in work_df.columns:
        act0_rows = [
            extract_act0_fields(val, cfg.ingest) for val in work_df["actions_runs"].tolist()
        ]
        act0_df = pd.DataFrame(act0_rows, index=work_df.index)
        for col in act0_df.columns:
            work_df[col] = act0_df[col]

    # Defense-in-depth: strip every forbidden ground-truth / future T2 column before model calls.
    drop_cols = [
        c for c in work_df.columns if c in FORBIDDEN_INPUT_COLS or c.startswith("actions_runs[")
    ]
    if drop_cols:
        work_df = work_df.drop(columns=drop_cols)

    return work_df.reset_index(drop=True)


def _run_two_stage_inference(
    df: pd.DataFrame,
    *,
    stage1_dir: Path,
    stage2_clf_dir: Path,
    stage2_patch_dir: Path,
    cfg: PipelineConfig,
    prefer_cuda: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    """Run Stage 1 on all rows and Stage 2 (with act[0] logs) strictly on routed rows."""
    s1_out = predict_stage1(
        df,
        stage1_dir,
        batch_size=cfg.stage1.eval_batch_size,
        prefer_cuda=prefer_cuda,
    )

    n = len(df)
    if "act0_failed" in df.columns:
        act0_failed_list = [_coerce_bool(v, default=False) for v in df["act0_failed"].tolist()]
    else:
        act0_failed_list = [False] * n

    routed_indices = [
        i
        for i, (label, failed) in enumerate(zip(s1_out["labels"], act0_failed_list, strict=True))
        if label == "RISKY" or failed
    ]

    stage2_subtypes: list[str] = [""] * n
    stage2_patches: list[str] = [""] * n
    stage2_parsed: list[dict[str, str]] = [{col: "" for col in PATCH_COLUMNS} for _ in range(n)]

    if routed_indices:
        routed_df = df.iloc[routed_indices].reset_index(drop=True)
        s2_clf_out = predict_stage2_clf(
            routed_df,
            stage2_clf_dir,
            batch_size=cfg.stage2_clf.eval_batch_size,
            prefer_cuda=prefer_cuda,
        )
        s2_patch_out = predict_stage2_patch(
            routed_df,
            stage2_patch_dir,
            batch_size=cfg.stage2_patch.eval_batch_size,
            prefer_cuda=prefer_cuda,
        )
        for pos, orig_idx in enumerate(routed_indices):
            stage2_subtypes[orig_idx] = s2_clf_out["predicted_subtypes"][pos]
            stage2_patches[orig_idx] = s2_patch_out["raw_patches"][pos]
            stage2_parsed[orig_idx] = s2_patch_out["parsed_patches"][pos]

    routed_records = route_two_stage_predictions(
        stage1_probs=s1_out["probabilities"],
        threshold=float(s1_out["threshold"]),
        act0_failed=act0_failed_list,
        stage2_subtypes=stage2_subtypes,
        stage2_patches=stage2_patches,
    )
    return s1_out, routed_records, stage2_parsed


def _handle_cli_error(command: str, run_id: str, exc: Exception) -> None:
    _log_event(
        logging.ERROR,
        f"{command}_failed",
        run_id=run_id,
        command=command,
        error_type=type(exc).__name__,
        error=str(exc),
    )
    typer.echo(f"Error [{command}]: {exc}", err=True)
    raise typer.Exit(code=1) from exc


@app.command("prepare")
def prepare_cmd(
    input_path: Annotated[Path, typer.Option("--input", help="Input file or directory.")],
    output: Annotated[Path, typer.Option("--output", help="Output prepared Parquet path.")],
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config.")] = None,
    skip_git: Annotated[bool, typer.Option("--skip-git", help="Skip git diff enrichment.")] = False,
    workers: Annotated[
        int | None, typer.Option("--workers", help="Parallel git clone workers.")
    ] = None,
    checkpoint_dir: Annotated[
        Path | None, typer.Option("--checkpoint-dir", help="Resumable per-repo checkpoint dir.")
    ] = None,
    allow_local_repos: Annotated[
        bool, typer.Option("--allow-local-repos", help="Allow local git paths in clone_url.")
    ] = False,
) -> None:
    """Ingest raw dataset tables, flatten actions_runs[0], enrich git diffs, and save Parquet."""
    run_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    _log_event(
        logging.INFO,
        "prepare_started",
        run_id=run_id,
        command="prepare",
        input=str(input_path),
        output=str(output),
        skip_git=skip_git,
    )
    try:
        cfg = _load_config(config)
        raw_df = load_raw_table(input_path)
        prepared_df = normalize_to_prepared_df(raw_df, cfg)

        if not skip_git:
            git_updates = cfg.git.model_dump()
            if workers is not None:
                git_updates["workers"] = workers
            if allow_local_repos:
                git_updates["allow_local_repos"] = True
            git_cfg = GitConfig.model_validate(git_updates)
            prepared_df = enrich_with_git_diffs(
                prepared_df, git_cfg, checkpoint_dir=checkpoint_dir
            )

        saved_path = save_parquet(prepared_df, output)
        class_dist = {
            str(k): int(v)
            for k, v in prepared_df["failure_type"].value_counts(dropna=False).to_dict().items()
        }
        diff_status_summary = {
            str(k): int(v)
            for k, v in prepared_df["incoming_diff_status"]
            .value_counts(dropna=False)
            .to_dict()
            .items()
        }
        _log_event(
            logging.INFO,
            "prepare_completed",
            run_id=run_id,
            command="prepare",
            output=str(saved_path),
            row_count=len(prepared_df),
            class_distribution=class_dist,
            incoming_diff_status=diff_status_summary,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_cli_error("prepare", run_id, exc)


@app.command("split")
def split_cmd(
    input_path: Annotated[Path, typer.Option("--input", help="Prepared Parquet or CSV dataset.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output splits directory.")],
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config.")] = None,
    strategy: Annotated[
        str | None, typer.Option("--strategy", help="Split strategy: 'repo' or 'time'.")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed override.")] = None,
    allow_single_repo_fallback: Annotated[
        bool,
        typer.Option(
            "--allow-single-repo-fallback",
            help="Allow row-level fallback when fewer than 3 repositories exist.",
        ),
    ] = False,
) -> None:
    """Create deterministic, leak-verified train/val/test Parquet splits."""
    run_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    _log_event(
        logging.INFO,
        "split_started",
        run_id=run_id,
        command="split",
        input=str(input_path),
        output_dir=str(output_dir),
    )
    try:
        cfg = _load_config(config)
        split_updates = cfg.split.model_dump()
        if strategy is not None:
            split_updates["strategy"] = strategy
        if allow_single_repo_fallback:
            split_updates["allow_single_repo_fallback"] = True
        split_cfg = SplitConfig.model_validate(split_updates)
        effective_seed = cfg.seed if seed is None else seed

        df = load_raw_table(input_path)
        result = split_dataset(df, split_cfg, seed=effective_seed)
        paths = save_splits(result, output_dir)

        _log_event(
            logging.INFO,
            "split_completed",
            run_id=run_id,
            command="split",
            strategy=split_cfg.strategy,
            seed=effective_seed,
            counts=result.metadata.get("counts"),
            fallback_used=result.metadata.get("fallback_used", False),
            outputs={k: str(v) for k, v in paths.items()},
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_cli_error("split", run_id, exc)


@app.command("train-s1")
def train_s1_cmd(
    splits_dir: Annotated[Path, typer.Option("--splits-dir", help="Splits directory.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Stage 1 model output dir.")],
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config.")] = None,
    model_name_or_path: Annotated[
        str | None, typer.Option("--model-name-or-path", help="HF model name or local path.")
    ] = None,
    epochs: Annotated[
        int | None, typer.Option("--epochs", help="Training epochs override.")
    ] = None,
    batch_size: Annotated[
        int | None, typer.Option("--batch-size", help="Training batch size override.")
    ] = None,
    grad_accum_steps: Annotated[
        int | None, typer.Option("--grad-accum-steps", help="Gradient accumulation override.")
    ] = None,
    learning_rate: Annotated[
        float | None, typer.Option("--learning-rate", help="Learning rate override.")
    ] = None,
    supcon_weight: Annotated[
        float | None, typer.Option("--supcon-weight", help="SupCon loss weight [0..1].")
    ] = None,
    freeze_encoder: Annotated[
        bool,
        typer.Option(
            "--freeze-encoder",
            help="Freeze pretrained encoder weights and train only the classification head.",
        ),
    ] = False,
    cpu: Annotated[bool, typer.Option("--cpu", help="Force CPU execution.")] = False,
) -> None:
    """Fine-tune Stage 1 binary defect screener (CodeBERT) with threshold calibration."""
    run_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    _log_event(
        logging.INFO,
        "train_s1_started",
        run_id=run_id,
        command="train-s1",
        splits_dir=str(splits_dir),
        output_dir=str(output_dir),
        freeze_encoder=freeze_encoder,
        supcon_weight=supcon_weight,
        cpu=cpu,
    )
    try:
        cfg = _load_config(config)
        s1_updates = cfg.stage1.model_dump()
        if model_name_or_path is not None:
            s1_updates["model_name_or_path"] = model_name_or_path
        if epochs is not None:
            s1_updates["epochs"] = epochs
        if batch_size is not None:
            s1_updates["batch_size"] = batch_size
        if grad_accum_steps is not None:
            s1_updates["grad_accum_steps"] = grad_accum_steps
        if learning_rate is not None:
            s1_updates["learning_rate"] = learning_rate
        if supcon_weight is not None:
            s1_updates["supcon_weight"] = supcon_weight
        if freeze_encoder:
            s1_updates["freeze_encoder"] = True
        s1_cfg = Stage1TrainConfig.model_validate(s1_updates)

        splits = load_splits(splits_dir)
        summary = train_stage1(
            splits.train,
            splits.val,
            s1_cfg,
            output_dir,
            format_cfg=cfg.format,
            seed=cfg.seed,
            prefer_cuda=not cpu,
        )
        _log_event(
            logging.INFO,
            "train_s1_completed",
            run_id=run_id,
            command="train-s1",
            output_dir=summary["output_dir"],
            threshold=summary["threshold"],
            val_f1=summary["val_metrics"]["f1"],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_cli_error("train-s1", run_id, exc)


@app.command("train-s2-clf")
def train_s2_clf_cmd(
    splits_dir: Annotated[Path, typer.Option("--splits-dir", help="Splits directory.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Stage 2 clf output dir.")],
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config.")] = None,
    model_name_or_path: Annotated[
        str | None, typer.Option("--model-name-or-path", help="HF model name or local path.")
    ] = None,
    epochs: Annotated[
        int | None, typer.Option("--epochs", help="Training epochs override.")
    ] = None,
    batch_size: Annotated[
        int | None, typer.Option("--batch-size", help="Training batch size override.")
    ] = None,
    grad_accum_steps: Annotated[
        int | None, typer.Option("--grad-accum-steps", help="Gradient accumulation override.")
    ] = None,
    learning_rate: Annotated[
        float | None, typer.Option("--learning-rate", help="Learning rate override.")
    ] = None,
    supcon_weight: Annotated[
        float | None, typer.Option("--supcon-weight", help="SupCon loss weight [0..1].")
    ] = None,
    freeze_encoder: Annotated[
        bool,
        typer.Option(
            "--freeze-encoder",
            help="Freeze pretrained encoder weights and train only the classification head.",
        ),
    ] = False,
    cpu: Annotated[bool, typer.Option("--cpu", help="Force CPU execution.")] = False,
) -> None:
    """Fine-tune Stage 2 5-class failure subtyping classifier (TYPE_A..TYPE_E)."""
    run_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    _log_event(
        logging.INFO,
        "train_s2_clf_started",
        run_id=run_id,
        command="train-s2-clf",
        splits_dir=str(splits_dir),
        output_dir=str(output_dir),
        freeze_encoder=freeze_encoder,
        supcon_weight=supcon_weight,
        cpu=cpu,
    )
    try:
        cfg = _load_config(config)
        s2_updates = cfg.stage2_clf.model_dump()
        if model_name_or_path is not None:
            s2_updates["model_name_or_path"] = model_name_or_path
        if epochs is not None:
            s2_updates["epochs"] = epochs
        if batch_size is not None:
            s2_updates["batch_size"] = batch_size
        if grad_accum_steps is not None:
            s2_updates["grad_accum_steps"] = grad_accum_steps
        if learning_rate is not None:
            s2_updates["learning_rate"] = learning_rate
        if supcon_weight is not None:
            s2_updates["supcon_weight"] = supcon_weight
        if freeze_encoder:
            s2_updates["freeze_encoder"] = True
        s2_cfg = Stage2ClfTrainConfig.model_validate(s2_updates)

        splits = load_splits(splits_dir)
        summary = train_stage2_clf(
            splits.train,
            splits.val,
            s2_cfg,
            output_dir,
            format_cfg=cfg.format,
            seed=cfg.seed,
            prefer_cuda=not cpu,
        )
        _log_event(
            logging.INFO,
            "train_s2_clf_completed",
            run_id=run_id,
            command="train-s2-clf",
            output_dir=summary["output_dir"],
            val_macro_f1=summary["val_metrics"]["macro_f1"],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_cli_error("train-s2-clf", run_id, exc)


@app.command("train-s2-patch")
def train_s2_patch_cmd(
    splits_dir: Annotated[Path, typer.Option("--splits-dir", help="Splits directory.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Stage 2 patch output dir.")],
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config.")] = None,
    model_name_or_path: Annotated[
        str | None, typer.Option("--model-name-or-path", help="HF model name or local path.")
    ] = None,
    epochs: Annotated[
        int | None, typer.Option("--epochs", help="Training epochs override.")
    ] = None,
    batch_size: Annotated[
        int | None, typer.Option("--batch-size", help="Training batch size override.")
    ] = None,
    grad_accum_steps: Annotated[
        int | None, typer.Option("--grad-accum-steps", help="Gradient accumulation override.")
    ] = None,
    learning_rate: Annotated[
        float | None, typer.Option("--learning-rate", help="Learning rate override.")
    ] = None,
    cpu: Annotated[bool, typer.Option("--cpu", help="Force CPU execution.")] = False,
) -> None:
    """Fine-tune Stage 2 tagged patch generator (CodeT5-small)."""
    run_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    _log_event(
        logging.INFO,
        "train_s2_patch_started",
        run_id=run_id,
        command="train-s2-patch",
        splits_dir=str(splits_dir),
        output_dir=str(output_dir),
        cpu=cpu,
    )
    try:
        cfg = _load_config(config)
        patch_updates = cfg.stage2_patch.model_dump()
        if model_name_or_path is not None:
            patch_updates["model_name_or_path"] = model_name_or_path
        if epochs is not None:
            patch_updates["epochs"] = epochs
        if batch_size is not None:
            patch_updates["batch_size"] = batch_size
        if grad_accum_steps is not None:
            patch_updates["grad_accum_steps"] = grad_accum_steps
        if learning_rate is not None:
            patch_updates["learning_rate"] = learning_rate
        patch_cfg = Stage2PatchTrainConfig.model_validate(patch_updates)

        splits = load_splits(splits_dir)
        summary = train_stage2_patch(
            splits.train,
            splits.val,
            patch_cfg,
            output_dir,
            format_cfg=cfg.format,
            seed=cfg.seed,
            prefer_cuda=not cpu,
        )
        _log_event(
            logging.INFO,
            "train_s2_patch_completed",
            run_id=run_id,
            command="train-s2-patch",
            output_dir=summary["output_dir"],
            train_samples=summary["train_samples"],
            val_samples=summary["val_samples"],
            val_mean_bleu4=summary["val_metrics"]["mean_bleu4"],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_cli_error("train-s2-patch", run_id, exc)


@app.command("evaluate")
def evaluate_cmd(
    splits_dir: Annotated[Path, typer.Option("--splits-dir", help="Splits directory.")],
    stage1_dir: Annotated[Path, typer.Option("--stage1-dir", help="Trained Stage 1 dir.")],
    stage2_clf_dir: Annotated[
        Path, typer.Option("--stage2-clf-dir", help="Trained Stage 2 classifier dir.")
    ],
    stage2_patch_dir: Annotated[
        Path, typer.Option("--stage2-patch-dir", help="Trained Stage 2 patch generator dir.")
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Evaluation report directory.")],
    split: Annotated[
        str, typer.Option("--split", help="Split to evaluate: 'test' or 'val'.")
    ] = "test",
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config.")] = None,
    cpu: Annotated[bool, typer.Option("--cpu", help="Force CPU execution.")] = False,
) -> None:
    """Evaluate Stage 1, Stage 2 Classifier, Stage 2 Patch Generator, and end-to-end routing."""
    run_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    _log_event(
        logging.INFO,
        "evaluate_started",
        run_id=run_id,
        command="evaluate",
        splits_dir=str(splits_dir),
        split=split,
        output_dir=str(output_dir),
        cpu=cpu,
    )
    try:
        if split not in {"test", "val"}:
            raise ValueError(f"Invalid --split {split!r}. Expected 'test' or 'val'.")
        _validate_checkpoint_dirs(
            ("stage1", stage1_dir),
            ("stage2_clf", stage2_clf_dir),
            ("stage2_patch", stage2_patch_dir),
        )

        cfg = _load_config(config)
        splits = load_splits(splits_dir)
        eval_df = splits.test if split == "test" else splits.val
        if "failure_type" not in eval_df.columns:
            raise ValueError(f"Split '{split}' is missing required 'failure_type' column")

        prefer_cuda = not cpu

        # 1. End-to-end two-stage routing (also produces Stage 1 outputs for all rows)
        s1_out, routed_records, _ = _run_two_stage_inference(
            eval_df,
            stage1_dir=stage1_dir,
            stage2_clf_dir=stage2_clf_dir,
            stage2_patch_dir=stage2_patch_dir,
            cfg=cfg,
            prefer_cuda=prefer_cuda,
        )

        y_true_s1 = [is_risky_label(x) for x in eval_df["failure_type"].tolist()]
        stage1_metrics = compute_stage1_metrics(
            y_true_s1,
            s1_out["probabilities"],
            threshold=float(s1_out["threshold"]),
        )

        # 2. Stage 2 Classifier metrics on all non-PASS bug rows
        bug_df = filter_bug_rows(eval_df)
        if len(bug_df) > 0:
            s2_clf_eval = predict_stage2_clf(
                bug_df,
                stage2_clf_dir,
                batch_size=cfg.stage2_clf.eval_batch_size,
                prefer_cuda=prefer_cuda,
            )
            stage2_clf_metrics = compute_stage2_clf_metrics(
                bug_df["failure_type"].tolist(),
                s2_clf_eval["predicted_subtypes"],
            )
        else:
            stage2_clf_metrics = compute_stage2_clf_metrics([], [])

        # 3. Stage 2 Patch Generator metrics on non-PASS rows with non-empty ground-truth patches
        all_patch_targets = _extract_ground_truth_patch_targets(eval_df)
        patch_indices = [
            i
            for i, (ft, tgt) in enumerate(
                zip(eval_df["failure_type"].tolist(), all_patch_targets, strict=True)
            )
            if normalize_failure_type(ft, cfg.label_aliases) != FailureType.PASS and tgt
        ]
        if patch_indices:
            patch_df = eval_df.iloc[patch_indices].reset_index(drop=True)
            patch_refs = [all_patch_targets[i] for i in patch_indices]
            s2_patch_eval = predict_stage2_patch(
                patch_df,
                stage2_patch_dir,
                batch_size=cfg.stage2_patch.eval_batch_size,
                prefer_cuda=prefer_cuda,
            )
            patch_langs = (
                patch_df["language"].astype(str).tolist()
                if "language" in patch_df.columns
                else None
            )
            stage2_patch_metrics = compute_patch_metrics(
                patch_refs,
                s2_patch_eval["raw_patches"],
                languages=patch_langs,
            )
        else:
            stage2_patch_metrics = compute_patch_metrics([], [])

        # 4. Routing & end-to-end 6-class summary
        n_total = len(eval_df)
        routed_count = sum(1 for rec in routed_records if rec["sent_to_stage2"])
        routing_summary = {
            "total_samples": n_total,
            "routed_to_stage2": routed_count,
            "routed_rate": (routed_count / n_total) if n_total > 0 else 0.0,
            "risky_to_stage2": sum(
                1 for rec in routed_records if rec["route"] == "RISKY->STAGE2"
            ),
            "non_risky_ci_failed_to_stage2": sum(
                1 for rec in routed_records if rec["route"] == "NON-RISKY->CI_FAILED->STAGE2"
            ),
            "non_risky_ci_pass_to_pass": sum(
                1 for rec in routed_records if rec["route"] == "NON-RISKY->CI_PASS->PASS"
            ),
        }

        y_true_all = [
            normalize_failure_type(val, cfg.label_aliases).value
            for val in eval_df["failure_type"].tolist()
        ]
        y_pred_all = [rec["final_prediction"] for rec in routed_records]
        all_labels = [ft.value for ft in FailureType]
        end_to_end_metrics = {
            "total_samples": n_total,
            "accuracy": (
                sum(t == p for t, p in zip(y_true_all, y_pred_all, strict=True)) / n_total
                if n_total > 0
                else 0.0
            ),
            "macro_f1": float(
                f1_score(
                    y_true_all,
                    y_pred_all,
                    labels=all_labels,
                    average="macro",
                    zero_division=0,
                )
            )
            if n_total > 0
            else 0.0,
            "weighted_f1": float(
                f1_score(
                    y_true_all,
                    y_pred_all,
                    labels=all_labels,
                    average="weighted",
                    zero_division=0,
                )
            )
            if n_total > 0
            else 0.0,
        }

        report: dict[str, Any] = {
            "split": split,
            "seed": cfg.seed,
            "timestamp": datetime.now(UTC).isoformat(),
            "stage1": stage1_metrics,
            "stage2_clf": stage2_clf_metrics,
            "stage2_patch": stage2_patch_metrics,
            "routing": routing_summary,
            "end_to_end": end_to_end_metrics,
        }
        json_path, md_path = export_eval_reports(report, output_dir)

        _log_event(
            logging.INFO,
            "evaluate_completed",
            run_id=run_id,
            command="evaluate",
            split=split,
            report_json=str(json_path),
            report_md=str(md_path),
            stage1_f1=stage1_metrics["f1"],
            stage2_macro_f1=stage2_clf_metrics["macro_f1"],
            end_to_end_accuracy=end_to_end_metrics["accuracy"],
            routed_to_stage2=routed_count,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_cli_error("evaluate", run_id, exc)


@app.command("predict")
def predict_cmd(
    input_path: Annotated[
        Path, typer.Option("--input", help="Input Parquet/CSV/JSON/JSONL table.")
    ],
    stage1_dir: Annotated[Path, typer.Option("--stage1-dir", help="Trained Stage 1 dir.")],
    stage2_clf_dir: Annotated[
        Path, typer.Option("--stage2-clf-dir", help="Trained Stage 2 classifier dir.")
    ],
    stage2_patch_dir: Annotated[
        Path, typer.Option("--stage2-patch-dir", help="Trained Stage 2 patch generator dir.")
    ],
    output: Annotated[Path, typer.Option("--output", help="Output .parquet or .csv path.")],
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config.")] = None,
    cpu: Annotated[bool, typer.Option("--cpu", help="Force CPU execution.")] = False,
) -> None:
    """Run leak-free end-to-end two-stage inference on labeled or unlabeled tables."""
    run_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    _log_event(
        logging.INFO,
        "predict_started",
        run_id=run_id,
        command="predict",
        input=str(input_path),
        output=str(output),
        cpu=cpu,
    )
    try:
        out_ext = output.suffix.lower()
        if out_ext not in _SUPPORTED_PREDICT_OUTPUT_EXTS:
            raise ValueError(
                f"Unsupported --output extension {out_ext!r}. "
                f"Expected one of {sorted(_SUPPORTED_PREDICT_OUTPUT_EXTS)}."
            )
        _validate_checkpoint_dirs(
            ("stage1", stage1_dir),
            ("stage2_clf", stage2_clf_dir),
            ("stage2_patch", stage2_patch_dir),
        )

        cfg = _load_config(config)
        raw_df = load_raw_table(input_path)
        inference_df = _prepare_inference_dataframe(raw_df, cfg)

        _s1_out, routed_records, stage2_parsed = _run_two_stage_inference(
            inference_df,
            stage1_dir=stage1_dir,
            stage2_clf_dir=stage2_clf_dir,
            stage2_patch_dir=stage2_patch_dir,
            cfg=cfg,
            prefer_cuda=not cpu,
        )

        present_id_cols = [col for col in _OPTIONAL_ID_COLUMNS if col in inference_df.columns]
        output_rows: list[dict[str, Any]] = []
        for idx, (rec, parsed) in enumerate(zip(routed_records, stage2_parsed, strict=True)):
            row_out: dict[str, Any] = {
                col: inference_df.iloc[idx][col] for col in present_id_cols
            }
            row_out.update(
                {
                    "stage1_prob": float(rec["stage1_prob"]),
                    "stage1_pred": str(rec["stage1_pred"]),
                    "act0_failed": bool(rec["act0_failed"]),
                    "sent_to_stage2": bool(rec["sent_to_stage2"]),
                    "final_prediction": str(rec["final_prediction"]),
                    "generated_patch": str(rec["generated_patch"]),
                }
            )
            for patch_col in PATCH_COLUMNS:
                row_out[f"pred_{patch_col}"] = (
                    str(parsed.get(patch_col, "")) if rec["sent_to_stage2"] else ""
                )
            output_rows.append(row_out)

        ordered_columns = [
            *present_id_cols,
            "stage1_prob",
            "stage1_pred",
            "act0_failed",
            "sent_to_stage2",
            "final_prediction",
            "generated_patch",
            *(f"pred_{col}" for col in PATCH_COLUMNS),
        ]
        pred_df = pd.DataFrame(output_rows, columns=ordered_columns)

        if out_ext == ".parquet":
            saved_path = save_parquet(pred_df, output)
        else:
            saved_path = _save_csv_atomic(pred_df, output)

        routed_count = int(pred_df["sent_to_stage2"].sum()) if len(pred_df) > 0 else 0
        pred_dist = {
            str(k): int(v)
            for k, v in pred_df["final_prediction"].value_counts(dropna=False).to_dict().items()
        }
        _log_event(
            logging.INFO,
            "predict_completed",
            run_id=run_id,
            command="predict",
            output=str(saved_path),
            row_count=len(pred_df),
            routed_to_stage2=routed_count,
            prediction_distribution=pred_dist,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_cli_error("predict", run_id, exc)


if __name__ == "__main__":
    app()
