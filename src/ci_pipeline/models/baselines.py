"""Leak-free classical ML & tabular+TF-IDF baselines on the exact same evaluation protocol."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ci_pipeline.contracts import (
    FAILURE_SUBTYPES,
    FailureType,
    FormatConfig,
    is_risky_label,
    normalize_failure_type,
)
from ci_pipeline.data.formatter import (
    format_stage1_series,
    format_stage2_series,
    select_stage1_inputs,
    select_stage2_inputs,
)
from ci_pipeline.data.splitter import load_splits
from ci_pipeline.eval.metrics import (
    calibrate_stage1_threshold,
    compute_stage1_metrics,
    compute_stage2_clf_metrics,
    export_eval_reports,
    route_two_stage_predictions,
)
from ci_pipeline.models.stage2_clf import filter_bug_rows

_DEP_FILENAMES: tuple[str, ...] = (
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "cargo.toml",
    "go.mod",
    "gemfile",
    "composer.json",
    ".csproj",
    "cmakelists.txt",
)


def _safe_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return str(val)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _extract_stage1_struct_features(df: pd.DataFrame) -> np.ndarray:
    """Extract numeric/structural features strictly from STAGE1_ALLOWED_COLS."""
    safe = select_stage1_inputs(df)
    feats: list[list[float]] = []
    for row in safe.to_dict(orient="records"):
        fc = _safe_float(row.get("files_changed"), 0.0)
        la = _safe_float(row.get("lines_added"), 0.0)
        ld = _safe_float(row.get("lines_deleted"), 0.0)
        churn = la + ld
        paths_raw = _safe_str(row.get("changed_paths")).lower()
        paths = [p.strip() for p in paths_raw.split(",") if p.strip()]
        msg = _safe_str(row.get("previous_commit_message"))
        diff = _safe_str(row.get("incoming_diff"))

        touches_workflow = float(any(".github/workflows" in p or ".yml" in p or ".yaml" in p for p in paths))
        touches_dep = float(any(any(dep in p for dep in _DEP_FILENAMES) for p in paths))
        touches_test = float(any("test" in p or "spec" in p for p in paths))
        touches_doc = float(any(p.endswith(".md") or "docs/" in p or "readme" in p for p in paths))
        only_workflow = float(bool(paths) and all(".github/workflows" in p for p in paths))
        only_dep = float(bool(paths) and all(any(dep in p for dep in _DEP_FILENAMES) for p in paths))
        msg_lower = msg.lower()
        msg_is_fix = float(any(k in msg_lower for k in ("fix", "bug", "hotfix", "revert", "ci", "bump", "deps")))
        msg_is_merge = float(msg_lower.startswith("merge "))

        feats.append(
            [
                fc,
                math.log1p(max(0.0, fc)),
                math.log1p(max(0.0, la)),
                math.log1p(max(0.0, ld)),
                math.log1p(max(0.0, churn)),
                (la / churn) if churn > 0 else 0.0,
                math.log1p(len(msg)),
                math.log1p(len(diff)),
                touches_workflow,
                touches_dep,
                touches_test,
                touches_doc,
                only_workflow,
                only_dep,
                msg_is_fix,
                msg_is_merge,
            ]
        )
    return np.asarray(feats, dtype=np.float32)


def _extract_stage2_struct_features(df: pd.DataFrame) -> np.ndarray:
    """Extract numeric/structural features strictly from STAGE2_ALLOWED_COLS."""
    s1 = _extract_stage1_struct_features(df)
    safe = select_stage2_inputs(df)
    extra: list[list[float]] = []
    for row in safe.to_dict(orient="records"):
        act0_present = float(bool(row.get("act0_present")))
        act0_failed = float(bool(row.get("act0_failed")))
        rc_val = row.get("act0_return_code")
        rc = -1.0 if rc_val is None or pd.isna(rc_val) else _safe_float(rc_val, -1.0)
        rc_is_infra = float(int(rc) in (124, 137))
        rc_is_zero = float(int(rc) == 0)

        summary = _safe_str(row.get("act0_test_summary")).strip()
        fail_tests = float(len([ln for ln in summary.splitlines() if ln.strip()])) if summary else 0.0
        has_fail_tests = float(fail_tests > 0)

        stdout = _safe_str(row.get("act0_stdout"))
        stderr = _safe_str(row.get("act0_stderr"))
        log_low = (stdout + "\n" + stderr).lower()

        kw_timeout = float(any(k in log_low for k in ("timeout", "timed out", "exit code 124", "killed", "oom", "137")))
        kw_dep = float(
            any(
                k in log_low
                for k in (
                    "could not resolve",
                    "dependency",
                    "no matching version",
                    "modulenotfounderror",
                    "importerror",
                    "cannot find module",
                    "package",
                    "version conflict",
                    "failed to select a version",
                )
            )
        )
        kw_workflow = float(
            any(
                k in log_low
                for k in (
                    "workflow",
                    "yaml",
                    "invalid action",
                    "syntax error",
                    "act",
                    "unable to parse",
                    "unknown step",
                    "command not found",
                )
            )
        )
        kw_assert = float(any(k in log_low for k in ("assertionerror", "assert", "expected", "test result: failed")))
        kw_compile = float(any(k in log_low for k in ("compilation failed", "compile error", "syntaxerror", "cannot compile", "error[e")))

        extra.append(
            [
                act0_present,
                act0_failed,
                rc,
                rc_is_zero,
                rc_is_infra,
                fail_tests,
                math.log1p(fail_tests),
                has_fail_tests,
                math.log1p(len(stdout)),
                math.log1p(len(stderr)),
                kw_timeout,
                kw_dep,
                kw_workflow,
                kw_assert,
                kw_compile,
            ]
        )
    return np.hstack([s1, np.asarray(extra, dtype=np.float32)])


class _StageFeaturizer:
    """Fits TF-IDF + language OneHot + StandardScaler strictly on training data."""

    def __init__(self, stage: int, format_cfg: FormatConfig, max_features: int = 3000) -> None:
        self.stage = stage
        self.format_cfg = format_cfg
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w./:-]+\b",
        )
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.scaler = StandardScaler()

    def _get_texts_and_struct(self, df: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
        if self.stage == 1:
            texts = format_stage1_series(df, self.format_cfg)
            struct = _extract_stage1_struct_features(df)
            langs = select_stage1_inputs(df)["language"].fillna("unknown").astype(str).to_numpy().reshape(-1, 1)
        else:
            texts = format_stage2_series(df, self.format_cfg)
            struct = _extract_stage2_struct_features(df)
            langs = select_stage2_inputs(df)["language"].fillna("unknown").astype(str).to_numpy().reshape(-1, 1)
        return texts, struct, langs

    def fit_transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        texts, struct, langs = self._get_texts_and_struct(df)
        x_txt = self.tfidf.fit_transform(texts)
        x_lang = self.ohe.fit_transform(langs)
        x_num = sparse.csr_matrix(self.scaler.fit_transform(struct))
        return sparse.hstack([x_txt, x_lang, x_num], format="csr")

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        texts, struct, langs = self._get_texts_and_struct(df)
        x_txt = self.tfidf.transform(texts)
        x_lang = self.ohe.transform(langs)
        x_num = sparse.csr_matrix(self.scaler.transform(struct))
        return sparse.hstack([x_txt, x_lang, x_num], format="csr")


def _build_classifier(model_kind: str, seed: int, is_binary: bool) -> Any:
    if model_kind == "logreg":
        return LogisticRegression(
            C=1.0 if is_binary else 2.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    if model_kind == "rf":
        return RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced_subsample",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=-1,
        )
    if model_kind == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=200,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"Unknown model_kind: {model_kind!r}")


def run_classical_baseline(
    splits_dir: Path,
    output_dir: Path,
    model_kind: str = "logreg",
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate a two-stage leak-free classical ML baseline on the exact same splits."""
    splits = load_splits(splits_dir)
    fmt_cfg = FormatConfig()

    # --- Stage 1 ---
    f1 = _StageFeaturizer(stage=1, format_cfg=fmt_cfg)
    x1_tr = f1.fit_transform(splits.train)
    x1_va = f1.transform(splits.val)
    x1_te = f1.transform(splits.test)
    y1_tr = np.asarray([is_risky_label(x) for x in splits.train["failure_type"].tolist()])
    y1_va = np.asarray([is_risky_label(x) for x in splits.val["failure_type"].tolist()])
    y1_te = np.asarray([is_risky_label(x) for x in splits.test["failure_type"].tolist()])

    if model_kind == "hgb":
        svd1 = TruncatedSVD(n_components=min(32, x1_tr.shape[1] - 1, x1_tr.shape[0] - 1), random_state=seed)
        x1_tr_in = np.hstack([svd1.fit_transform(x1_tr), _extract_stage1_struct_features(splits.train)])
        x1_va_in = np.hstack([svd1.transform(x1_va), _extract_stage1_struct_features(splits.val)])
        x1_te_in = np.hstack([svd1.transform(x1_te), _extract_stage1_struct_features(splits.test)])
    else:
        x1_tr_in, x1_va_in, x1_te_in = x1_tr, x1_va, x1_te

    clf1 = _build_classifier(model_kind, seed=seed, is_binary=True)
    clf1.fit(x1_tr_in, y1_tr)
    va_probs = clf1.predict_proba(x1_va_in)[:, 1].tolist()
    cal = calibrate_stage1_threshold(y1_va.tolist(), va_probs, metric="f1")
    threshold = float(cal["threshold"])
    te_probs = clf1.predict_proba(x1_te_in)[:, 1].tolist()
    stage1_metrics = compute_stage1_metrics(y1_te.tolist(), te_probs, threshold=threshold)

    # --- Stage 2 Clf ---
    tr_bugs = filter_bug_rows(splits.train)
    te_bugs = filter_bug_rows(splits.test)
    f2 = _StageFeaturizer(stage=2, format_cfg=fmt_cfg)
    x2_tr = f2.fit_transform(tr_bugs)
    x2_te_all = f2.transform(splits.test)
    x2_te_bugs = f2.transform(te_bugs)
    y2_tr = tr_bugs["failure_type"].astype(str).to_numpy()
    y2_te_bugs = te_bugs["failure_type"].astype(str).tolist()

    if model_kind == "hgb":
        svd2 = TruncatedSVD(n_components=min(24, x2_tr.shape[1] - 1, x2_tr.shape[0] - 1), random_state=seed)
        x2_tr_in = np.hstack([svd2.fit_transform(x2_tr), _extract_stage2_struct_features(tr_bugs)])
        x2_te_all_in = np.hstack([svd2.transform(x2_te_all), _extract_stage2_struct_features(splits.test)])
        x2_te_bugs_in = np.hstack([svd2.transform(x2_te_bugs), _extract_stage2_struct_features(te_bugs)])
    else:
        x2_tr_in, x2_te_all_in, x2_te_bugs_in = x2_tr, x2_te_all, x2_te_bugs

    clf2 = _build_classifier(model_kind, seed=seed, is_binary=False)
    clf2.fit(x2_tr_in, y2_tr)
    te_bug_preds = [str(p) for p in clf2.predict(x2_te_bugs_in).tolist()]
    stage2_clf_metrics = compute_stage2_clf_metrics(y2_te_bugs, te_bug_preds)

    # --- End-to-End Two-Stage Routing ---
    te_all_subtypes = [str(p) for p in clf2.predict(x2_te_all_in).tolist()]
    act0_failed_list = [bool(v) for v in splits.test["act0_failed"].tolist()]
    routed_records = route_two_stage_predictions(
        stage1_probs=te_probs,
        threshold=threshold,
        act0_failed=act0_failed_list,
        stage2_subtypes=te_all_subtypes,
        stage2_patches=[""] * len(splits.test),
    )

    n_total = len(splits.test)
    routed_count = sum(1 for r in routed_records if r["sent_to_stage2"])
    routing_summary = {
        "total_samples": n_total,
        "routed_to_stage2": routed_count,
        "routed_rate": routed_count / n_total if n_total else 0.0,
        "risky_to_stage2": sum(1 for r in routed_records if r["route"] == "RISKY->STAGE2"),
        "non_risky_ci_failed_to_stage2": sum(
            1 for r in routed_records if r["route"] == "NON-RISKY->CI_FAILED->STAGE2"
        ),
        "non_risky_ci_pass_to_pass": sum(
            1 for r in routed_records if r["route"] == "NON-RISKY->CI_PASS->PASS"
        ),
    }

    y_true_all = [normalize_failure_type(v).value for v in splits.test["failure_type"].tolist()]
    y_pred_all = [r["final_prediction"] for r in routed_records]
    all_labels = [ft.value for ft in FailureType]
    end_to_end = {
        "total_samples": n_total,
        "accuracy": sum(t == p for t, p in zip(y_true_all, y_pred_all, strict=True)) / n_total,
        "macro_f1": float(
            f1_score(y_true_all, y_pred_all, labels=all_labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true_all, y_pred_all, labels=all_labels, average="weighted", zero_division=0)
        ),
    }

    report: dict[str, Any] = {
        "model": f"classical_{model_kind}",
        "split": "test",
        "seed": seed,
        "timestamp": datetime.now(UTC).isoformat(),
        "stage1": stage1_metrics,
        "stage2_clf": stage2_clf_metrics,
        "routing": routing_summary,
        "end_to_end": end_to_end,
    }
    export_eval_reports(report, output_dir)
    return report
