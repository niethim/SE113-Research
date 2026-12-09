"""Stage 1, Stage 2, and Patch evaluation metrics, two-stage routing, and atomic report export."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ci_pipeline.contracts import (
    FAILURE_SUBTYPES,
    PATCH_COLUMNS,
    TAG_TO_PATCH_COLUMN,
    FailureType,
)
from ci_pipeline.models.runtime import atomic_write_json, atomic_write_text

_CODE_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_THRESHOLD_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))


def _check_equal_lengths(names: tuple[str, ...], seqs: tuple[Sequence[Any], ...]) -> int:
    lengths = [len(s) for s in seqs]
    if len(set(lengths)) > 1:
        details = ", ".join(f"{name}={n}" for name, n in zip(names, lengths, strict=True))
        raise ValueError(f"Mismatched sequence lengths: {details}")
    return lengths[0] if lengths else 0


def calibrate_stage1_threshold(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    metric: Literal["f1", "recall"] = "f1",
) -> dict[str, float]:
    """Find the Stage 1 probability threshold maximizing F1 or Recall in O(N log N) time."""
    if metric not in {"f1", "recall"}:
        raise ValueError(f"Unsupported calibration metric {metric!r}. Expected 'f1' or 'recall'.")
    n = _check_equal_lengths(("y_true", "y_prob"), (y_true, y_prob))
    if n == 0:
        return {"threshold": 0.5, "score": 0.0}

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)

    if len(np.unique(yt)) < 2:
        y_pred = (yp >= 0.5).astype(np.int64)
        score_fn = f1_score if metric == "f1" else recall_score
        return {"threshold": 0.5, "score": float(score_fn(yt, y_pred, zero_division=0))}

    # Sort once so all candidate thresholds evaluate in O(log N) via searchsorted + suffix sums.
    order = np.argsort(yp, kind="mergesort")
    sorted_yp = yp[order]
    sorted_yt = yt[order]
    total_pos = int(sorted_yt.sum())

    suffix_pos = np.empty(n + 1, dtype=np.int64)
    suffix_pos[n] = 0
    suffix_pos[:n] = np.cumsum(sorted_yt[::-1])[::-1]

    clipped_probs = np.clip(np.unique(sorted_yp), 0.05, 0.95)
    candidates = np.unique(np.concatenate([np.asarray(_THRESHOLD_GRID), clipped_probs]))

    indices = np.searchsorted(sorted_yp, candidates, side="left")
    tp = suffix_pos[indices].astype(np.float64)
    pred_pos = (n - indices).astype(np.float64)
    fp = pred_pos - tp
    fn = total_pos - tp

    recalls = np.divide(tp, total_pos, out=np.zeros_like(tp), where=total_pos > 0)
    f1_denom = 2.0 * tp + fp + fn
    f1s = np.divide(2.0 * tp, f1_denom, out=np.zeros_like(tp), where=f1_denom > 0)

    primary = f1s if metric == "f1" else recalls
    secondary = recalls if metric == "f1" else f1s

    best_idx = 0
    best_key = (
        float(primary[0]),
        float(secondary[0]),
        -abs(float(candidates[0]) - 0.5),
    )
    for i in range(1, len(candidates)):
        key = (
            float(primary[i]),
            float(secondary[i]),
            -abs(float(candidates[i]) - 0.5),
        )
        if key > best_key:
            best_key = key
            best_idx = i

    return {
        "threshold": float(candidates[best_idx]),
        "score": float(primary[best_idx]),
    }


def compute_stage1_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary Stage 1 defect screening metrics with single-class AUC safety."""
    n = _check_equal_lengths(("y_true", "y_prob"), (y_true, y_prob))
    if n == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "pr_auc": None,
            "roc_auc": None,
            "threshold": float(threshold),
            "confusion_matrix": [[0, 0], [0, 0]],
            "support_pos": 0,
            "support_neg": 0,
        }

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    y_pred = (yp >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(yt)) >= 2
    roc_auc = float(roc_auc_score(yt, yp)) if has_both_classes else None
    pr_auc = float(average_precision_score(yt, yp)) if has_both_classes else None

    return {
        "accuracy": float(accuracy_score(yt, y_pred)),
        "precision": float(precision_score(yt, y_pred, zero_division=0)),
        "recall": float(recall_score(yt, y_pred, zero_division=0)),
        "f1": float(f1_score(yt, y_pred, zero_division=0)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(yt, y_pred, labels=[0, 1]).tolist(),
        "support_pos": int(np.sum(yt == 1)),
        "support_neg": int(np.sum(yt == 0)),
    }


def compute_stage2_clf_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> dict[str, Any]:
    """Compute 5-class Stage 2 failure subtyping metrics over canonical TYPE_A..TYPE_E."""
    n = _check_equal_lengths(("y_true", "y_pred"), (y_true, y_pred))
    labels = [ft.value for ft in FAILURE_SUBTYPES]

    if n == 0:
        return {
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "accuracy": 0.0,
            "labels": labels,
            "per_class": {
                lbl: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
                for lbl in labels
            },
            "confusion_matrix": [[0] * len(labels) for _ in labels],
            "total_samples": 0,
        }

    yt = list(y_true)
    yp = list(y_pred)
    prec, rec, f1, sup = precision_recall_fscore_support(
        yt,
        yp,
        labels=labels,
        average=None,
        zero_division=0,
    )
    per_class = {
        lbl: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(labels)
    }

    return {
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(yt, yp)),
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(yt, yp, labels=labels).tolist(),
        "total_samples": n,
    }


def _is_valid_hunk_range(token: str, prefix: str) -> bool:
    if not token.startswith(prefix) or len(token) < 2:
        return False
    body = token[1:]
    parts = body.split(",")
    if len(parts) > 2:
        return False
    return all(part.isdigit() for part in parts)


def _is_valid_hunk_header(line: str) -> bool:
    if not line.startswith("@@ "):
        return False
    end_idx = line.find(" @@", 3)
    if end_idx <= 3:
        return False
    tokens = line[3:end_idx].strip().split()
    if len(tokens) != 2:
        return False
    return _is_valid_hunk_range(tokens[0], "-") and _is_valid_hunk_range(tokens[1], "+")


def is_valid_unified_diff(text: str) -> bool:
    """Validate unified diff structure in strictly linear time (ReDoS-safe line scan)."""
    if not text or not text.strip():
        return False

    saw_old_header = False
    has_file_headers = False
    in_hunk = False

    for line in text.splitlines():
        if line.startswith("diff --git "):
            saw_old_header = False
            has_file_headers = False
            in_hunk = False
            continue
        if line.startswith("--- ") and line[4:].strip():
            saw_old_header = True
            has_file_headers = False
            in_hunk = False
            continue
        if line.startswith("+++ ") and line[4:].strip():
            has_file_headers = saw_old_header
            in_hunk = False
            continue
        if _is_valid_hunk_header(line):
            in_hunk = has_file_headers
            continue
        if in_hunk and (line.startswith("+") or line.startswith("-")):
            return True

    return False


def _tokenize_code(text: str) -> list[str]:
    if not text:
        return []
    return _CODE_TOKEN_RE.findall(text)


def compute_bleu4(reference: str, hypothesis: str) -> float:
    """Pure-Python smoothed sentence BLEU-4 (add-1 smoothing on n=2..4, exact brevity penalty)."""
    ref_tokens = _tokenize_code(reference)
    hyp_tokens = _tokenize_code(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return 0.0

    precisions: list[float] = []
    for n in range(1, 5):
        ref_ngrams = Counter(
            tuple(ref_tokens[i : i + n]) for i in range(max(0, len(ref_tokens) - n + 1))
        )
        hyp_ngrams = Counter(
            tuple(hyp_tokens[i : i + n]) for i in range(max(0, len(hyp_tokens) - n + 1))
        )
        total = sum(hyp_ngrams.values())
        clipped = sum(min(count, ref_ngrams[ng]) for ng, count in hyp_ngrams.items())

        if n == 1:
            if clipped == 0 or total == 0:
                return 0.0
            precisions.append(clipped / total)
        else:
            precisions.append((clipped + 1.0) / (total + 1.0))

    bp = (
        1.0
        if len(hyp_tokens) >= len(ref_tokens)
        else math.exp(1.0 - len(ref_tokens) / len(hyp_tokens))
    )
    score = bp * math.exp(sum(math.log(p) for p in precisions) / 4.0)
    return float(max(0.0, min(1.0, score)))


def _parse_tagged_patch_sections(text: str) -> dict[str, str]:
    """Self-contained linear-time parser for canonical tagged patch sections."""
    buckets: dict[str, list[str]] = {col: [] for col in PATCH_COLUMNS}
    current_col: str | None = None
    for line in (text or "").splitlines():
        # Preserve leading whitespace so unified diff context lines like " [TEST_PATCH]"
        # are not mistaken for top-level section headers.
        header_candidate = line.rstrip()
        if header_candidate in TAG_TO_PATCH_COLUMN:
            current_col = TAG_TO_PATCH_COLUMN[header_candidate]
            continue
        if current_col is not None:
            buckets[current_col].append(line)
    return {col: "\n".join(lines).strip() for col, lines in buckets.items()}


_CODEBLEU_LANG_MAP: dict[str, str] = {
    "python": "python",
    "py": "python",
    "go": "go",
    "golang": "go",
    "rust": "rust",
    "rs": "rust",
    "c#": "c_sharp",
    "csharp": "c_sharp",
    "c_sharp": "c_sharp",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "javascript",
    "ts": "javascript",
    "c++": "cpp",
    "cpp": "cpp",
    "c": "c",
}


def _strip_diff_for_codebleu(text: str) -> str:
    """Extract code lines from a tagged unified diff so CodeBLEU's AST/DFG parsers can parse it."""
    if not text or not text.strip():
        return ""
    code_lines: list[str] = []
    for line in text.splitlines():
        s = line.rstrip()
        if not s:
            continue
        if s in TAG_TO_PATCH_COLUMN:
            continue
        if s.startswith(("diff --git ", "index ", "--- ", "+++ ", "@@ ", "new file mode ", "deleted file mode ", "\\ No newline")):
            continue
        if line.startswith(("+", "-", " ")):
            code_lines.append(line[1:])
        else:
            code_lines.append(line)
    return "\n".join(code_lines).strip()


def compute_codebleu(reference: str, hypothesis: str, language: str = "python") -> float:
    """Compute CodeBLEU (Ren et al., 2020) over extracted code lines, falling back to BLEU-4."""
    ref_code = _strip_diff_for_codebleu(reference)
    hyp_code = _strip_diff_for_codebleu(hypothesis)
    if not ref_code or not hyp_code:
        return 0.0
    cb_lang = _CODEBLEU_LANG_MAP.get((language or "python").strip().lower(), "python")
    try:
        from codebleu import calc_codebleu  # type: ignore[import-untyped]

        res = calc_codebleu([ref_code], [hyp_code], lang=cb_lang)
        val = float(res.get("codebleu", 0.0))
        return float(max(0.0, min(1.0, val))) if math.isfinite(val) else 0.0
    except Exception:
        return compute_bleu4(ref_code, hyp_code)


def compute_patch_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    languages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute overall and per-category Stage 2 tagged patch generation metrics (CodeBLEU + BLEU-4)."""
    n = _check_equal_lengths(("references", "predictions"), (references, predictions))
    if n == 0:
        return {
            "exact_match": 0.0,
            "mean_codebleu": 0.0,
            "mean_bleu4": 0.0,
            "valid_diff_rate": 0.0,
            "non_empty_pred_rate": 0.0,
            "total_samples": 0,
            "per_category": {
                col: {
                    "support": 0,
                    "pred_count": 0,
                    "exact_match": 0.0,
                    "mean_codebleu": 0.0,
                    "mean_bleu4": 0.0,
                    "valid_diff_rate": 0.0,
                }
                for col in PATCH_COLUMNS
            },
        }

    langs = list(languages) if languages is not None and len(languages) == n else ["python"] * n

    exact_matches = 0
    bleu_scores: list[float] = []
    codebleu_scores: list[float] = []
    valid_diffs = 0
    non_empty_preds = 0

    cat_pairs: dict[str, list[tuple[str, str, str]]] = {col: [] for col in PATCH_COLUMNS}
    cat_pred_counts: dict[str, int] = {col: 0 for col in PATCH_COLUMNS}

    for ref, pred, lang in zip(references, predictions, langs, strict=True):
        ref_s = (ref or "").strip()
        pred_s = (pred or "").strip()
        if ref_s == pred_s:
            exact_matches += 1
        bleu_scores.append(compute_bleu4(ref_s, pred_s))
        codebleu_scores.append(compute_codebleu(ref_s, pred_s, language=lang))
        if pred_s:
            non_empty_preds += 1
        if is_valid_unified_diff(pred_s):
            valid_diffs += 1

        ref_sections = _parse_tagged_patch_sections(ref_s)
        pred_sections = _parse_tagged_patch_sections(pred_s)
        for col in PATCH_COLUMNS:
            if pred_sections[col]:
                cat_pred_counts[col] += 1
            if ref_sections[col]:
                cat_pairs[col].append((ref_sections[col], pred_sections[col], lang))

    per_category: dict[str, dict[str, Any]] = {}
    for col in PATCH_COLUMNS:
        pairs = cat_pairs[col]
        support = len(pairs)
        if support == 0:
            per_category[col] = {
                "support": 0,
                "pred_count": cat_pred_counts[col],
                "exact_match": 0.0,
                "mean_codebleu": 0.0,
                "mean_bleu4": 0.0,
                "valid_diff_rate": 0.0,
            }
        else:
            per_category[col] = {
                "support": support,
                "pred_count": cat_pred_counts[col],
                "exact_match": sum(1 for r, p, _ in pairs if r == p) / support,
                "mean_codebleu": sum(compute_codebleu(r, p, language=lg) for r, p, lg in pairs) / support,
                "mean_bleu4": sum(compute_bleu4(r, p) for r, p, _ in pairs) / support,
                "valid_diff_rate": sum(1 for _, p, _ in pairs if is_valid_unified_diff(p)) / support,
            }

    return {
        "exact_match": exact_matches / n,
        "mean_codebleu": sum(codebleu_scores) / n,
        "mean_bleu4": sum(bleu_scores) / n,
        "valid_diff_rate": valid_diffs / n,
        "non_empty_pred_rate": non_empty_preds / n,
        "total_samples": n,
        "per_category": per_category,
    }


def route_two_stage_predictions(
    stage1_probs: Sequence[float],
    threshold: float,
    act0_failed: Sequence[bool],
    stage2_subtypes: Sequence[str],
    stage2_patches: Sequence[str],
) -> list[dict[str, Any]]:
    """Apply pipeline.jpg two-stage routing: RISKY or act[0]-FAILED -> Stage 2; else PASS."""
    n = _check_equal_lengths(
        ("stage1_probs", "act0_failed", "stage2_subtypes", "stage2_patches"),
        (stage1_probs, act0_failed, stage2_subtypes, stage2_patches),
    )
    routed: list[dict[str, Any]] = []
    for i in range(n):
        prob = float(stage1_probs[i])
        s1_pred = "RISKY" if prob >= threshold else "NON-RISKY"
        ci_failed = bool(act0_failed[i])
        sent_to_stage2 = (s1_pred == "RISKY") or ci_failed
        if sent_to_stage2:
            final_prediction = str(stage2_subtypes[i])
            generated_patch = str(stage2_patches[i] or "")
            route = "RISKY->STAGE2" if s1_pred == "RISKY" else "NON-RISKY->CI_FAILED->STAGE2"
        else:
            final_prediction = FailureType.PASS.value
            generated_patch = ""
            route = "NON-RISKY->CI_PASS->PASS"

        routed.append(
            {
                "stage1_prob": prob,
                "stage1_pred": s1_pred,
                "act0_failed": ci_failed,
                "sent_to_stage2": sent_to_stage2,
                "route": route,
                "final_prediction": final_prediction,
                "generated_patch": generated_patch,
            }
        )
    return routed


def _fmt_metric(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _render_eval_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = ["# CI Pipeline Evaluation Report", ""]

    meta_keys = [k for k in ("split", "seed", "timestamp") if k in report]
    if meta_keys:
        lines.append("## Metadata")
        lines.append("")
        for key in meta_keys:
            lines.append(f"- **{key}**: `{report[key]}`")
        lines.append("")

    if "stage1" in report and isinstance(report["stage1"], dict):
        s1 = report["stage1"]
        pos_sup = s1.get("support_pos", 0)
        neg_sup = s1.get("support_neg", 0)
        lines.extend(
            [
                "## Stage 1: Quick Defect Screening",
                "",
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| Threshold | {_fmt_metric(s1.get('threshold'))} |",
                f"| Accuracy | {_fmt_metric(s1.get('accuracy'))} |",
                f"| Precision | {_fmt_metric(s1.get('precision'))} |",
                f"| Recall | {_fmt_metric(s1.get('recall'))} |",
                f"| F1 | {_fmt_metric(s1.get('f1'))} |",
                f"| PR-AUC | {_fmt_metric(s1.get('pr_auc'))} |",
                f"| ROC-AUC | {_fmt_metric(s1.get('roc_auc'))} |",
                f"| Support (Pos / Neg) | {pos_sup} / {neg_sup} |",
                "",
            ]
        )
        cm = s1.get("confusion_matrix")
        if isinstance(cm, list) and len(cm) == 2:
            lines.extend(
                [
                    "### Stage 1 Confusion Matrix",
                    "",
                    "| Actual \\ Pred | NON-RISKY (0) | RISKY (1) |",
                    "| :--- | ---: | ---: |",
                    f"| NON-RISKY (0) | {cm[0][0]} | {cm[0][1]} |",
                    f"| RISKY (1) | {cm[1][0]} | {cm[1][1]} |",
                    "",
                ]
            )

    if "stage2_clf" in report and isinstance(report["stage2_clf"], dict):
        s2 = report["stage2_clf"]
        lines.extend(
            [
                "## Stage 2: Failure Subtyping (TYPE_A–TYPE_E)",
                "",
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| Macro F1 | {_fmt_metric(s2.get('macro_f1'))} |",
                f"| Weighted F1 | {_fmt_metric(s2.get('weighted_f1'))} |",
                f"| Accuracy | {_fmt_metric(s2.get('accuracy'))} |",
                f"| Total Samples | {s2.get('total_samples', 0)} |",
                "",
                "### Per-Class Metrics",
                "",
                "| Subtype | Precision | Recall | F1 | Support |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        labels = s2.get("labels") or [ft.value for ft in FAILURE_SUBTYPES]
        per_class = s2.get("per_class") or {}
        for lbl in labels:
            stats = per_class.get(lbl, {})
            lines.append(
                f"| {lbl} | {_fmt_metric(stats.get('precision', 0.0))} "
                f"| {_fmt_metric(stats.get('recall', 0.0))} "
                f"| {_fmt_metric(stats.get('f1', 0.0))} "
                f"| {stats.get('support', 0)} |"
            )
        lines.append("")

        cm = s2.get("confusion_matrix")
        if isinstance(cm, list) and len(cm) == len(labels):
            header = "| Actual \\ Pred | " + " | ".join(labels) + " |"
            sep = "| :--- | " + " | ".join("---:" for _ in labels) + " |"
            lines.extend(["### Stage 2 Confusion Matrix", "", header, sep])
            for lbl, row in zip(labels, cm, strict=True):
                lines.append(f"| {lbl} | " + " | ".join(str(x) for x in row) + " |")
            lines.append("")

    if "stage2_patch" in report and isinstance(report["stage2_patch"], dict):
        sp = report["stage2_patch"]
        lines.extend(
            [
                "## Stage 2: Tagged Patch Generation",
                "",
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| Exact Match | {_fmt_metric(sp.get('exact_match'))} |",
                f"| Mean CodeBLEU | {_fmt_metric(sp.get('mean_codebleu'))} |",
                f"| Mean BLEU-4 | {_fmt_metric(sp.get('mean_bleu4'))} |",
                f"| Valid Diff Rate | {_fmt_metric(sp.get('valid_diff_rate'))} |",
                f"| Non-Empty Pred Rate | {_fmt_metric(sp.get('non_empty_pred_rate'))} |",
                f"| Total Samples | {sp.get('total_samples', 0)} |",
                "",
                "### Per-Category Patch Metrics",
                "",
                "| Category | Support | Pred Count | Exact Match | Mean CodeBLEU | Mean BLEU-4 | Valid Diff Rate |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        per_cat = sp.get("per_category") or {}
        for col in PATCH_COLUMNS:
            stats = per_cat.get(col, {})
            lines.append(
                f"| {col} | {stats.get('support', 0)} | {stats.get('pred_count', 0)} "
                f"| {_fmt_metric(stats.get('exact_match', 0.0))} "
                f"| {_fmt_metric(stats.get('mean_codebleu', 0.0))} "
                f"| {_fmt_metric(stats.get('mean_bleu4', 0.0))} "
                f"| {_fmt_metric(stats.get('valid_diff_rate', 0.0))} |"
            )
        lines.append("")

    for section_key, title in (
        ("end_to_end", "## End-to-End Two-Stage Summary"),
        ("routing", "## Two-Stage Routing Summary"),
    ):
        section = report.get(section_key)
        if isinstance(section, dict) and section:
            lines.extend([title, "", "| Metric | Value |", "| :--- | ---: |"])
            for k, v in section.items():
                lines.append(f"| {k} | {_fmt_metric(v)} |")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_eval_reports(
    report: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Atomically write eval_report.json and human-readable eval_report.md."""
    out = Path(output_dir)
    json_path = atomic_write_json(report, out / "eval_report.json")
    md_path = atomic_write_text(_render_eval_markdown(report), out / "eval_report.md")
    return json_path, md_path
