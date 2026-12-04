"""Unit tests for Stage 1, Stage 2, Patch metrics, two-stage routing, and atomic report export."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest

from ci_pipeline.contracts import FAILURE_SUBTYPES, PATCH_COLUMNS
from ci_pipeline.eval.metrics import (
    calibrate_stage1_threshold,
    compute_bleu4,
    compute_patch_metrics,
    compute_stage1_metrics,
    compute_stage2_clf_metrics,
    export_eval_reports,
    is_valid_unified_diff,
    route_two_stage_predictions,
)

VALID_BUG_DIFF = (
    "diff --git a/app.py b/app.py\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1,2 +1,2 @@\n"
    "-return a - b\n"
    "+return a + b\n"
)

VALID_TEST_DIFF = (
    "diff --git a/tests/test_app.py b/tests/test_app.py\n"
    "--- a/tests/test_app.py\n"
    "+++ b/tests/test_app.py\n"
    "@@ -1,1 +1,1 @@\n"
    "-assert add(1, 2) == 0\n"
    "+assert add(1, 2) == 3\n"
)


def test_calibrate_stage1_threshold_finds_optimal_f1_threshold() -> None:
    y_true = [0, 0, 0, 1, 1, 1]
    y_prob = [0.10, 0.20, 0.25, 0.30, 0.35, 0.40]

    calibrated = calibrate_stage1_threshold(y_true, y_prob, metric="f1")
    assert 0.25 < calibrated["threshold"] <= 0.30
    assert calibrated["score"] == pytest.approx(1.0)


def test_calibrate_stage1_threshold_recall_mode_breaks_ties_with_f1() -> None:
    y_true = [0, 0, 0, 1, 1]
    y_prob = [0.10, 0.20, 0.30, 0.70, 0.90]

    calibrated = calibrate_stage1_threshold(y_true, y_prob, metric="recall")
    assert calibrated["score"] == pytest.approx(1.0)
    assert calibrated["threshold"] > 0.30


def test_calibrate_stage1_threshold_handles_single_class_safely() -> None:
    cal_neg = calibrate_stage1_threshold([0, 0, 0], [0.1, 0.4, 0.9], metric="f1")
    assert cal_neg["threshold"] == 0.5
    assert math.isfinite(cal_neg["score"])

    cal_pos = calibrate_stage1_threshold([1, 1, 1], [0.6, 0.7, 0.8], metric="recall")
    assert cal_pos["threshold"] == 0.5
    assert cal_pos["score"] == pytest.approx(1.0)


def test_compute_stage1_metrics_perfect_predictions() -> None:
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.8, 0.9]

    metrics = compute_stage1_metrics(y_true, y_prob, threshold=0.5)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["threshold"] == 0.5
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
    assert metrics["support_pos"] == 2
    assert metrics["support_neg"] == 2


def test_compute_stage1_metrics_single_class_returns_none_aucs() -> None:
    metrics = compute_stage1_metrics([0, 0, 0], [0.1, 0.2, 0.6], threshold=0.5)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["support_pos"] == 0
    assert metrics["support_neg"] == 3
    assert metrics["confusion_matrix"] == [[2, 1], [0, 0]]
    assert math.isfinite(metrics["f1"])


def test_compute_stage2_clf_metrics_covers_all_five_subtypes_even_when_missing() -> None:
    y_true = ["TYPE_A", "TYPE_A", "TYPE_B"]
    y_pred = ["TYPE_A", "TYPE_C", "TYPE_B"]

    metrics = compute_stage2_clf_metrics(y_true, y_pred)
    expected_labels = [ft.value for ft in FAILURE_SUBTYPES]
    assert metrics["labels"] == expected_labels
    assert len(metrics["confusion_matrix"]) == 5
    assert all(len(row) == 5 for row in metrics["confusion_matrix"])
    assert set(metrics["per_class"].keys()) == set(expected_labels)
    assert metrics["total_samples"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["TYPE_B"]["f1"] == pytest.approx(1.0)
    assert metrics["per_class"]["TYPE_D"]["support"] == 0
    assert metrics["per_class"]["TYPE_D"]["f1"] == 0.0
    assert math.isfinite(metrics["macro_f1"])
    assert math.isfinite(metrics["weighted_f1"])


@pytest.mark.parametrize(
    "text",
    [
        VALID_BUG_DIFF,
        f"[BUG_PATCH]\n{VALID_BUG_DIFF}",
        "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-x\n+y\n",
    ],
)
def test_is_valid_unified_diff_accepts_valid_diffs(text: str) -> None:
    assert is_valid_unified_diff(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n\t ",
        "just plain text\n- minus\n+ plus",
        "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n",  # no +/- body lines
        "--- a/app.py\n@@ -1,1 +1,1 @@\n-old\n+new\n",  # missing +++ header
        "--- a/app.py\n+++ b/app.py\n@@ not a hunk @@\n-old\n+new\n",
    ],
)
def test_is_valid_unified_diff_rejects_invalid_diffs(text: str) -> None:
    assert is_valid_unified_diff(text) is False


def test_is_valid_unified_diff_is_linear_time_against_redos_payloads() -> None:
    payloads = [
        "--- a/" * 50_000,
        "@@ " * 50_000,
        "--- a/x\n+++ b/x\n" + "@@ " + ("-1,1 " * 50_000),
    ]
    start = time.perf_counter()
    for payload in payloads:
        assert is_valid_unified_diff(payload) is False
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5


def test_compute_bleu4_bounds_and_properties() -> None:
    assert compute_bleu4("", "") == 0.0
    assert compute_bleu4(VALID_BUG_DIFF, "") == 0.0
    assert compute_bleu4("", VALID_BUG_DIFF) == 0.0
    assert compute_bleu4("return a + b", "return a + b") == pytest.approx(1.0)
    assert compute_bleu4("x", "x") == pytest.approx(1.0)
    assert compute_bleu4("foo bar baz qux", "alpha beta gamma delta") == 0.0

    partial = compute_bleu4("def add(a, b): return a + b", "def add(a, b): return a - b")
    assert 0.0 < partial < 1.0


def test_compute_patch_metrics_overall_and_per_category() -> None:
    refs = [
        f"[BUG_PATCH]\n{VALID_BUG_DIFF.strip()}",
        f"[BUG_PATCH]\n{VALID_BUG_DIFF.strip()}\n[TEST_PATCH]\n{VALID_TEST_DIFF.strip()}",
    ]
    preds = [
        f"[BUG_PATCH]\n{VALID_BUG_DIFF.strip()}",
        "[BUG_PATCH]\nnot a valid diff\n[TEST_PATCH]\n",
    ]

    metrics = compute_patch_metrics(refs, preds)
    assert metrics["total_samples"] == 2
    assert metrics["exact_match"] == pytest.approx(0.5)
    assert metrics["valid_diff_rate"] == pytest.approx(0.5)
    assert metrics["non_empty_pred_rate"] == pytest.approx(1.0)
    assert 0.0 <= metrics["mean_bleu4"] <= 1.0

    assert set(metrics["per_category"].keys()) == set(PATCH_COLUMNS)
    assert metrics["per_category"]["bug_patch"]["support"] == 2
    assert metrics["per_category"]["bug_patch"]["exact_match"] == pytest.approx(0.5)
    assert metrics["per_category"]["bug_patch"]["valid_diff_rate"] == pytest.approx(0.5)
    assert metrics["per_category"]["test_patch"]["support"] == 1
    assert metrics["per_category"]["test_patch"]["exact_match"] == 0.0
    assert metrics["per_category"]["workflow_patch"]["support"] == 0


def test_compute_patch_metrics_preserves_indented_tag_context_line_inside_bug_patch() -> None:
    bug_diff_with_tag_context = (
        "diff --git a/formatter.py b/formatter.py\n"
        "--- a/formatter.py\n"
        "+++ b/formatter.py\n"
        "@@ -1,3 +1,3 @@\n"
        " [TEST_PATCH]\n"
        "-return old()\n"
        "+return new()\n"
    )
    only_bug = f"[BUG_PATCH]\n{bug_diff_with_tag_context.strip()}"
    metrics_bug_only = compute_patch_metrics([only_bug], [only_bug])

    assert metrics_bug_only["exact_match"] == pytest.approx(1.0)
    assert metrics_bug_only["per_category"]["bug_patch"]["support"] == 1
    assert metrics_bug_only["per_category"]["bug_patch"]["pred_count"] == 1
    assert metrics_bug_only["per_category"]["bug_patch"]["exact_match"] == pytest.approx(1.0)
    assert metrics_bug_only["per_category"]["bug_patch"]["valid_diff_rate"] == pytest.approx(1.0)
    assert metrics_bug_only["per_category"]["test_patch"]["support"] == 0
    assert metrics_bug_only["per_category"]["test_patch"]["pred_count"] == 0

    both = (
        f"[BUG_PATCH]\n{bug_diff_with_tag_context.strip()}\n"
        f"[TEST_PATCH]\n{VALID_TEST_DIFF.strip()}"
    )
    metrics_both = compute_patch_metrics([both], [both])
    assert metrics_both["per_category"]["bug_patch"]["support"] == 1
    assert metrics_both["per_category"]["bug_patch"]["exact_match"] == pytest.approx(1.0)
    assert metrics_both["per_category"]["bug_patch"]["valid_diff_rate"] == pytest.approx(1.0)
    assert metrics_both["per_category"]["test_patch"]["support"] == 1
    assert metrics_both["per_category"]["test_patch"]["exact_match"] == pytest.approx(1.0)
    assert metrics_both["per_category"]["test_patch"]["valid_diff_rate"] == pytest.approx(1.0)


def test_route_two_stage_predictions_matches_pipeline_architecture() -> None:
    routed = route_two_stage_predictions(
        stage1_probs=[0.85, 0.20, 0.15, 0.50],
        threshold=0.50,
        act0_failed=[True, True, False, False],
        stage2_subtypes=["TYPE_A", "TYPE_D", "TYPE_B", "TYPE_C"],
        stage2_patches=[VALID_BUG_DIFF, VALID_TEST_DIFF, VALID_BUG_DIFF, ""],
    )
    assert len(routed) == 4

    # 1. RISKY + CI failed -> Stage 2
    assert routed[0]["stage1_pred"] == "RISKY"
    assert routed[0]["sent_to_stage2"] is True
    assert routed[0]["final_prediction"] == "TYPE_A"
    assert routed[0]["generated_patch"] == VALID_BUG_DIFF

    # 2. NON-RISKY + CI failed -> Stage 2 (with act[0] logs)
    assert routed[1]["stage1_pred"] == "NON-RISKY"
    assert routed[1]["sent_to_stage2"] is True
    assert routed[1]["final_prediction"] == "TYPE_D"
    assert routed[1]["generated_patch"] == VALID_TEST_DIFF

    # 3. NON-RISKY + CI passed -> PASS (no Stage 2)
    assert routed[2]["stage1_pred"] == "NON-RISKY"
    assert routed[2]["sent_to_stage2"] is False
    assert routed[2]["final_prediction"] == "PASS"
    assert routed[2]["generated_patch"] == ""

    # 4. Boundary prob == threshold -> RISKY -> Stage 2
    assert routed[3]["stage1_pred"] == "RISKY"
    assert routed[3]["sent_to_stage2"] is True
    assert routed[3]["final_prediction"] == "TYPE_C"
    assert routed[3]["generated_patch"] == ""


def test_export_eval_reports_writes_valid_json_and_markdown_tables(tmp_path: Path) -> None:
    report = {
        "stage1": compute_stage1_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5),
        "stage2_clf": compute_stage2_clf_metrics(["TYPE_A", "TYPE_B"], ["TYPE_A", "TYPE_B"]),
        "stage2_patch": compute_patch_metrics(
            [f"[BUG_PATCH]\n{VALID_BUG_DIFF.strip()}"],
            [f"[BUG_PATCH]\n{VALID_BUG_DIFF.strip()}"],
        ),
    }

    json_path, md_path = export_eval_reports(report, tmp_path / "eval_out")
    assert json_path.name == "eval_report.json"
    assert md_path.name == "eval_report.md"
    assert json_path.exists()
    assert md_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["stage1"]["f1"] == pytest.approx(1.0)
    assert loaded["stage2_clf"]["macro_f1"] == pytest.approx(0.4)

    md_text = md_path.read_text(encoding="utf-8")
    assert "Stage 1" in md_text
    assert "Stage 2" in md_text
    assert "TYPE_A" in md_text
    assert "Confusion Matrix" in md_text
    assert "bug_patch" in md_text


def test_metrics_handle_empty_and_mismatched_inputs_safely() -> None:
    assert calibrate_stage1_threshold([], []) == {"threshold": 0.5, "score": 0.0}
    s1_empty = compute_stage1_metrics([], [])
    assert s1_empty["roc_auc"] is None
    assert s1_empty["confusion_matrix"] == [[0, 0], [0, 0]]

    s2_empty = compute_stage2_clf_metrics([], [])
    assert s2_empty["total_samples"] == 0
    assert s2_empty["macro_f1"] == 0.0

    patch_empty = compute_patch_metrics([], [])
    assert patch_empty["total_samples"] == 0
    assert set(patch_empty["per_category"].keys()) == set(PATCH_COLUMNS)

    with pytest.raises(ValueError, match="Unsupported calibration metric"):
        calibrate_stage1_threshold([0, 1], [0.2, 0.8], metric="accuracy")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Mismatched sequence lengths"):
        compute_stage1_metrics([0, 1], [0.5])

    with pytest.raises(ValueError, match="Mismatched sequence lengths"):
        route_two_stage_predictions([0.5], 0.5, [True, False], ["TYPE_A"], [""])


def test_export_eval_reports_renders_metadata_na_aucs_and_routing_summary(tmp_path: Path) -> None:
    report = {
        "split": "test",
        "seed": 42,
        "stage1": compute_stage1_metrics([0, 0], [0.1, 0.2], threshold=0.5),
        "routing": {"sent_to_stage2_rate": 0.25, "total_samples": 4},
    }
    _, md_path = export_eval_reports(report, tmp_path)
    md_text = md_path.read_text(encoding="utf-8")
    assert "## Metadata" in md_text
    assert "`test`" in md_text
    assert "N/A" in md_text
    assert "## Two-Stage Routing Summary" in md_text
    assert "sent_to_stage2_rate" in md_text

