"""End-to-end CLI integration tests covering all 7 subcommands, routing invariants, and errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from ci_pipeline.cli import _prepare_inference_dataframe, app
from ci_pipeline.contracts import (
    FAILURE_SUBTYPES,
    FORBIDDEN_INPUT_COLS,
    PATCH_COLUMNS,
    PREPARED_SCHEMA_COLUMNS,
    FailureType,
    PipelineConfig,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "default.yaml"

runner = CliRunner()

EXPECTED_PREDICTION_COLUMNS = [
    "record_id",
    "repository",
    "previous_commit_hash",
    "stage1_prob",
    "stage1_pred",
    "act0_failed",
    "sent_to_stage2",
    "final_prediction",
    "generated_patch",
    "pred_bug_patch",
    "pred_test_patch",
    "pred_dependency_patch",
    "pred_workflow_patch",
    "pred_non_code_patch",
]


def _train_tiny_pipeline_models(
    tmp_path: Path,
    synthetic_prepared_df: pd.DataFrame,
    tiny_roberta_dir: Path,
    tiny_t5_dir: Path,
) -> dict[str, Path]:
    """Helper to prepare, split, and train tiny CPU models via CLI for downstream tests."""
    raw_parquet = tmp_path / "seed_raw.parquet"
    prepared_parquet = tmp_path / "seed_prepared.parquet"
    splits_dir = tmp_path / "seed_splits"
    s1_dir = tmp_path / "seed_s1"
    s2_clf_dir = tmp_path / "seed_s2_clf"
    s2_patch_dir = tmp_path / "seed_s2_patch"

    synthetic_prepared_df.to_parquet(raw_parquet, index=False)

    for args in (
        ["prepare", "--input", str(raw_parquet), "--output", str(prepared_parquet), "--skip-git"],
        [
            "split",
            "--input",
            str(prepared_parquet),
            "--output-dir",
            str(splits_dir),
            "--strategy",
            "repo",
            "--seed",
            "42",
        ],
        [
            "train-s1",
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(s1_dir),
            "--model-name-or-path",
            str(tiny_roberta_dir),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--cpu",
        ],
        [
            "train-s2-clf",
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(s2_clf_dir),
            "--model-name-or-path",
            str(tiny_roberta_dir),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--cpu",
        ],
        [
            "train-s2-patch",
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(s2_patch_dir),
            "--model-name-or-path",
            str(tiny_t5_dir),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--cpu",
        ],
    ):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, f"CLI failed for {args}: {res.output}"

    return {
        "prepared": prepared_parquet,
        "splits_dir": splits_dir,
        "s1_dir": s1_dir,
        "s2_clf_dir": s2_clf_dir,
        "s2_patch_dir": s2_patch_dir,
    }


def test_prepare_skip_git_on_real_sample_json_and_pretty_json(
    tmp_path: Path, sample_json_pair: tuple[Path, Path]
) -> None:
    """prepare --skip-git ingests both sample JSON files identically with exact 20 rows."""
    jsonl_path, pretty_path = sample_json_pair
    out_jsonl = tmp_path / "sample_jsonl.parquet"
    out_pretty = tmp_path / "sample_pretty.parquet"

    res_jsonl = runner.invoke(
        app,
        ["prepare", "--input", str(jsonl_path), "--output", str(out_jsonl), "--skip-git"],
    )
    assert res_jsonl.exit_code == 0, res_jsonl.output

    res_pretty = runner.invoke(
        app,
        [
            "prepare",
            "--input",
            str(pretty_path),
            "--output",
            str(out_pretty),
            "--skip-git",
        ],
    )
    assert res_pretty.exit_code == 0, res_pretty.output

    df_jsonl = pd.read_parquet(out_jsonl)
    df_pretty = pd.read_parquet(out_pretty)

    for df in (df_jsonl, df_pretty):
        assert len(df) == 20
        assert list(df.columns) == list(PREPARED_SCHEMA_COLUMNS)
        assert df["record_id"].nunique() == 20
        assert bool(df.iloc[0]["act0_present"]) is False
        assert bool(df.iloc[0]["act0_failed"]) is False
        assert all(bool(x) is True for x in df.iloc[1:]["act0_present"].tolist())
        assert all(ft == FailureType.PASS.value for ft in df["failure_type"].tolist())

    pd.testing.assert_frame_equal(df_jsonl, df_pretty, check_dtype=True)


def test_prepare_with_local_git_repo_and_checkpoint_idempotency(
    tmp_path: Path,
    local_git_repo: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare enriches real local git commits in parallel and reuses checkpoints on rerun."""
    raw_csv = tmp_path / "local_git_raw.csv"
    ckpt_dir = tmp_path / "git_ckpts"
    out_first = tmp_path / "prepared_first.parquet"
    out_second = tmp_path / "prepared_second.parquet"

    shas = [
        ("root", local_git_repo["root_sha"]),
        ("normal", local_git_repo["normal_sha"]),
        ("lockfile", local_git_repo["lockfile_sha"]),
        ("binary_unicode", local_git_repo["binary_unicode_sha"]),
        ("merge", local_git_repo["merge_sha"]),
    ]
    rows = [
        {
            "repository": "local/sample-repo",
            "language": "python",
            "clone_url": local_git_repo["url"],
            "previous_commit_hash": sha,
            "commit_hash": f"{idx + 1:040x}",
            "previous_commit_message": f"msg for {name}",
            "previous_commit_timestamp": f"2024-02-0{idx + 1}T12:00:00+00:00Z",
            "failure_type": "PASS" if idx % 2 == 0 else "TYPE_A",
        }
        for idx, (name, sha) in enumerate(shas)
    ]
    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    res1 = runner.invoke(
        app,
        [
            "prepare",
            "--input",
            str(raw_csv),
            "--output",
            str(out_first),
            "--allow-local-repos",
            "--workers",
            "2",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert res1.exit_code == 0, res1.output
    df1 = pd.read_parquet(out_first)
    assert len(df1) == 5
    status_by_sha = dict(
        zip(df1["previous_commit_hash"], df1["incoming_diff_status"], strict=True)
    )
    assert status_by_sha[local_git_repo["root_sha"]] == "root_commit"
    assert status_by_sha[local_git_repo["normal_sha"]] == "ok"
    assert status_by_sha[local_git_repo["lockfile_sha"]] == "ok"
    assert status_by_sha[local_git_repo["binary_unicode_sha"]] == "ok"
    assert status_by_sha[local_git_repo["merge_sha"]] == "ok"

    # Lockfile uv.lock must be excluded from lockfile commit diff and changed_paths
    lock_row = df1[df1["previous_commit_hash"] == local_git_repo["lockfile_sha"]].iloc[0]
    assert "uv.lock" not in lock_row["changed_paths"]
    assert "utils.py" in lock_row["changed_paths"]
    assert "VALUE = 42" in lock_row["incoming_diff"]

    ckpt_files = list(ckpt_dir.glob("*.parquet"))
    assert len(ckpt_files) == 1

    # Second run must reuse checkpoint shard without calling git clone again
    def _forbid_clone(*_args: Any, **_kwargs: Any) -> bool:
        raise AssertionError("_clone_bare_repo should not be called when checkpoint is warm")

    monkeypatch.setattr("ci_pipeline.io.git_extractor._clone_bare_repo", _forbid_clone)

    res2 = runner.invoke(
        app,
        [
            "prepare",
            "--input",
            str(raw_csv),
            "--output",
            str(out_second),
            "--allow-local-repos",
            "--workers",
            "2",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert res2.exit_code == 0, res2.output
    df2 = pd.read_parquet(out_second)
    pd.testing.assert_frame_equal(df1, df2, check_dtype=True)


@pytest.mark.parametrize("input_fmt", ["csv", "parquet"])
def test_full_7_step_cli_pipeline(
    tmp_path: Path,
    synthetic_prepared_df: pd.DataFrame,
    tiny_roberta_dir: Path,
    tiny_t5_dir: Path,
    input_fmt: str,
) -> None:
    """Full 7-step CLI pipeline works end-to-end on both CSV and Parquet inputs."""
    raw_input = tmp_path / f"input.{input_fmt}"
    if input_fmt == "csv":
        synthetic_prepared_df.to_csv(raw_input, index=False)
    else:
        synthetic_prepared_df.to_parquet(raw_input, index=False)

    prepared_path = tmp_path / "prepared.parquet"
    splits_dir = tmp_path / "splits"
    s1_dir = tmp_path / "stage1"
    s2_clf_dir = tmp_path / "stage2_clf"
    s2_patch_dir = tmp_path / "stage2_patch"
    eval_dir = tmp_path / "eval"
    pred_parquet = tmp_path / "predictions.parquet"
    pred_csv = tmp_path / "predictions.csv"

    # 1. prepare --skip-git
    r1 = runner.invoke(
        app,
        [
            "prepare",
            "--input",
            str(raw_input),
            "--output",
            str(prepared_path),
            "--skip-git",
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert prepared_path.exists()

    # 2. split
    r2 = runner.invoke(
        app,
        [
            "split",
            "--input",
            str(prepared_path),
            "--output-dir",
            str(splits_dir),
            "--strategy",
            "repo",
            "--seed",
            "42",
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert (splits_dir / "train.parquet").exists()
    assert (splits_dir / "val.parquet").exists()
    assert (splits_dir / "test.parquet").exists()
    assert (splits_dir / "split_metadata.json").exists()

    train_repos = set(pd.read_parquet(splits_dir / "train.parquet")["repository"])
    val_repos = set(pd.read_parquet(splits_dir / "val.parquet")["repository"])
    test_repos = set(pd.read_parquet(splits_dir / "test.parquet")["repository"])
    assert train_repos.isdisjoint(val_repos)
    assert train_repos.isdisjoint(test_repos)
    assert val_repos.isdisjoint(test_repos)

    # 3. train-s1
    r3 = runner.invoke(
        app,
        [
            "train-s1",
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(s1_dir),
            "--model-name-or-path",
            str(tiny_roberta_dir),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--cpu",
        ],
    )
    assert r3.exit_code == 0, r3.output
    assert (s1_dir / "stage1_meta.json").exists()

    # 4. train-s2-clf
    r4 = runner.invoke(
        app,
        [
            "train-s2-clf",
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(s2_clf_dir),
            "--model-name-or-path",
            str(tiny_roberta_dir),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--cpu",
        ],
    )
    assert r4.exit_code == 0, r4.output
    assert (s2_clf_dir / "stage2_clf_meta.json").exists()

    # 5. train-s2-patch
    r5 = runner.invoke(
        app,
        [
            "train-s2-patch",
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(s2_patch_dir),
            "--model-name-or-path",
            str(tiny_t5_dir),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--cpu",
        ],
    )
    assert r5.exit_code == 0, r5.output
    assert (s2_patch_dir / "stage2_patch_meta.json").exists()

    # 6. evaluate (test split)
    r6 = runner.invoke(
        app,
        [
            "evaluate",
            "--splits-dir",
            str(splits_dir),
            "--stage1-dir",
            str(s1_dir),
            "--stage2-clf-dir",
            str(s2_clf_dir),
            "--stage2-patch-dir",
            str(s2_patch_dir),
            "--output-dir",
            str(eval_dir),
            "--split",
            "test",
            "--cpu",
        ],
    )
    assert r6.exit_code == 0, r6.output
    report_json_path = eval_dir / "eval_report.json"
    report_md_path = eval_dir / "eval_report.md"
    assert report_json_path.exists()
    assert report_md_path.exists()

    report = json.loads(report_json_path.read_text(encoding="utf-8"))
    assert report["split"] == "test"
    assert "stage1" in report and "f1" in report["stage1"]
    assert "stage2_clf" in report and "macro_f1" in report["stage2_clf"]
    assert "stage2_patch" in report and "mean_bleu4" in report["stage2_patch"]
    assert "routing" in report and "end_to_end" in report

    md_text = report_md_path.read_text(encoding="utf-8")
    assert "## Stage 1: Quick Defect Screening" in md_text
    assert "## Stage 2: Failure Subtyping (TYPE_A–TYPE_E)" in md_text
    assert "## Stage 2: Tagged Patch Generation" in md_text
    assert "## End-to-End Two-Stage Summary" in md_text
    assert "## Two-Stage Routing Summary" in md_text

    # 7. predict to both Parquet and CSV
    test_parquet = splits_dir / "test.parquet"
    n_test = len(pd.read_parquet(test_parquet))

    for out_file in (pred_parquet, pred_csv):
        r7 = runner.invoke(
            app,
            [
                "predict",
                "--input",
                str(test_parquet),
                "--stage1-dir",
                str(s1_dir),
                "--stage2-clf-dir",
                str(s2_clf_dir),
                "--stage2-patch-dir",
                str(s2_patch_dir),
                "--output",
                str(out_file),
                "--cpu",
            ],
        )
        assert r7.exit_code == 0, r7.output
        assert out_file.exists()

    df_pred_pq = pd.read_parquet(pred_parquet)
    df_pred_csv = pd.read_csv(pred_csv, keep_default_na=False)
    assert len(df_pred_pq) == n_test
    assert len(df_pred_csv) == n_test
    assert list(df_pred_pq.columns) == EXPECTED_PREDICTION_COLUMNS
    assert list(df_pred_csv.columns) == EXPECTED_PREDICTION_COLUMNS

    valid_finals = {ft.value for ft in FailureType}
    assert set(df_pred_pq["final_prediction"]).issubset(valid_finals)


def test_predict_unlabeled_csv_enforces_two_stage_routing_invariant(
    tmp_path: Path,
    synthetic_prepared_df: pd.DataFrame,
    tiny_roberta_dir: Path,
    tiny_t5_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """predict handles unlabeled CSV (no failure_type/patches) and routes Stage 2 with act[0]."""
    artifacts = _train_tiny_pipeline_models(
        tmp_path, synthetic_prepared_df, tiny_roberta_dir, tiny_t5_dir
    )

    unlabeled_csv = tmp_path / "unlabeled_inference.csv"
    diff_tpl = "diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-1\n+2\n"
    unlabeled_df = pd.DataFrame(
        [
            {
                "record_id": "row-0-risky-failed",
                "repository": "acme/svc",
                "previous_commit_hash": "a" * 40,
                "language": "python",
                "previous_commit_message": "risky and ci failed",
                "incoming_diff": diff_tpl.format(f="a.py"),
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "a.py",
                "act0_present": True,
                "act0_failed": True,
                "act0_return_code": 1,
                "act0_stdout": "ACT0_LOG_ROW0 AssertionError: boom",
                "act0_stderr": "",
                "act0_test_summary": "test_zero FAILED",
            },
            {
                "record_id": "row-1-risky-passed",
                "repository": "acme/svc",
                "previous_commit_hash": "b" * 40,
                "language": "python",
                "previous_commit_message": "risky but ci passed",
                "incoming_diff": diff_tpl.format(f="b.py"),
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "b.py",
                "act0_present": True,
                "act0_failed": False,
                "act0_return_code": 0,
                "act0_stdout": "ACT0_LOG_ROW1 all tests green",
                "act0_stderr": "",
                "act0_test_summary": "",
            },
            {
                "record_id": "row-2-nonrisky-failed",
                "repository": "acme/svc",
                "previous_commit_hash": "c" * 40,
                "language": "python",
                "previous_commit_message": "non-risky yet ci failed",
                "incoming_diff": diff_tpl.format(f="c.py"),
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "c.py",
                "act0_present": True,
                "act0_failed": True,
                "act0_return_code": 2,
                "act0_stdout": "ACT0_LOG_ROW2 ImportError: missing dep",
                "act0_stderr": "pip error",
                "act0_test_summary": "test_two FAILED",
            },
            {
                "record_id": "row-3-nonrisky-passed",
                "repository": "acme/svc",
                "previous_commit_hash": "d" * 40,
                "language": "python",
                "previous_commit_message": "non-risky and ci passed",
                "incoming_diff": diff_tpl.format(f="d.py"),
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "d.py",
                "act0_present": True,
                "act0_failed": False,
                "act0_return_code": 0,
                "act0_stdout": "ACT0_LOG_ROW3 ok",
                "act0_stderr": "",
                "act0_test_summary": "",
            },
        ]
    )
    assert "failure_type" not in unlabeled_df.columns
    assert not any(col in unlabeled_df.columns for col in PATCH_COLUMNS)
    unlabeled_df.to_csv(unlabeled_csv, index=False)

    # Control Stage 1 probabilities deterministically while running real Stage 2 models
    def _fake_predict_stage1(
        df: pd.DataFrame,
        model_dir: str | Path,
        batch_size: int = 4,
        prefer_cuda: bool = True,
    ) -> dict[str, Any]:
        assert "failure_type" not in df.columns
        probs = [0.92, 0.81, 0.15, 0.08]
        return {
            "probabilities": probs,
            "predictions": [1, 1, 0, 0],
            "labels": ["RISKY", "RISKY", "NON-RISKY", "NON-RISKY"],
            "threshold": 0.5,
        }

    captured_s2_clf_dfs: list[pd.DataFrame] = []
    captured_s2_patch_dfs: list[pd.DataFrame] = []

    from ci_pipeline.models import stage2_clf as s2_clf_mod
    from ci_pipeline.models import stage2_patch as s2_patch_mod

    orig_predict_s2_clf = s2_clf_mod.predict_stage2_clf
    orig_predict_s2_patch = s2_patch_mod.predict_stage2_patch

    def _spy_s2_clf(df: pd.DataFrame, *args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_s2_clf_dfs.append(df.copy())
        return orig_predict_s2_clf(df, *args, **kwargs)

    def _spy_s2_patch(df: pd.DataFrame, *args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_s2_patch_dfs.append(df.copy())
        return orig_predict_s2_patch(df, *args, **kwargs)

    monkeypatch.setattr("ci_pipeline.cli.predict_stage1", _fake_predict_stage1)
    monkeypatch.setattr("ci_pipeline.cli.predict_stage2_clf", _spy_s2_clf)
    monkeypatch.setattr("ci_pipeline.cli.predict_stage2_patch", _spy_s2_patch)

    out_parquet = tmp_path / "unlabeled_preds.parquet"
    res = runner.invoke(
        app,
        [
            "predict",
            "--input",
            str(unlabeled_csv),
            "--stage1-dir",
            str(artifacts["s1_dir"]),
            "--stage2-clf-dir",
            str(artifacts["s2_clf_dir"]),
            "--stage2-patch-dir",
            str(artifacts["s2_patch_dir"]),
            "--output",
            str(out_parquet),
            "--cpu",
        ],
    )
    assert res.exit_code == 0, res.output

    # Exactly 3 rows routed to Stage 2: rows 0, 1, 2 (row 3 must NEVER enter Stage 2)
    assert len(captured_s2_clf_dfs) == 1
    assert len(captured_s2_patch_dfs) == 1
    s2_clf_in = captured_s2_clf_dfs[0]
    s2_patch_in = captured_s2_patch_dfs[0]
    expected_routed_ids = [
        "row-0-risky-failed",
        "row-1-risky-passed",
        "row-2-nonrisky-failed",
    ]
    assert s2_clf_in["record_id"].tolist() == expected_routed_ids
    assert s2_patch_in["record_id"].tolist() == expected_routed_ids
    assert "ACT0_LOG_ROW0" in s2_clf_in.iloc[0]["act0_stdout"]
    assert "ACT0_LOG_ROW1" in s2_clf_in.iloc[1]["act0_stdout"]
    assert "ACT0_LOG_ROW2" in s2_clf_in.iloc[2]["act0_stdout"]
    assert "failure_type" not in s2_clf_in.columns

    preds = pd.read_parquet(out_parquet)
    assert len(preds) == 4
    assert list(preds.columns) == EXPECTED_PREDICTION_COLUMNS
    assert "failure_type" not in preds.columns

    subtype_values = {ft.value for ft in FAILURE_SUBTYPES}
    # Rows 0, 1, 2 routed to Stage 2 -> subtype predictions
    for i in (0, 1, 2):
        assert bool(preds.iloc[i]["sent_to_stage2"]) is True
        assert preds.iloc[i]["final_prediction"] in subtype_values

    # Row 3: NON-RISKY + act0_failed=False -> PASS + empty patch
    row3 = preds.iloc[3]
    assert row3["stage1_pred"] == "NON-RISKY"
    assert bool(row3["act0_failed"]) is False
    assert bool(row3["sent_to_stage2"]) is False
    assert row3["final_prediction"] == FailureType.PASS.value
    assert row3["generated_patch"] == ""
    for col in PATCH_COLUMNS:
        assert row3[f"pred_{col}"] == ""


def test_predict_unlabeled_raw_json_with_actions_runs(
    tmp_path: Path,
    synthetic_prepared_df: pd.DataFrame,
    tiny_roberta_dir: Path,
    tiny_t5_dir: Path,
) -> None:
    """predict flattens raw actions_runs[0] on unlabeled JSON without leaking dummy labels."""
    artifacts = _train_tiny_pipeline_models(
        tmp_path, synthetic_prepared_df, tiny_roberta_dir, tiny_t5_dir
    )

    raw_json = tmp_path / "unlabeled_raw.json"
    raw_records = [
        {
            "repository": "acme/raw-repo",
            "language": "python",
            "previous_commit_hash": "e" * 40,
            "previous_commit_message": "bump dep",
            "incoming_diff": (
                "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n"
            ),
            "actions_runs": [
                [
                    {
                        "failed": True,
                        "return_code": 1,
                        "stdout": "FAILED tests/test_x.py",
                        "stderr": "ModuleNotFoundError",
                        "tests": [],
                    }
                ],
                None,
                [{"failed": False, "return_code": 0, "stdout": "FUTURE_ORACLE_LEAK"}],
            ],
        }
    ]
    raw_json.write_text(json.dumps(raw_records), encoding="utf-8")

    out_parquet = tmp_path / "raw_preds.parquet"
    res = runner.invoke(
        app,
        [
            "predict",
            "--input",
            str(raw_json),
            "--stage1-dir",
            str(artifacts["s1_dir"]),
            "--stage2-clf-dir",
            str(artifacts["s2_clf_dir"]),
            "--stage2-patch-dir",
            str(artifacts["s2_patch_dir"]),
            "--output",
            str(out_parquet),
            "--cpu",
        ],
    )
    assert res.exit_code == 0, res.output
    preds = pd.read_parquet(out_parquet)
    assert len(preds) == 1
    assert bool(preds.iloc[0]["act0_failed"]) is True
    assert bool(preds.iloc[0]["sent_to_stage2"]) is True
    assert preds.iloc[0]["final_prediction"] in {ft.value for ft in FAILURE_SUBTYPES}
    assert "failure_type" not in preds.columns


def test_cli_errors_exit_nonzero(
    tmp_path: Path,
    synthetic_prepared_df: pd.DataFrame,
    tiny_roberta_dir: Path,
    tiny_t5_dir: Path,
) -> None:
    """Missing input files, invalid --split, invalid --strategy, and bad output ext fail loudly."""
    missing = tmp_path / "does_not_exist.parquet"
    out_file = tmp_path / "out.parquet"

    # 1. prepare missing input
    r_prep = runner.invoke(app, ["prepare", "--input", str(missing), "--output", str(out_file)])
    assert r_prep.exit_code != 0

    # 2. split missing input
    r_split_missing = runner.invoke(
        app, ["split", "--input", str(missing), "--output-dir", str(tmp_path / "s")]
    )
    assert r_split_missing.exit_code != 0

    # 3. split invalid strategy
    valid_pq = tmp_path / "valid.parquet"
    synthetic_prepared_df.to_parquet(valid_pq, index=False)
    r_split_bad = runner.invoke(
        app,
        [
            "split",
            "--input",
            str(valid_pq),
            "--output-dir",
            str(tmp_path / "s_bad"),
            "--strategy",
            "random_invalid",
        ],
    )
    assert r_split_bad.exit_code != 0

    # 4. evaluate invalid --split name
    r_eval_bad_split = runner.invoke(
        app,
        [
            "evaluate",
            "--splits-dir",
            str(tmp_path / "s"),
            "--stage1-dir",
            str(tiny_roberta_dir),
            "--stage2-clf-dir",
            str(tiny_roberta_dir),
            "--stage2-patch-dir",
            str(tiny_t5_dir),
            "--output-dir",
            str(tmp_path / "eval_bad"),
            "--split",
            "train",
            "--cpu",
        ],
    )
    assert r_eval_bad_split.exit_code != 0

    # 5. predict missing input
    r_pred_missing = runner.invoke(
        app,
        [
            "predict",
            "--input",
            str(missing),
            "--stage1-dir",
            str(tiny_roberta_dir),
            "--stage2-clf-dir",
            str(tiny_roberta_dir),
            "--stage2-patch-dir",
            str(tiny_t5_dir),
            "--output",
            str(out_file),
            "--cpu",
        ],
    )
    assert r_pred_missing.exit_code != 0

    # 6. predict unsupported output extension
    r_pred_bad_ext = runner.invoke(
        app,
        [
            "predict",
            "--input",
            str(valid_pq),
            "--stage1-dir",
            str(tiny_roberta_dir),
            "--stage2-clf-dir",
            str(tiny_roberta_dir),
            "--stage2-patch-dir",
            str(tiny_t5_dir),
            "--output",
            str(tmp_path / "preds.txt"),
            "--cpu",
        ],
    )
    assert r_pred_bad_ext.exit_code != 0

    # 7. Missing config file
    r_bad_cfg = runner.invoke(
        app,
        [
            "prepare",
            "--input",
            str(valid_pq),
            "--output",
            str(out_file),
            "--config",
            str(tmp_path / "no_such_config.yaml"),
            "--skip-git",
        ],
    )
    assert r_bad_cfg.exit_code != 0

    # 8. Missing splits dir on train-* commands and missing checkpoint dir on evaluate
    missing_dir = tmp_path / "missing_dir"
    for cmd in ("train-s1", "train-s2-clf", "train-s2-patch"):
        r_train = runner.invoke(
            app,
            [
                cmd,
                "--splits-dir",
                str(missing_dir),
                "--output-dir",
                str(tmp_path / f"out_{cmd}"),
                "--cpu",
            ],
        )
        assert r_train.exit_code != 0

    r_eval_missing_ckpt = runner.invoke(
        app,
        [
            "evaluate",
            "--splits-dir",
            str(missing_dir),
            "--stage1-dir",
            str(missing_dir),
            "--stage2-clf-dir",
            str(tiny_roberta_dir),
            "--stage2-patch-dir",
            str(tiny_t5_dir),
            "--output-dir",
            str(tmp_path / "eval_missing"),
            "--cpu",
        ],
    )
    assert r_eval_missing_ckpt.exit_code != 0


def test_prepare_and_split_with_default_yaml_and_single_repo_fallback(
    tmp_path: Path, sample_json_pair: tuple[Path, Path]
) -> None:
    """Default YAML config loads cleanly and single-repo split requires explicit fallback flag."""
    jsonl_path, _ = sample_json_pair
    prepared_pq = tmp_path / "sample.parquet"
    splits_dir = tmp_path / "sample_splits"

    r_prep = runner.invoke(
        app,
        [
            "prepare",
            "--input",
            str(jsonl_path),
            "--output",
            str(prepared_pq),
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--skip-git",
        ],
    )
    assert r_prep.exit_code == 0, r_prep.output

    # Single-repo dataset fails without --allow-single-repo-fallback
    r_split_fail = runner.invoke(
        app,
        [
            "split",
            "--input",
            str(prepared_pq),
            "--output-dir",
            str(splits_dir),
            "--config",
            str(DEFAULT_CONFIG_PATH),
        ],
    )
    assert r_split_fail.exit_code != 0

    # Succeeds when --allow-single-repo-fallback is explicitly passed
    r_split_ok = runner.invoke(
        app,
        [
            "split",
            "--input",
            str(prepared_pq),
            "--output-dir",
            str(splits_dir),
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--allow-single-repo-fallback",
        ],
    )
    assert r_split_ok.exit_code == 0, r_split_ok.output
    meta = json.loads((splits_dir / "split_metadata.json").read_text(encoding="utf-8"))
    assert meta["fallback_used"] is True
    assert sum(meta["counts"].values()) == 20


def test_evaluate_excludes_pass_rows_with_incidental_patches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """evaluate excludes PASS rows (and aliases) with incidental patches from Stage 2 patch eval."""
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    s1_dir = tmp_path / "s1"
    s2_clf_dir = tmp_path / "s2_clf"
    s2_patch_dir = tmp_path / "s2_patch"
    eval_dir = tmp_path / "eval_out"
    for d in (s1_dir, s2_clf_dir, s2_patch_dir):
        d.mkdir()

    diff_body = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-1\n+2\n"
    tagged_patch = f"[BUG_PATCH]\n{diff_body.strip()}"

    test_df = pd.DataFrame(
        [
            {
                "record_id": "pass-with-incidental-patch",
                "repository": "acme/repo",
                "language": "python",
                "previous_commit_hash": "1" * 40,
                "previous_commit_message": "clean commit",
                "incoming_diff": diff_body,
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "app.py",
                "act0_present": True,
                "act0_failed": False,
                "act0_return_code": 0,
                "act0_stdout": "ok",
                "act0_stderr": "",
                "act0_test_summary": "",
                "failure_type": "PASS",
                "target_tagged_patch": tagged_patch,
            },
            {
                "record_id": "alias-pass-with-incidental-patch",
                "repository": "acme/repo",
                "language": "python",
                "previous_commit_hash": "2" * 40,
                "previous_commit_message": "clean alias commit",
                "incoming_diff": diff_body,
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "app.py",
                "act0_present": True,
                "act0_failed": False,
                "act0_return_code": 0,
                "act0_stdout": "ok",
                "act0_stderr": "",
                "act0_test_summary": "",
                "failure_type": "normal_pass",
                "target_tagged_patch": tagged_patch,
            },
            {
                "record_id": "bug-with-patch",
                "repository": "acme/repo",
                "language": "python",
                "previous_commit_hash": "3" * 40,
                "previous_commit_message": "broken commit",
                "incoming_diff": diff_body,
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "app.py",
                "act0_present": True,
                "act0_failed": True,
                "act0_return_code": 1,
                "act0_stdout": "AssertionError",
                "act0_stderr": "",
                "act0_test_summary": "test_x FAILED",
                "failure_type": "TYPE_A",
                "target_tagged_patch": tagged_patch,
            },
            {
                "record_id": "bug-without-patch",
                "repository": "acme/repo",
                "language": "python",
                "previous_commit_hash": "4" * 40,
                "previous_commit_message": "flaky commit",
                "incoming_diff": diff_body,
                "files_changed": 1,
                "lines_added": 1,
                "lines_deleted": 1,
                "changed_paths": "app.py",
                "act0_present": True,
                "act0_failed": True,
                "act0_return_code": 1,
                "act0_stdout": "TimeoutError",
                "act0_stderr": "",
                "act0_test_summary": "test_y FAILED",
                "failure_type": "TYPE_D",
                "target_tagged_patch": "",
            },
        ]
    )
    for split_name in ("train", "val", "test"):
        test_df.to_parquet(splits_dir / f"{split_name}.parquet", index=False)
    (splits_dir / "split_metadata.json").write_text(json.dumps({"strategy": "repo"}))

    patch_calls: list[list[str]] = []

    def _fake_s1(df: pd.DataFrame, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        n = len(df)
        return {
            "probabilities": [0.1, 0.1, 0.9, 0.9][:n],
            "predictions": [0, 0, 1, 1][:n],
            "labels": ["NON-RISKY", "NON-RISKY", "RISKY", "RISKY"][:n],
            "threshold": 0.5,
        }

    def _fake_s2_clf(df: pd.DataFrame, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"predicted_subtypes": ["TYPE_A"] * len(df)}

    def _fake_s2_patch(df: pd.DataFrame, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        patch_calls.append(df["record_id"].tolist())
        return {
            "raw_patches": [tagged_patch] * len(df),
            "parsed_patches": [{c: "" for c in PATCH_COLUMNS} for _ in range(len(df))],
        }

    monkeypatch.setattr("ci_pipeline.cli.predict_stage1", _fake_s1)
    monkeypatch.setattr("ci_pipeline.cli.predict_stage2_clf", _fake_s2_clf)
    monkeypatch.setattr("ci_pipeline.cli.predict_stage2_patch", _fake_s2_patch)

    res = runner.invoke(
        app,
        [
            "evaluate",
            "--splits-dir",
            str(splits_dir),
            "--stage1-dir",
            str(s1_dir),
            "--stage2-clf-dir",
            str(s2_clf_dir),
            "--stage2-patch-dir",
            str(s2_patch_dir),
            "--output-dir",
            str(eval_dir),
            "--split",
            "test",
            "--cpu",
        ],
    )
    assert res.exit_code == 0, res.output

    # Second call to predict_stage2_patch is Step 3 (Stage 2 patch metric evaluation).
    assert len(patch_calls) == 2
    assert patch_calls[1] == ["bug-with-patch"]

    report = json.loads((eval_dir / "eval_report.json").read_text(encoding="utf-8"))
    assert report["stage2_patch"]["total_samples"] == 1
    assert report["stage2_patch"]["exact_match"] == pytest.approx(1.0)


def test_prepare_inference_dataframe_preserves_duplicates_nan_labels_and_strips_forbidden() -> None:
    """_prepare_inference_dataframe extracts act0 directly without deduping or failing on NaN."""
    cfg = PipelineConfig()
    raw_df = pd.DataFrame(
        [
            {
                "record_id": "dup-0",
                "repository": "acme/svc",
                "previous_commit_hash": "a" * 40,
                "previous_commit_message": "first copy",
                "failure_type": float("nan"),
                "bug_patch": "SECRET_PATCH_0",
                "commit_hash": "f" * 40,
                "actions_runs[1]": "FUTURE_LEAK_COL",
                "actions_runs": [
                    [{"failed": True, "return_code": 1, "stdout": "ROW0_FAIL", "stderr": ""}],
                    [{"failed": False, "return_code": 0, "stdout": "FUTURE_ORACLE_0"}],
                ],
            },
            {
                "record_id": "mid-1",
                "repository": "acme/other",
                "previous_commit_hash": "b" * 40,
                "previous_commit_message": "middle row",
                "failure_type": None,
                "bug_patch": "",
                "commit_hash": "e" * 40,
                "actions_runs[1]": "FUTURE_LEAK_COL",
                "actions_runs": [
                    [{"failed": False, "return_code": 0, "stdout": "ROW1_OK", "stderr": ""}],
                ],
            },
            {
                "record_id": "dup-2",
                "repository": "acme/svc",
                "previous_commit_hash": "a" * 40,
                "previous_commit_message": "second copy of same repo+sha",
                "failure_type": "TYPE_A",
                "bug_patch": "SECRET_PATCH_2",
                "commit_hash": "f" * 40,
                "actions_runs[1]": "FUTURE_LEAK_COL",
                "actions_runs": None,
            },
        ]
    )

    prepared = _prepare_inference_dataframe(raw_df, cfg)
    assert len(prepared) == 3
    assert prepared["record_id"].tolist() == ["dup-0", "mid-1", "dup-2"]
    assert prepared["previous_commit_message"].tolist() == [
        "first copy",
        "middle row",
        "second copy of same repo+sha",
    ]
    assert prepared["act0_present"].tolist() == [True, True, False]
    assert prepared["act0_failed"].tolist() == [True, False, False]
    assert "ROW0_FAIL" in prepared.iloc[0]["act0_stdout"]
    assert "FUTURE_ORACLE_0" not in prepared.iloc[0]["act0_stdout"]
    assert "ROW1_OK" in prepared.iloc[1]["act0_stdout"]
    assert prepared.iloc[2]["act0_stdout"] == ""

    assert set(prepared.columns).isdisjoint(FORBIDDEN_INPUT_COLS)
    assert "actions_runs[1]" not in prepared.columns

    # When act0_present is already extracted, keep existing act0_* columns and still drop forbidden
    pre_extracted = pd.DataFrame(
        [
            {
                "record_id": "pre-0",
                "act0_present": True,
                "act0_failed": False,
                "act0_stdout": "KEEP_EXISTING",
                "actions_runs": [[{"failed": True, "return_code": 1, "stdout": "SHOULD_NOT_USE"}]],
                "failure_type": "TYPE_A",
            }
        ]
    )
    prepared_pre = _prepare_inference_dataframe(pre_extracted, cfg)
    assert len(prepared_pre) == 1
    assert bool(prepared_pre.iloc[0]["act0_failed"]) is False
    assert prepared_pre.iloc[0]["act0_stdout"] == "KEEP_EXISTING"
    assert set(prepared_pre.columns).isdisjoint(FORBIDDEN_INPUT_COLS)
