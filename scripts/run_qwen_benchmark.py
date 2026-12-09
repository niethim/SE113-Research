"""Pretrained Qwen benchmark suite for Colab L4 (24 GB VRAM, bf16).

Evaluates on the exact same leak-free splits (splits_repo & splits_time) and metrics:
  1. Qwen/Qwen3-Embedding-4B (frozen, 2048-token last-token pooling) -> LogReg / RF / MLP probes
  2. Qwen/Qwen2.5-Coder-7B-Instruct (zero-shot & few-shot):
     - Stage 1: Binary screening via YES/NO next-token log-probs + val threshold calibration
     - Stage 2a: 5-class failure subtyping (TYPE_A..TYPE_E)
     - Stage 2b: Tagged unified-diff patch generation ([BUG_PATCH]..[NON_CODE_PATCH])
"""

from __future__ import annotations

import gc
import json
import re
import sys
import tarfile
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ci_pipeline.contracts import (  # noqa: E402
    FAILURE_SUBTYPES,
    FailureType,
    FormatConfig,
    is_risky_label,
    normalize_failure_type,
)
from ci_pipeline.data.formatter import (  # noqa: E402
    format_stage1_series,
    format_stage2_series,
    format_tagged_patches,
)
from ci_pipeline.data.splitter import load_splits  # noqa: E402
from ci_pipeline.eval.metrics import (  # noqa: E402
    calibrate_stage1_threshold,
    compute_patch_metrics,
    compute_stage1_metrics,
    compute_stage2_clf_metrics,
    export_eval_reports,
    route_two_stage_predictions,
)
from ci_pipeline.models.stage2_clf import filter_bug_rows  # noqa: E402

SEED = 42
EMB_MODEL_ID = "Qwen/Qwen3-Embedding-4B"
LLM_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"

QWEN_FMT_CFG = FormatConfig(
    max_msg_chars=512,
    max_ci_log_chars=2400,
    max_diff_chars_stage1=10000,
    max_diff_chars_stage2=8000,
    max_paths=32,
)

S1_INSTRUCT = (
    "Instruct: Represent this software commit diff and metadata to predict whether "
    "its CI build will fail.\nQuery: "
)
S2_INSTRUCT = (
    "Instruct: Represent this failing CI build log and commit diff to classify the CI "
    "failure root cause (semantic bug, dependency conflict, pipeline config, flaky/infra, "
    "or pre-existing).\nQuery: "
)

SUBTYPE_DEFINITIONS = """Classify the CI failure into exactly ONE of these 5 categories:
- TYPE_A: Semantic Logic Bug (deterministic test failure caused by a source code bug in the commit).
- TYPE_B: Dependency & External Breakage (build-time failure with 0 executed tests caused by dependency resolution/version conflicts or manifest files like pom.xml, Cargo.toml, package.json, requirements.txt).
- TYPE_C: Pipeline & CI Configuration Error (workflow execution crash caused by misconfigured .github/workflows/*.yml, invalid CI commands, or runner setup).
- TYPE_D: Flaky Test / Infrastructure Failure (non-deterministic test failure, timeout exit code 124, or OOM kill exit code 137).
- TYPE_E: Pre-Existing / Concurrent Breakage (test failures already present on the base branch, unrelated to the incoming commit's changes)."""

_TYPE_RE = re.compile(r"\b(TYPE_[A-E])\b")


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _extract_gt_patches(df: pd.DataFrame) -> list[str]:
    if "target_tagged_patch" in df.columns:
        return [
            "" if pd.isna(v) else str(v).strip()
            for v in df["target_tagged_patch"].tolist()
        ]
    return [format_tagged_patches(row).strip() for row in df.to_dict(orient="records")]


def _assemble_report(
    *,
    model_name: str,
    test_df: pd.DataFrame,
    s1_probs: list[float],
    threshold: float,
    s2_bug_preds: list[str],
    s2_all_preds: list[str],
    patch_refs: list[str] | None = None,
    patch_preds: list[str] | None = None,
    patch_langs: list[str] | None = None,
) -> dict[str, Any]:
    y1_true = [is_risky_label(x) for x in test_df["failure_type"].tolist()]
    stage1_metrics = compute_stage1_metrics(y1_true, s1_probs, threshold=threshold)

    test_bugs = filter_bug_rows(test_df)
    stage2_clf_metrics = compute_stage2_clf_metrics(
        test_bugs["failure_type"].astype(str).tolist(),
        s2_bug_preds,
    )

    act0_failed = [bool(v) for v in test_df["act0_failed"].tolist()]
    routed_records = route_two_stage_predictions(
        stage1_probs=s1_probs,
        threshold=threshold,
        act0_failed=act0_failed,
        stage2_subtypes=s2_all_preds,
        stage2_patches=[""] * len(test_df),
    )

    n_total = len(test_df)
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

    y_true_all = [normalize_failure_type(v).value for v in test_df["failure_type"].tolist()]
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
        "model": model_name,
        "split": "test",
        "seed": SEED,
        "timestamp": datetime.now(UTC).isoformat(),
        "stage1": stage1_metrics,
        "stage2_clf": stage2_clf_metrics,
        "routing": routing_summary,
        "end_to_end": end_to_end,
    }
    if patch_refs is not None and patch_preds is not None:
        report["stage2_patch"] = compute_patch_metrics(
            patch_refs,
            patch_preds,
            languages=patch_langs,
        )
    return report


# ---------------------------------------------------------------------------
# Part A: Qwen/Qwen3-Embedding-4B (Frozen Long-Context Embeddings + Probes)
# ---------------------------------------------------------------------------
def _embed_texts_qwen3(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    prefix: str,
    max_length: int = 2048,
    batch_size: int = 8,
) -> np.ndarray:
    all_vecs: list[np.ndarray] = []
    prefixed = [prefix + t for t in texts]
    with torch.no_grad():
        for start in range(0, len(prefixed), batch_size):
            batch = prefixed[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(model.device)
            out = model(**enc)
            hidden = out.last_hidden_state
            # Left-padding: last token is at index -1; right-padding fallback handled safely
            if tokenizer.padding_side == "left":
                pooled = hidden[:, -1, :]
            else:
                seq_lens = enc["attention_mask"].sum(dim=1) - 1
                pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), seq_lens]
            pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
            all_vecs.append(pooled.cpu().numpy())
    return np.vstack(all_vecs) if all_vecs else np.zeros((0, 1), dtype=np.float32)


def run_qwen3_embedding_suite() -> None:
    print(f"\n================ Loading {EMB_MODEL_ID} ================", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(EMB_MODEL_ID, padding_side="left")
    model = AutoModel.from_pretrained(
        EMB_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print(f"Loaded {EMB_MODEL_ID} in {time.perf_counter() - t0:.1f}s", flush=True)

    try:
        for split_name in ("repo", "time"):
            splits = load_splits(ROOT / f"data/splits_{split_name}")
            tr_bugs = filter_bug_rows(splits.train)
            te_bugs = filter_bug_rows(splits.test)

            print(f"\n--- Embedding splits_{split_name} (max_length=2048) ---", flush=True)
            x1_tr = _embed_texts_qwen3(model, tokenizer, format_stage1_series(splits.train, QWEN_FMT_CFG), S1_INSTRUCT)
            x1_va = _embed_texts_qwen3(model, tokenizer, format_stage1_series(splits.val, QWEN_FMT_CFG), S1_INSTRUCT)
            x1_te = _embed_texts_qwen3(model, tokenizer, format_stage1_series(splits.test, QWEN_FMT_CFG), S1_INSTRUCT)

            x2_tr = _embed_texts_qwen3(model, tokenizer, format_stage2_series(tr_bugs, QWEN_FMT_CFG), S2_INSTRUCT)
            x2_te_all = _embed_texts_qwen3(model, tokenizer, format_stage2_series(splits.test, QWEN_FMT_CFG), S2_INSTRUCT)
            x2_te_bugs = _embed_texts_qwen3(model, tokenizer, format_stage2_series(te_bugs, QWEN_FMT_CFG), S2_INSTRUCT)

            y1_tr = np.asarray([is_risky_label(x) for x in splits.train["failure_type"].tolist()])
            y1_va = np.asarray([is_risky_label(x) for x in splits.val["failure_type"].tolist()])
            y2_tr = tr_bugs["failure_type"].astype(str).to_numpy()

            probes = {
                "logreg": (
                    LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED),
                    LogisticRegression(C=4.0, class_weight="balanced", max_iter=1000, random_state=SEED),
                ),
                "rf": (
                    RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                    RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                ),
                "mlp": (
                    MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, random_state=SEED),
                    MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, random_state=SEED),
                ),
            }

            for probe_name, (clf1, clf2) in probes.items():
                clf1.fit(x1_tr, y1_tr)
                va_probs = clf1.predict_proba(x1_va)[:, 1].tolist()
                cal = calibrate_stage1_threshold(y1_va.tolist(), va_probs, metric="f1")
                thresh = float(cal["threshold"])
                te_probs = clf1.predict_proba(x1_te)[:, 1].tolist()

                clf2.fit(x2_tr, y2_tr)
                s2_bug_preds = [str(p) for p in clf2.predict(x2_te_bugs).tolist()]
                s2_all_preds = [str(p) for p in clf2.predict(x2_te_all).tolist()]

                out_dir = ROOT / f"reports/eval_{split_name}_qwen3_emb4b_{probe_name}"
                rep = _assemble_report(
                    model_name=f"qwen3_emb4b_{probe_name}",
                    test_df=splits.test,
                    s1_probs=te_probs,
                    threshold=thresh,
                    s2_bug_preds=s2_bug_preds,
                    s2_all_preds=s2_all_preds,
                )
                export_eval_reports(rep, out_dir)
                s1, s2, e2e = rep["stage1"], rep["stage2_clf"], rep["end_to_end"]
                print(
                    f"[{split_name:4s} | qwen3_4b_{probe_name:6s}] "
                    f"S1 F1={s1['f1']:.4f} PR={s1['pr_auc']:.4f} ROC={s1['roc_auc']:.4f} | "
                    f"S2 MacF1={s2['macro_f1']:.4f} Acc={s2['accuracy']:.4f} | "
                    f"E2E Acc={e2e['accuracy']:.4f} MacF1={e2e['macro_f1']:.4f}",
                    flush=True,
                )
    finally:
        del model, tokenizer
        _cleanup_gpu()


# ---------------------------------------------------------------------------
# Part B: Qwen/Qwen2.5-Coder-7B-Instruct (Zero-Shot & Few-Shot)
# ---------------------------------------------------------------------------
def _score_stage1_llm(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    yes_id: int,
    no_id: int,
    max_length: int = 2048,
) -> list[float]:
    probs: list[float] = []
    sys_msg = (
        "You are a Continuous Integration (CI) risk screener. Given a commit's metadata "
        "and incoming diff BEFORE CI runs, answer strictly 'YES' if the CI build is likely "
        "to fail (bug, dependency breakage, workflow config error, flaky/infra, or pre-existing "
        "failure) or 'NO' if it is likely to pass."
    )
    with torch.no_grad():
        for text in texts:
            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": text[:6000] + "\n\nWill this CI build fail? Answer YES or NO:"},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            enc = tokenizer(
                prompt,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(model.device)
            logits = model(**enc).logits[0, -1, :]
            pair = torch.stack([logits[yes_id].float(), logits[no_id].float()])
            p_yes = float(torch.softmax(pair, dim=0)[0].item())
            probs.append(p_yes)
    return probs


def _build_fewshot_s2_examples(train_bugs: pd.DataFrame) -> list[dict[str, str]]:
    """Select up to 1 example per subtype strictly from train.parquet."""
    texts = format_stage2_series(train_bugs, QWEN_FMT_CFG)
    labels = train_bugs["failure_type"].astype(str).tolist()
    messages: list[dict[str, str]] = []
    seen: set[str] = set()
    for ft in FAILURE_SUBTYPES:
        for text, lbl in zip(texts, labels, strict=True):
            if lbl == ft.value and lbl not in seen:
                seen.add(lbl)
                messages.append({"role": "user", "content": text[:700] + "\n\nFailure category:"})
                messages.append({"role": "assistant", "content": lbl})
                break
    return messages


def _classify_stage2_llm(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    fewshot_msgs: list[dict[str, str]] | None = None,
    max_length: int = 3584,
) -> list[str]:
    preds: list[str] = []
    sys_msg = (
        f"You are a CI failure root-cause classifier.\n{SUBTYPE_DEFINITIONS}\n"
        "Respond with ONLY the category token: TYPE_A, TYPE_B, TYPE_C, TYPE_D, or TYPE_E."
    )
    with torch.no_grad():
        for text in texts:
            messages: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
            if fewshot_msgs:
                messages.extend(fewshot_msgs)
            messages.append({"role": "user", "content": text[:5000] + "\n\nFailure category:"})
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            enc = tokenizer(
                prompt,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            out_text = tokenizer.decode(
                gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
            ).strip()
            m = _TYPE_RE.search(out_text.upper())
            preds.append(m.group(1) if m else "TYPE_E")
    return preds


def _generate_patches_llm(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    fewshot_pair: tuple[str, str] | None = None,
    max_length: int = 3072,
    max_new_tokens: int = 384,
) -> list[str]:
    preds: list[str] = []
    sys_msg = (
        "You are an automated CI build repair assistant. Given a failing CI build log and "
        "the incoming commit diff, output ONLY a minimal fix in unified diff format prefixed "
        "by one of these section headers: [BUG_PATCH], [TEST_PATCH], [DEPENDENCY_PATCH], "
        "[WORKFLOW_PATCH], or [NON_CODE_PATCH]. Output valid unified diff lines "
        "(--- a/..., +++ b/..., @@ ... @@, -/+) with no prose or markdown fences."
    )
    with torch.no_grad():
        for text in texts:
            messages: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
            if fewshot_pair is not None:
                ex_in, ex_out = fewshot_pair
                messages.append({"role": "user", "content": ex_in[:1000] + "\n\nGenerate the tagged fix patch:"})
                messages.append({"role": "assistant", "content": ex_out[:800]})
            messages.append({"role": "user", "content": text[:4500] + "\n\nGenerate the tagged fix patch:"})
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            enc = tokenizer(
                prompt,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            out_text = tokenizer.decode(
                gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
            ).strip()
            # Strip accidental markdown code fences if emitted
            if out_text.startswith("```"):
                lines = out_text.splitlines()
                if lines and lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                out_text = "\n".join(lines).strip()
            preds.append(out_text)
    return preds


def run_qwen25_coder_suite() -> None:
    print(f"\n================ Loading {LLM_MODEL_ID} ================", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    yes_id = tokenizer.encode("YES", add_special_tokens=False)[0]
    no_id = tokenizer.encode("NO", add_special_tokens=False)[0]
    print(f"Loaded {LLM_MODEL_ID} in {time.perf_counter() - t0:.1f}s (yes={yes_id}, no={no_id})", flush=True)

    try:
        for split_name in ("repo", "time"):
            splits = load_splits(ROOT / f"data/splits_{split_name}")
            tr_bugs = filter_bug_rows(splits.train)
            te_bugs = filter_bug_rows(splits.test)

            print(f"\n--- Qwen2.5-Coder-7B on splits_{split_name} ---", flush=True)
            # Stage 1 (Zero-Shot log-probs, shared between zero-shot & few-shot Stage 2 reports)
            va_s1_texts = format_stage1_series(splits.val, QWEN_FMT_CFG)
            te_s1_texts = format_stage1_series(splits.test, QWEN_FMT_CFG)
            y1_va = [is_risky_label(x) for x in splits.val["failure_type"].tolist()]

            va_probs = _score_stage1_llm(model, tokenizer, va_s1_texts, yes_id, no_id)
            cal = calibrate_stage1_threshold(y1_va, va_probs, metric="f1")
            thresh = float(cal["threshold"])
            te_probs = _score_stage1_llm(model, tokenizer, te_s1_texts, yes_id, no_id)

            te_all_s2_texts = format_stage2_series(splits.test, QWEN_FMT_CFG)
            te_bug_s2_texts = format_stage2_series(te_bugs, QWEN_FMT_CFG)
            te_bug_patch_refs = _extract_gt_patches(te_bugs)

            # 1-shot patch example from train_bugs
            tr_bug_texts = format_stage2_series(tr_bugs, QWEN_FMT_CFG)
            tr_bug_patches = _extract_gt_patches(tr_bugs)
            patch_ex = next(
                ((t, p) for t, p in zip(tr_bug_texts, tr_bug_patches, strict=True) if p),
                None,
            )
            fewshot_s2_msgs = _build_fewshot_s2_examples(tr_bugs)

            for mode_name, fs_msgs, fs_patch in (
                ("zeroshot", None, None),
                ("fewshot", fewshot_s2_msgs, patch_ex),
            ):
                print(f"  Running {split_name} / {mode_name}...", flush=True)
                s2_bug_preds = _classify_stage2_llm(model, tokenizer, te_bug_s2_texts, fewshot_msgs=fs_msgs)
                s2_all_preds = _classify_stage2_llm(model, tokenizer, te_all_s2_texts, fewshot_msgs=fs_msgs)
                patch_preds = _generate_patches_llm(model, tokenizer, te_bug_s2_texts, fewshot_pair=fs_patch)

                out_dir = ROOT / f"reports/eval_{split_name}_qwen25_7b_{mode_name}"
                te_bug_langs = te_bugs["language"].astype(str).tolist()
                rep = _assemble_report(
                    model_name=f"qwen25_7b_{mode_name}",
                    test_df=splits.test,
                    s1_probs=te_probs,
                    threshold=thresh,
                    s2_bug_preds=s2_bug_preds,
                    s2_all_preds=s2_all_preds,
                    patch_refs=te_bug_patch_refs,
                    patch_preds=patch_preds,
                    patch_langs=te_bug_langs,
                )
                export_eval_reports(rep, out_dir)
                (out_dir / "patch_predictions.json").write_text(
                    json.dumps(
                        [
                            {"language": lg, "reference": ref, "prediction": pred}
                            for lg, ref, pred in zip(
                                te_bug_langs, te_bug_patch_refs, patch_preds, strict=True
                            )
                        ],
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                s1, s2, sp, e2e = rep["stage1"], rep["stage2_clf"], rep["stage2_patch"], rep["end_to_end"]
                print(
                    f"[{split_name:4s} | qwen25_7b_{mode_name:8s}] "
                    f"S1 F1={s1['f1']:.4f} PR={s1['pr_auc']:.4f} ROC={s1['roc_auc']:.4f} | "
                    f"S2 MacF1={s2['macro_f1']:.4f} Acc={s2['accuracy']:.4f} | "
                    f"Patch CodeBLEU={sp['mean_codebleu']:.4f} BLEU4={sp['mean_bleu4']:.4f} ValidDiff={sp['valid_diff_rate']:.2%} | "
                    f"E2E Acc={e2e['accuracy']:.4f} MacF1={e2e['macro_f1']:.4f}",
                    flush=True,
                )
    finally:
        del model, tokenizer
        _cleanup_gpu()


def main() -> None:
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    status: dict[str, str] = {}
    for name, fn in (
        ("qwen3_embedding_4b", run_qwen3_embedding_suite),
        ("qwen25_coder_7b", run_qwen25_coder_suite),
    ):
        try:
            fn()
            status[name] = "ok"
        except Exception as exc:
            status[name] = f"error: {type(exc).__name__}: {exc}"
            traceback.print_exc()

    # Package all generated Qwen reports into a single tarball for easy download
    tar_path = ROOT / "qwen_reports.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        reports_root = ROOT / "reports"
        if reports_root.exists():
            for p in sorted(reports_root.glob("eval_*qwen*")):
                tar.add(p, arcname=f"reports/{p.name}")
    (ROOT / "qwen_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE! Status: {status} | Archive: {tar_path}", flush=True)


if __name__ == "__main__":
    main()
