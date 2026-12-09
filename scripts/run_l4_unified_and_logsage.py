"""Unified Colab L4 (bf16) bs=1 Efficiency/Token Profiler + LogSage Stage 2 Ablations (E1-E3)."""

from __future__ import annotations

import gc
import json
import re
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy import sparse
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ci_pipeline.contracts import FormatConfig, is_risky_label  # noqa: E402
from ci_pipeline.data.formatter import (  # noqa: E402
    format_stage1_series,
    format_stage2_series,
    format_tagged_patches,
)
from ci_pipeline.data.logsage import (  # noqa: E402
    build_pass_log_templates,
    extract_logsage_ci_log,
    format_stage2_logsage_series,
)
from ci_pipeline.data.splitter import load_splits  # noqa: E402
from ci_pipeline.eval.metrics import (  # noqa: E402
    compute_patch_metrics,
    compute_stage2_clf_metrics,
)
from ci_pipeline.io.repo_context import (  # noqa: E402
    ensure_bare_clone,
    extract_candidate_paths,
    retrieve_prev_commit_context,
)
from ci_pipeline.models.baselines import (  # noqa: E402
    _StageFeaturizer,
    _extract_stage2_struct_features,
)
from ci_pipeline.models.stage2_clf import filter_bug_rows  # noqa: E402

SEED = 42
WARMUP = 5
DTYPE = torch.bfloat16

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
SUBTYPE_DEFS = (
    "Classify the CI failure into exactly ONE of:\n"
    "- TYPE_A: Semantic Logic Bug (deterministic test failure from source code bug).\n"
    "- TYPE_B: Dependency Breakage (build-time failure, 0 tests, dependency/manifest conflict).\n"
    "- TYPE_C: Pipeline Config Error (GitHub Actions .github/workflows/*.yml or runner error).\n"
    "- TYPE_D: Flaky / Infra Failure (non-deterministic test, timeout exit 124, or OOM 137).\n"
    "- TYPE_E: Pre-Existing Breakage (pre-existing base-branch test failure unrelated to incoming diff)."
)

_TYPE_RE = re.compile(r"\b(TYPE_[A-E])\b")
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stats_ms(times_s: list[float], in_toks: list[int] | None = None, max_len: int | None = None) -> dict[str, Any]:
    arr = np.asarray(times_s, dtype=np.float64) * 1000.0
    out: dict[str, Any] = {
        "n": int(len(arr)),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }
    if in_toks is not None:
        tarr = np.asarray(in_toks, dtype=np.float64)
        out["mean_in_tokens"] = float(tarr.mean())
        out["p50_in_tokens"] = float(np.median(tarr))
        out["total_in_tokens"] = int(tarr.sum())
        if max_len is not None:
            trunc = int(np.sum(tarr >= max_len))
            out["truncated_count"] = trunc
            out["truncation_rate"] = float(trunc / max(len(tarr), 1))
    return out


def _gen_stats(times_s: list[float], in_toks: list[int], out_toks: list[int]) -> dict[str, Any]:
    arr = np.asarray(times_s, dtype=np.float64)
    iarr = np.asarray(in_toks, dtype=np.float64)
    oarr = np.asarray(out_toks, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_s": float(arr.mean()),
        "p50_s": float(np.median(arr)),
        "p95_s": float(np.percentile(arr, 95)),
        "mean_in_tokens": float(iarr.mean()),
        "total_in_tokens": int(iarr.sum()),
        "mean_out_tokens": float(oarr.mean()),
        "total_out_tokens": int(oarr.sum()),
        "tokens_per_s": float(oarr.sum() / max(float(arr.sum()), 1e-9)),
    }


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _gt_patches(df: pd.DataFrame) -> list[str]:
    if "target_tagged_patch" in df.columns:
        return ["" if pd.isna(v) else str(v).strip() for v in df["target_tagged_patch"].tolist()]
    return [format_tagged_patches(r).strip() for r in df.to_dict(orient="records")]


def _expected_action(ft: str) -> str:
    if ft in ("TYPE_A", "TYPE_B", "TYPE_C"):
        return "PATCH"
    if ft == "TYPE_D":
        return "RERUN"
    return "ESCALATE_PREEXISTING"


# ---------------------------------------------------------------------------
# 1. Classical ML (Unified L4 VM CPU + E1 LogSage Log Compression)
# ---------------------------------------------------------------------------
def run_classical(splits: Any, pass_templates: frozenset[str]) -> dict[str, Any]:
    print("=== [1] Classical ML (bs=1 latency + E1 LogSage) ===", flush=True)
    fmt = FormatConfig()
    tr_bugs = filter_bug_rows(splits.train)
    te_bugs = filter_bug_rows(splits.test)

    f1 = _StageFeaturizer(stage=1, format_cfg=fmt)
    x1_tr = f1.fit_transform(splits.train)
    y1_tr = np.asarray([is_risky_label(x) for x in splits.train["failure_type"].tolist()])
    f2 = _StageFeaturizer(stage=2, format_cfg=fmt)
    x2_tr = f2.fit_transform(tr_bugs)
    y2_tr = tr_bugs["failure_type"].astype(str).to_numpy()

    out: dict[str, Any] = {}
    for name, c1, c2 in (
        (
            "classical_logreg",
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED),
            LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED),
        ),
        (
            "classical_rf",
            RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=SEED, n_jobs=1),
            RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=SEED, n_jobs=1),
        ),
    ):
        c1.fit(x1_tr, y1_tr)
        c2.fit(x2_tr, y2_tr)
        for i in range(WARMUP):
            c1.predict_proba(f1.transform(splits.test.iloc[[i]]))
            c2.predict(f2.transform(te_bugs.iloc[[i % len(te_bugs)]]))
        t_s1, t_s2 = [], []
        for i in range(len(splits.test)):
            t0 = time.perf_counter()
            c1.predict_proba(f1.transform(splits.test.iloc[[i]]))
            t_s1.append(time.perf_counter() - t0)
        for i in range(len(te_bugs)):
            t0 = time.perf_counter()
            c2.predict(f2.transform(te_bugs.iloc[[i]]))
            t_s2.append(time.perf_counter() - t0)
        out[name] = {"stage1": _stats_ms(t_s1), "stage2_clf": _stats_ms(t_s2)}
        print(f"  {name}: S1 p50={out[name]['stage1']['p50_ms']:.2f}ms | S2 p50={out[name]['stage2_clf']['p50_ms']:.2f}ms", flush=True)

    # E1: TF-IDF + Struct LogReg using LogSage-compressed Stage 2 logs
    tr_ls_texts = format_stage2_logsage_series(tr_bugs, pass_templates, QWEN_FMT_CFG)
    te_ls_texts = format_stage2_logsage_series(te_bugs, pass_templates, QWEN_FMT_CFG)
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    sc = StandardScaler()
    x_tr_ls = sparse.hstack([
        vec.fit_transform(tr_ls_texts),
        ohe.fit_transform(tr_bugs["language"].fillna("unknown").astype(str).to_numpy().reshape(-1, 1)),
        sparse.csr_matrix(sc.fit_transform(_extract_stage2_struct_features(tr_bugs))),
    ], format="csr")
    x_te_ls = sparse.hstack([
        vec.transform(te_ls_texts),
        ohe.transform(te_bugs["language"].fillna("unknown").astype(str).to_numpy().reshape(-1, 1)),
        sparse.csr_matrix(sc.transform(_extract_stage2_struct_features(te_bugs))),
    ], format="csr")
    clf_ls = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf_ls.fit(x_tr_ls, y2_tr)
    preds_ls = [str(p) for p in clf_ls.predict(x_te_ls).tolist()]
    m_ls = compute_stage2_clf_metrics(te_bugs["failure_type"].astype(str).tolist(), preds_ls)
    out["e1_classical_logreg_logsage"] = {"stage2_clf": m_ls}
    print(f"  [E1 LogSage | LogReg] S2 Mac-F1={m_ls['macro_f1']:.4f} Acc={m_ls['accuracy']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. CodeBERT & CodeT5-small (Unified L4 bf16, bs=1)
# ---------------------------------------------------------------------------
def run_codebert_codet5(splits: Any) -> dict[str, Any]:
    print("=== [2] CodeBERT (125M) & CodeT5-small (60M) on L4 (bf16, bs=1) ===", flush=True)
    fmt = FormatConfig()
    te_bugs = filter_bug_rows(splits.test)
    s1_texts = format_stage1_series(splits.test, fmt)
    s2_texts = format_stage2_series(te_bugs, fmt)
    out: dict[str, Any] = {}

    # CodeBERT
    tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    s1_raw_lens = [len(tok.encode(t, truncation=False)) for t in s1_texts]
    s2_raw_lens = [len(tok.encode(t, truncation=False)) for t in s2_texts]
    m1 = AutoModelForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=2, torch_dtype=DTYPE).to("cuda").eval()
    m2 = AutoModelForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=5, torch_dtype=DTYPE).to("cuda").eval()
    with torch.no_grad():
        for i in range(WARMUP):
            _ = m1(**tok(s1_texts[i], truncation=True, max_length=512, return_tensors="pt").to("cuda"))
            _ = m2(**tok(s2_texts[i % len(s2_texts)], truncation=True, max_length=512, return_tensors="pt").to("cuda"))
        _sync()
        t_s1, t_s2, c1_toks, c2_toks = [], [], [], []
        for txt in s1_texts:
            _sync()
            t0 = time.perf_counter()
            enc = tok(txt, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            _ = m1(**enc)
            _sync()
            t_s1.append(time.perf_counter() - t0)
            c1_toks.append(int(enc["input_ids"].shape[1]))
        for txt in s2_texts:
            _sync()
            t0 = time.perf_counter()
            enc = tok(txt, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            _ = m2(**enc)
            _sync()
            t_s2.append(time.perf_counter() - t0)
            c2_toks.append(int(enc["input_ids"].shape[1]))

    s1_st = _stats_ms(t_s1, c1_toks)
    s1_st["truncation_rate"] = float(sum(1 for x in s1_raw_lens if x > 512) / len(s1_raw_lens))
    s2_st = _stats_ms(t_s2, c2_toks)
    s2_st["truncation_rate"] = float(sum(1 for x in s2_raw_lens if x > 512) / len(s2_raw_lens))
    out["codebert_base"] = {"stage1": s1_st, "stage2_clf": s2_st}
    print(f"  codebert_base: S1 p50={s1_st['p50_ms']:.2f}ms ({s1_st['mean_in_tokens']:.0f} tok, trunc={s1_st['truncation_rate']:.1%}) | S2 p50={s2_st['p50_ms']:.2f}ms ({s2_st['mean_in_tokens']:.0f} tok, trunc={s2_st['truncation_rate']:.1%})", flush=True)
    del m1, m2, tok
    _cleanup()

    # CodeT5-small
    tok5 = AutoTokenizer.from_pretrained("Salesforce/codet5-small")
    s2_raw5 = [len(tok5.encode(t, truncation=False)) for t in s2_texts]
    m5 = AutoModelForSeq2SeqLM.from_pretrained("Salesforce/codet5-small", torch_dtype=DTYPE).to("cuda").eval()
    with torch.no_grad():
        for i in range(3):
            enc = tok5(s2_texts[i], truncation=True, max_length=512, return_tensors="pt").to("cuda")
            _ = m5.generate(**enc, max_new_tokens=128, num_beams=2, do_sample=False)
        _sync()
        t_p, in_t5, out_t5 = [], [], []
        for txt in s2_texts:
            _sync()
            t0 = time.perf_counter()
            enc = tok5(txt, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            gen = m5.generate(**enc, max_new_tokens=256, num_beams=2, do_sample=False)
            _sync()
            t_p.append(time.perf_counter() - t0)
            in_t5.append(int(enc["input_ids"].shape[1]))
            out_t5.append(int(gen.shape[1]))
    st5 = _gen_stats(t_p, in_t5, out_t5)
    st5["truncation_rate"] = float(sum(1 for x in s2_raw5 if x > 512) / len(s2_raw5))
    out["codet5_small"] = {"stage2_patch": st5}
    print(f"  codet5_small: Patch p50={st5['p50_s']:.3f}s | tok/s={st5['tokens_per_s']:.1f} | in={st5['mean_in_tokens']:.0f} out={st5['mean_out_tokens']:.0f}", flush=True)
    del m5, tok5
    _cleanup()
    return out


# ---------------------------------------------------------------------------
# 3. Qwen3-Embedding-4B (Unified L4 bf16 bs=1 + E1 LogSage Stage 2a)
# ---------------------------------------------------------------------------
def run_qwen3_emb4b(splits: Any, pass_templates: frozenset[str]) -> dict[str, Any]:
    print("=== [3] Qwen/Qwen3-Embedding-4B on L4 (bf16, bs=1 + E1 LogSage) ===", flush=True)
    tr_bugs = filter_bug_rows(splits.train)
    te_bugs = filter_bug_rows(splits.test)

    s1_te = [S1_INSTRUCT + t for t in format_stage1_series(splits.test, QWEN_FMT_CFG)]
    s2_te = [S2_INSTRUCT + t for t in format_stage2_series(te_bugs, QWEN_FMT_CFG)]
    s2_tr_ls = [S2_INSTRUCT + t for t in format_stage2_logsage_series(tr_bugs, pass_templates, QWEN_FMT_CFG)]
    s2_te_ls = [S2_INSTRUCT + t for t in format_stage2_logsage_series(te_bugs, pass_templates, QWEN_FMT_CFG)]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B", padding_side="left")
    model = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-4B", torch_dtype=DTYPE, device_map="cuda").eval()
    dim = int(model.config.hidden_size)

    s1_raw_lens = [len(tok.encode(t, truncation=False)) for t in s1_te]
    s2_raw_lens = [len(tok.encode(t, truncation=False)) for t in s2_te]
    s2_ls_raw_lens = [len(tok.encode(t, truncation=False)) for t in s2_te_ls]

    def _embed_one(txt: str) -> tuple[np.ndarray, int]:
        enc = tok(txt, truncation=True, max_length=2048, return_tensors="pt").to("cuda")
        out_h = model(**enc).last_hidden_state[:, -1, :]
        vec = torch.nn.functional.normalize(out_h.float(), p=2, dim=-1).cpu().numpy()
        return vec, int(enc["input_ids"].shape[1])

    def _embed_batch(texts: list[str], bs: int = 8) -> np.ndarray:
        vecs = []
        for s in range(0, len(texts), bs):
            enc = tok(texts[s : s + bs], padding=True, truncation=True, max_length=2048, return_tensors="pt").to("cuda")
            out_h = model(**enc).last_hidden_state[:, -1, :]
            vecs.append(torch.nn.functional.normalize(out_h.float(), p=2, dim=-1).cpu().numpy())
        return np.vstack(vecs)

    rng = np.random.default_rng(SEED)
    lr1 = LogisticRegression(max_iter=200).fit(rng.normal(size=(40, dim)), np.array([0] * 20 + [1] * 20))
    lr2 = LogisticRegression(max_iter=200).fit(rng.normal(size=(25, dim)), np.array([0, 1, 2, 3, 4] * 5))
    rf1 = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=1).fit(rng.normal(size=(40, dim)), np.array([0] * 20 + [1] * 20))
    rf2 = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=1).fit(rng.normal(size=(25, dim)), np.array([0, 1, 2, 3, 4] * 5))

    with torch.no_grad():
        for i in range(WARMUP):
            _ = _embed_one(s1_te[i])
        _sync()

        t_s1_lr, t_s1_rf, in1 = [], [], []
        for txt in s1_te:
            _sync()
            t0 = time.perf_counter()
            v, nt = _embed_one(txt)
            _sync()
            te = time.perf_counter() - t0
            in1.append(nt)
            t1 = time.perf_counter()
            lr1.predict_proba(v)
            t_s1_lr.append(te + (time.perf_counter() - t1))
            t2 = time.perf_counter()
            rf1.predict_proba(v)
            t_s1_rf.append(te + (time.perf_counter() - t2))

        t_s2_lr, t_s2_rf, in2 = [], [], []
        for txt in s2_te:
            _sync()
            t0 = time.perf_counter()
            v, nt = _embed_one(txt)
            _sync()
            te = time.perf_counter() - t0
            in2.append(nt)
            t1 = time.perf_counter()
            lr2.predict(v)
            t_s2_lr.append(te + (time.perf_counter() - t1))
            t2 = time.perf_counter()
            rf2.predict(v)
            t_s2_rf.append(te + (time.perf_counter() - t2))

        # E1: LogSage Stage 2 embeddings (train + test bugs)
        x2_tr_ls = _embed_batch(s2_tr_ls)
        t_ls_s2, in2_ls, te_vecs_ls = [], [], []
        for txt in s2_te_ls:
            _sync()
            t0 = time.perf_counter()
            v, nt = _embed_one(txt)
            _sync()
            t_ls_s2.append(time.perf_counter() - t0)
            in2_ls.append(nt)
            te_vecs_ls.append(v)
        x2_te_ls = np.vstack(te_vecs_ls)

    y2_tr = tr_bugs["failure_type"].astype(str).to_numpy()
    y2_te = te_bugs["failure_type"].astype(str).tolist()
    e1_probes = {}
    for pname, clf in (
        ("logreg", LogisticRegression(C=4.0, class_weight="balanced", max_iter=1000, random_state=SEED)),
        ("rf", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)),
    ):
        clf.fit(x2_tr_ls, y2_tr)
        preds = [str(p) for p in clf.predict(x2_te_ls).tolist()]
        m = compute_stage2_clf_metrics(y2_te, preds)
        e1_probes[pname] = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "per_class": m["per_class"]}
        print(f"  [E1 LogSage | Qwen3-4B {pname}] S2 Mac-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f}", flush=True)

    s1_lr_st = _stats_ms(t_s1_lr, in1)
    s1_lr_st["truncation_rate"] = float(sum(1 for x in s1_raw_lens if x > 2048) / len(s1_raw_lens))
    s2_lr_st = _stats_ms(t_s2_lr, in2)
    s2_lr_st["truncation_rate"] = float(sum(1 for x in s2_raw_lens if x > 2048) / len(s2_raw_lens))
    s1_rf_st = _stats_ms(t_s1_rf, in1)
    s1_rf_st["truncation_rate"] = s1_lr_st["truncation_rate"]
    s2_rf_st = _stats_ms(t_s2_rf, in2)
    s2_rf_st["truncation_rate"] = s2_lr_st["truncation_rate"]
    s2_ls_st = _stats_ms(t_ls_s2, in2_ls)
    s2_ls_st["truncation_rate"] = float(sum(1 for x in s2_ls_raw_lens if x > 2048) / len(s2_ls_raw_lens))

    print(f"  qwen3_4b_logreg (L4 bf16): S1 p50={s1_lr_st['p50_ms']:.1f}ms | S2 p50={s2_lr_st['p50_ms']:.1f}ms | E1 LogSage S2 p50={s2_ls_st['p50_ms']:.1f}ms (trunc={s2_ls_st['truncation_rate']:.1%})", flush=True)
    del model, tok
    _cleanup()
    return {
        "qwen3_emb4b_logreg": {"stage1": s1_lr_st, "stage2_clf": s2_lr_st},
        "qwen3_emb4b_rf": {"stage1": s1_rf_st, "stage2_clf": s2_rf_st},
        "e1_qwen3_emb4b_logsage": {"stage2_efficiency": s2_ls_st, "probes": e1_probes},
    }


# ---------------------------------------------------------------------------
# 4. Qwen2.5-Coder-7B-Instruct (Unified L4 bf16 bs=1 + LogSage E1, E2, E3)
# ---------------------------------------------------------------------------
def run_qwen25_7b_and_logsage(splits: Any, pass_templates: frozenset[str]) -> dict[str, Any]:
    print("=== [4] Qwen/Qwen2.5-Coder-7B-Instruct on L4 (bf16, bs=1 + E1/E2/E3) ===", flush=True)
    te_bugs = filter_bug_rows(splits.test)
    s1_texts = format_stage1_series(splits.test, QWEN_FMT_CFG)
    s2_base_texts = format_stage2_series(te_bugs, QWEN_FMT_CFG)
    s2_ls_texts = format_stage2_logsage_series(te_bugs, pass_templates, QWEN_FMT_CFG)
    patch_refs = _gt_patches(te_bugs)
    bug_langs = te_bugs["language"].astype(str).tolist()
    bug_labels = te_bugs["failure_type"].astype(str).tolist()

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-Coder-7B-Instruct", torch_dtype=DTYPE, device_map="cuda"
    ).eval()
    yes_id = tok.encode("YES", add_special_tokens=False)[0]
    no_id = tok.encode("NO", add_special_tokens=False)[0]

    sys_s1 = "You are a CI risk screener. Answer strictly YES if the build will fail, else NO."
    sys_s2 = f"You are a CI failure root-cause classifier.\n{SUBTYPE_DEFS}\nRespond with ONLY the category token: TYPE_A, TYPE_B, TYPE_C, TYPE_D, or TYPE_E."
    sys_patch = (
        "You are an automated CI build repair assistant. Output ONLY a minimal fix in unified diff "
        "format prefixed by one of: [BUG_PATCH], [TEST_PATCH], [DEPENDENCY_PATCH], [WORKFLOW_PATCH], "
        "or [NON_CODE_PATCH]. Output valid unified diff lines (--- a/..., +++ b/..., @@ ... @@, -/+) "
        "with no prose or markdown fences."
    )
    sys_rca = (
        f"You are a CI Root Cause Analysis (RCA) engine.\n{SUBTYPE_DEFS}\n"
        "Respond with ONLY a valid JSON object:\n"
        '{"failure_type": "TYPE_A|TYPE_B|TYPE_C|TYPE_D|TYPE_E", '
        '"root_cause": "<1-sentence cause>", '
        '"suspect_files": ["<repo-relative file path>"], '
        '"action": "PATCH|RERUN|ESCALATE_PREEXISTING"}'
    )

    def _run_gen(sys_msg: str, user_msg: str, max_in: int, max_new: int) -> tuple[str, float, int, int]:
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        _sync()
        t0 = time.perf_counter()
        enc = tok(prompt, truncation=True, max_length=max_in, return_tensors="pt").to("cuda")
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        _sync()
        dt = time.perf_counter() - t0
        in_n = int(enc["input_ids"].shape[1])
        out_n = int(gen.shape[1] - in_n)
        text = tok.decode(gen[0, in_n:], skip_special_tokens=True).strip()
        return text, dt, in_n, out_n

    with torch.no_grad():
        # Warmup
        for i in range(3):
            p = tok.apply_chat_template([{"role": "system", "content": sys_s1}, {"role": "user", "content": s1_texts[i][:6000]}], tokenize=False, add_generation_prompt=True)
            _ = model(**tok(p, truncation=True, max_length=2048, return_tensors="pt").to("cuda"))
        _sync()

        # --- Part A: Baseline E0 bs=1 latency & token consumption ---
        t_s1, in_s1, raw_s1 = [], [], []
        for txt in s1_texts:
            p = tok.apply_chat_template([{"role": "system", "content": sys_s1}, {"role": "user", "content": txt[:6000] + "\n\nWill this CI build fail? Answer YES or NO:"}], tokenize=False, add_generation_prompt=True)
            raw_s1.append(len(tok.encode(p, truncation=False)))
            _sync()
            t0 = time.perf_counter()
            enc = tok(p, truncation=True, max_length=2048, return_tensors="pt").to("cuda")
            logits = model(**enc).logits[0, -1, :]
            _ = torch.softmax(torch.stack([logits[yes_id].float(), logits[no_id].float()]), dim=0)
            _sync()
            t_s1.append(time.perf_counter() - t0)
            in_s1.append(int(enc["input_ids"].shape[1]))

        t_s2a, in_s2a = [], []
        for txt in s2_base_texts:
            _, dt, in_n, _ = _run_gen(sys_s2, txt[:5000] + "\n\nFailure category:", max_in=3584, max_new=12)
            t_s2a.append(dt)
            in_s2a.append(in_n)

        t_s2b, in_s2b, out_s2b = [], [], []
        for txt in s2_base_texts:
            _, dt, in_n, out_n = _run_gen(sys_patch, txt[:4500] + "\n\nGenerate the tagged fix patch:", max_in=3072, max_new=384)
            t_s2b.append(dt)
            in_s2b.append(in_n)
            out_s2b.append(out_n)

        e0_s1_st = _stats_ms(t_s1, in_s1)
        e0_s1_st["truncation_rate"] = float(sum(1 for x in raw_s1 if x > 2048) / len(raw_s1))
        e0_s2a_st = _stats_ms(t_s2a, in_s2a)
        e0_s2b_st = _gen_stats(t_s2b, in_s2b, out_s2b)
        print(f"  [E0 Qwen2.5-7B L4 bf16] S1 p50={e0_s1_st['p50_ms']:.1f}ms ({e0_s1_st['mean_in_tokens']:.0f} tok) | S2a p50={e0_s2a_st['p50_ms']:.1f}ms | S2b p50={e0_s2b_st['p50_s']:.2f}s ({e0_s2b_st['tokens_per_s']:.1f} tok/s, out={e0_s2b_st['mean_out_tokens']:.0f})", flush=True)

        # --- Part B / E1: LogSage Compressed Logs -> Qwen2.5-7B (S2a + S2b) ---
        e1_preds_s2a, e1_t_s2a, e1_in_s2a = [], [], []
        e1_patches, e1_t_s2b, e1_in_s2b, e1_out_s2b = [], [], [], []
        for txt in s2_ls_texts:
            out_c, dt_c, in_c, _ = _run_gen(sys_s2, txt[:5000] + "\n\nFailure category:", max_in=3584, max_new=12)
            m = _TYPE_RE.search(out_c.upper())
            e1_preds_s2a.append(m.group(1) if m else "TYPE_E")
            e1_t_s2a.append(dt_c)
            e1_in_s2a.append(in_c)

            out_p, dt_p, in_p, out_n = _run_gen(sys_patch, txt[:4500] + "\n\nGenerate the tagged fix patch:", max_in=3072, max_new=384)
            e1_patches.append(_strip_fences(out_p))
            e1_t_s2b.append(dt_p)
            e1_in_s2b.append(in_p)
            e1_out_s2b.append(out_n)

        e1_clf_m = compute_stage2_clf_metrics(bug_labels, e1_preds_s2a)
        e1_patch_m = compute_patch_metrics(patch_refs, e1_patches, languages=bug_langs)
        print(f"  [E1 LogSage | Qwen2.5-7B] S2 Mac-F1={e1_clf_m['macro_f1']:.4f} Acc={e1_clf_m['accuracy']:.4f} | Patch CB={e1_patch_m['mean_codebleu']:.4f} VD={e1_patch_m['valid_diff_rate']:.2%}", flush=True)

        # --- Part B / E2: LogSage + Structured JSON RCA ---
        e2_rca_objs, e2_preds_s2a, e2_actions, e2_t, e2_in, e2_out = [], [], [], [], [], []
        for txt in s2_ls_texts:
            raw_json, dt, in_n, out_n = _run_gen(sys_rca, txt[:5000] + "\n\nProduce the RCA JSON:", max_in=3584, max_new=192)
            parsed: dict[str, Any] = {}
            jm = _JSON_RE.search(raw_json)
            if jm:
                try:
                    parsed = json.loads(jm.group(0))
                except Exception:
                    parsed = {}
            ft_raw = str(parsed.get("failure_type", "")).upper()
            fm = _TYPE_RE.search(ft_raw) or _TYPE_RE.search(raw_json.upper())
            pred_ft = fm.group(1) if fm else "TYPE_E"
            pred_act = str(parsed.get("action", _expected_action(pred_ft))).upper()
            suspect = parsed.get("suspect_files") if isinstance(parsed.get("suspect_files"), list) else []
            e2_rca_objs.append({"failure_type": pred_ft, "root_cause": str(parsed.get("root_cause", "")), "suspect_files": [str(x) for x in suspect], "action": pred_act})
            e2_preds_s2a.append(pred_ft)
            e2_actions.append(pred_act)
            e2_t.append(dt)
            e2_in.append(in_n)
            e2_out.append(out_n)

        e2_clf_m = compute_stage2_clf_metrics(bug_labels, e2_preds_s2a)
        action_acc = sum(1 for gt, pa in zip(bug_labels, e2_actions, strict=True) if pa == _expected_action(gt)) / len(bug_labels)
        print(f"  [E2 LogSage+RCA | Qwen2.5-7B] S2 Mac-F1={e2_clf_m['macro_f1']:.4f} Acc={e2_clf_m['accuracy']:.4f} | ActionAcc={action_acc:.4f}", flush=True)

        # --- Part B / E3: E2 + Read-Only prev_commit Codebase Retrieval ---
        print("  Cloning 5 public test repos strictly at prev_commit (T1) for E3...", flush=True)
        cache_dir = ROOT / "repo_cache"
        repo_dirs: dict[str, Path | None] = {}
        for row in te_bugs.to_dict(orient="records"):
            repo = str(row["repository"])
            url = str(row.get("clone_url") or f"https://github.com/{repo}.git")
            if repo not in repo_dirs:
                repo_dirs[repo] = ensure_bare_clone(url, cache_dir, repo)
        print(f"  Cloned repos: {sum(1 for v in repo_dirs.values() if v is not None)}/{len(repo_dirs)}", flush=True)

        e3_patches, e3_t, e3_in, e3_out, e3_ctx_hits = [], [], [], [], 0
        for row, ls_txt, rca in zip(te_bugs.to_dict(orient="records"), s2_ls_texts, e2_rca_objs, strict=True):
            ci_log_ls = extract_logsage_ci_log(row, pass_templates=pass_templates, max_chars=2400)
            cands = extract_candidate_paths(str(row.get("changed_paths") or ""), ci_log_ls, rca["suspect_files"])
            code_ctx = retrieve_prev_commit_context(
                repo_dirs.get(str(row["repository"])),
                str(row["previous_commit_hash"]),
                cands,
                predicted_type=rca["failure_type"],
                max_total_chars=4500,
                max_per_file_chars=1800,
            )
            if code_ctx:
                e3_ctx_hits += 1
            user_prompt = (
                f"RCA Diagnosis: {json.dumps(rca)}\n\n"
                f"{code_ctx}\n\n"
                f"CI Failure Context:\n{ls_txt[:3000]}\n\n"
                "Generate the tagged fix patch:"
            )
            out_p, dt, in_n, out_n = _run_gen(sys_patch, user_prompt, max_in=4096, max_new=384)
            e3_patches.append(_strip_fences(out_p))
            e3_t.append(dt)
            e3_in.append(in_n)
            e3_out.append(out_n)

        e3_patch_all = compute_patch_metrics(patch_refs, e3_patches, languages=bug_langs)
        act_idx = [i for i, ft in enumerate(bug_labels) if ft in ("TYPE_A", "TYPE_B", "TYPE_C")]
        pre_idx = [i for i, ft in enumerate(bug_labels) if ft == "TYPE_E"]
        e3_patch_act = compute_patch_metrics(
            [patch_refs[i] for i in act_idx], [e3_patches[i] for i in act_idx], languages=[bug_langs[i] for i in act_idx]
        )
        e3_patch_pre = compute_patch_metrics(
            [patch_refs[i] for i in pre_idx], [e3_patches[i] for i in pre_idx], languages=[bug_langs[i] for i in pre_idx]
        )
        print(
            f"  [E3 LogSage+RCA+RepoCtx | Qwen2.5-7B] ctx_hits={e3_ctx_hits}/29 | "
            f"ALL CB={e3_patch_all['mean_codebleu']:.4f} VD={e3_patch_all['valid_diff_rate']:.2%} | "
            f"Actionable(A/B/C,n=3) CB={e3_patch_act['mean_codebleu']:.4f} | TYPE_E(n=25) CB={e3_patch_pre['mean_codebleu']:.4f}",
            flush=True,
        )

    del model, tok
    _cleanup()
    return {
        "qwen25_7b_e0_efficiency": {"stage1": e0_s1_st, "stage2_clf": e0_s2a_st, "stage2_patch": e0_s2b_st},
        "e1_qwen25_7b_logsage": {
            "stage2_clf": {"macro_f1": e1_clf_m["macro_f1"], "accuracy": e1_clf_m["accuracy"]},
            "stage2_patch": e1_patch_m,
            "efficiency_s2a": _stats_ms(e1_t_s2a, e1_in_s2a),
            "efficiency_s2b": _gen_stats(e1_t_s2b, e1_in_s2b, e1_out_s2b),
        },
        "e2_qwen25_7b_rca": {
            "stage2_clf": {"macro_f1": e2_clf_m["macro_f1"], "accuracy": e2_clf_m["accuracy"]},
            "action_accuracy": action_acc,
            "efficiency_rca": _gen_stats(e2_t, e2_in, e2_out),
            "rca_outputs": e2_rca_objs,
        },
        "e3_qwen25_7b_repo_ctx": {
            "context_hits": e3_ctx_hits,
            "stage2_patch_all": e3_patch_all,
            "stage2_patch_actionable_abc": e3_patch_act,
            "stage2_patch_type_e": e3_patch_pre,
            "efficiency_s2b": _gen_stats(e3_t, e3_in, e3_out),
            "predictions": [
                {"failure_type": ft, "language": lg, "reference": r, "prediction": p}
                for ft, lg, r, p in zip(bug_labels, bug_langs, patch_refs, e3_patches, strict=True)
            ],
        },
    }


def main() -> None:
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Hardware: {hw} | dtype={DTYPE}", flush=True)
    splits = load_splits(ROOT / "data/splits_repo")
    pass_templates = build_pass_log_templates(splits.train, min_doc_freq=3)
    print(f"Mined {len(pass_templates)} train-only PASS log templates", flush=True)

    results: dict[str, Any] = {
        "hardware": hw,
        "dtype": str(DTYPE),
        "split": "splits_repo (test=118, bugs=29)",
        "batch_size": 1,
        "train_pass_templates_count": len(pass_templates),
        "runs": {},
        "status": {},
    }

    for name, fn in (
        ("classical", lambda: run_classical(splits, pass_templates)),
        ("codebert_codet5", lambda: run_codebert_codet5(splits)),
        ("qwen3_emb4b", lambda: run_qwen3_emb4b(splits, pass_templates)),
        ("qwen25_7b_logsage", lambda: run_qwen25_7b_and_logsage(splits, pass_templates)),
    ):
        try:
            results["runs"].update(fn())
            results["status"][name] = "ok"
        except Exception as exc:
            results["status"][name] = f"error: {type(exc).__name__}: {exc}"
            traceback.print_exc()
            _cleanup()

    out_json = ROOT / "l4_unified_logsage_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE! Status: {results['status']} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
