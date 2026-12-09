"""Non-functional benchmark profiler (bs=1 latency, token efficiency, VRAM footprint) on splits_repo."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
)
from ci_pipeline.data.splitter import load_splits  # noqa: E402
from ci_pipeline.models.baselines import _StageFeaturizer  # noqa: E402
from ci_pipeline.models.stage2_clf import filter_bug_rows  # noqa: E402

WARMUP = 5
SEED = 42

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
    "Classify the CI failure into exactly ONE of: TYPE_A (Semantic Bug), "
    "TYPE_B (Dependency), TYPE_C (Pipeline Config), TYPE_D (Flaky/Infra), "
    "TYPE_E (Pre-Existing). Respond with ONLY the category token."
)


def _gpu_dtype() -> torch.dtype:
    if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
        return torch.bfloat16
    return torch.float16


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024**3))


def _param_count(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _stats_ms(times_s: list[float]) -> dict[str, float]:
    arr = np.asarray(times_s, dtype=np.float64) * 1000.0
    return {
        "n": int(len(arr)),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "throughput_per_s": float(len(arr) / max(sum(times_s), 1e-9)),
    }


def _gen_stats(times_s: list[float], out_tokens: list[int]) -> dict[str, float]:
    arr = np.asarray(times_s, dtype=np.float64)
    toks = np.asarray(out_tokens, dtype=np.float64)
    total_s = float(arr.sum())
    total_toks = float(toks.sum())
    return {
        "n": int(len(arr)),
        "mean_s": float(arr.mean()),
        "p50_s": float(np.median(arr)),
        "p95_s": float(np.percentile(arr, 95)),
        "mean_out_tokens": float(toks.mean()),
        "p50_out_tokens": float(np.median(toks)),
        "tokens_per_s": float(total_toks / max(total_s, 1e-9)),
    }


def _token_stats(tokenizer: Any, texts: list[str], max_length: int) -> dict[str, float]:
    lengths = [len(tokenizer.encode(t, add_special_tokens=True, truncation=False)) for t in texts]
    arr = np.asarray(lengths, dtype=np.float64)
    trunc = int(np.sum(arr > max_length))
    return {
        "max_length": int(max_length),
        "mean_tokens": float(arr.mean()),
        "p50_tokens": float(np.median(arr)),
        "p95_tokens": float(np.percentile(arr, 95)),
        "truncated_count": trunc,
        "truncation_rate": float(trunc / max(len(arr), 1)),
    }


def profile_classical(splits: Any) -> dict[str, Any]:
    print("=== Profiling Classical ML (CPU, bs=1) ===", flush=True)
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
        t_fit0 = time.perf_counter()
        c1.fit(x1_tr, y1_tr)
        c2.fit(x2_tr, y2_tr)
        fit_s = time.perf_counter() - t_fit0

        for i in range(WARMUP):
            c1.predict_proba(f1.transform(splits.test.iloc[[i]]))
            c2.predict(f2.transform(te_bugs.iloc[[i % len(te_bugs)]]))

        t_s1: list[float] = []
        for i in range(len(splits.test)):
            row_df = splits.test.iloc[[i]]
            t0 = time.perf_counter()
            c1.predict_proba(f1.transform(row_df))
            t_s1.append(time.perf_counter() - t0)

        t_s2: list[float] = []
        for i in range(len(te_bugs)):
            row_df = te_bugs.iloc[[i]]
            t0 = time.perf_counter()
            c2.predict(f2.transform(row_df))
            t_s2.append(time.perf_counter() - t0)

        out[name] = {
            "device": "CPU",
            "peak_vram_gb": 0.0,
            "fit_time_s": float(fit_s),
            "stage1": _stats_ms(t_s1),
            "stage2_clf": _stats_ms(t_s2),
        }
        print(f"  {name}: S1 p50={out[name]['stage1']['p50_ms']:.2f}ms | S2 p50={out[name]['stage2_clf']['p50_ms']:.2f}ms | fit={fit_s:.2f}s", flush=True)
    return out


def profile_codebert_and_codet5(splits: Any, dtype: torch.dtype) -> dict[str, Any]:
    print(f"=== Profiling CodeBERT (125M) & CodeT5-small (60M) ({dtype}, bs=1) ===", flush=True)
    fmt = FormatConfig()
    te_bugs = filter_bug_rows(splits.test)
    s1_texts = format_stage1_series(splits.test, fmt)
    s2_texts = format_stage2_series(te_bugs, fmt)

    out: dict[str, Any] = {}

    # CodeBERT
    _cleanup()
    tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    s1_tok_stats = _token_stats(tok, s1_texts, max_length=512)
    s2_tok_stats = _token_stats(tok, s2_texts, max_length=512)

    m1 = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/codebert-base", num_labels=2, torch_dtype=dtype
    ).to("cuda").eval()
    m2 = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/codebert-base", num_labels=5, torch_dtype=dtype
    ).to("cuda").eval()
    total_params = _param_count(m1)

    with torch.no_grad():
        for i in range(WARMUP):
            enc = tok(s1_texts[i], truncation=True, max_length=512, return_tensors="pt").to("cuda")
            _ = m1(**enc)
            enc2 = tok(s2_texts[i % len(s2_texts)], truncation=True, max_length=512, return_tensors="pt").to("cuda")
            _ = m2(**enc2)
        _sync()

        t_s1: list[float] = []
        for txt in s1_texts:
            _sync()
            t0 = time.perf_counter()
            enc = tok(txt, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            _ = m1(**enc)
            _sync()
            t_s1.append(time.perf_counter() - t0)

        t_s2: list[float] = []
        for txt in s2_texts:
            _sync()
            t0 = time.perf_counter()
            enc = tok(txt, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            _ = m2(**enc)
            _sync()
            t_s2.append(time.perf_counter() - t0)

    peak_gb = _peak_vram_gb()
    out["codebert_base"] = {
        "device": f"CUDA ({dtype})",
        "total_params": total_params,
        "trainable_params_ft": total_params,
        "peak_vram_gb": peak_gb,
        "tokens_stage1": s1_tok_stats,
        "tokens_stage2": s2_tok_stats,
        "stage1": _stats_ms(t_s1),
        "stage2_clf": _stats_ms(t_s2),
    }
    print(
        f"  codebert_base: S1 p50={out['codebert_base']['stage1']['p50_ms']:.2f}ms | "
        f"S2 p50={out['codebert_base']['stage2_clf']['p50_ms']:.2f}ms | "
        f"VRAM={peak_gb:.2f}GB | trunc@512 S1={s1_tok_stats['truncation_rate']:.1%} S2={s2_tok_stats['truncation_rate']:.1%}",
        flush=True,
    )
    del m1, m2, tok
    _cleanup()

    # CodeT5-small
    tok5 = AutoTokenizer.from_pretrained("Salesforce/codet5-small")
    s2_tok5_stats = _token_stats(tok5, s2_texts, max_length=512)
    m5 = AutoModelForSeq2SeqLM.from_pretrained(
        "Salesforce/codet5-small", torch_dtype=dtype
    ).to("cuda").eval()
    t5_params = _param_count(m5)

    with torch.no_grad():
        for i in range(min(3, len(s2_texts))):
            enc = tok5(s2_texts[i], truncation=True, max_length=512, return_tensors="pt").to("cuda")
            _ = m5.generate(**enc, max_new_tokens=128, num_beams=2, do_sample=False)
        _sync()

        t_p: list[float] = []
        n_toks: list[int] = []
        for txt in s2_texts:
            _sync()
            t0 = time.perf_counter()
            enc = tok5(txt, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            gen = m5.generate(**enc, max_new_tokens=256, num_beams=2, do_sample=False)
            _sync()
            t_p.append(time.perf_counter() - t0)
            n_toks.append(int(gen.shape[1]))

    peak_t5_gb = _peak_vram_gb()
    out["codet5_small"] = {
        "device": f"CUDA ({dtype})",
        "total_params": t5_params,
        "trainable_params_ft": t5_params,
        "peak_vram_gb": peak_t5_gb,
        "tokens_stage2": s2_tok5_stats,
        "stage2_patch": _gen_stats(t_p, n_toks),
    }
    print(
        f"  codet5_small: Patch p50={out['codet5_small']['stage2_patch']['p50_s']:.3f}s | "
        f"tok/s={out['codet5_small']['stage2_patch']['tokens_per_s']:.1f} | "
        f"VRAM={peak_t5_gb:.2f}GB",
        flush=True,
    )
    del m5, tok5
    _cleanup()
    return out


def profile_qwen3_emb4b(splits: Any, dtype: torch.dtype) -> dict[str, Any]:
    print(f"=== Profiling Qwen/Qwen3-Embedding-4B ({dtype}, 2048 tok, bs=1) ===", flush=True)
    _cleanup()
    te_bugs = filter_bug_rows(splits.test)
    s1_texts = [S1_INSTRUCT + t for t in format_stage1_series(splits.test, QWEN_FMT_CFG)]
    s2_texts = [S2_INSTRUCT + t for t in format_stage2_series(te_bugs, QWEN_FMT_CFG)]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B", padding_side="left")
    s1_tok_stats = _token_stats(tok, s1_texts, max_length=2048)
    s2_tok_stats = _token_stats(tok, s2_texts, max_length=2048)

    model = AutoModel.from_pretrained(
        "Qwen/Qwen3-Embedding-4B", torch_dtype=dtype, device_map="auto"
    ).eval()
    total_params = _param_count(model)
    dim = int(model.config.hidden_size)
    first_dev = next(model.parameters()).device

    rng = np.random.default_rng(SEED)
    lr1 = LogisticRegression(max_iter=200).fit(rng.normal(size=(40, dim)), np.array([0] * 20 + [1] * 20))
    lr2 = LogisticRegression(max_iter=200).fit(rng.normal(size=(25, dim)), np.array([0, 1, 2, 3, 4] * 5))
    rf1 = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=1).fit(rng.normal(size=(40, dim)), np.array([0] * 20 + [1] * 20))
    rf2 = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=1).fit(rng.normal(size=(25, dim)), np.array([0, 1, 2, 3, 4] * 5))

    def _embed_one(txt: str) -> np.ndarray:
        enc = tok(txt, truncation=True, max_length=2048, return_tensors="pt").to(first_dev)
        out = model(**enc)
        vec = torch.nn.functional.normalize(out.last_hidden_state[:, -1, :].float(), p=2, dim=-1)
        return vec.cpu().numpy()

    with torch.no_grad():
        for i in range(WARMUP):
            _ = _embed_one(s1_texts[i])
        _sync()

        t_s1_lr: list[float] = []
        t_s1_rf: list[float] = []
        for txt in s1_texts:
            _sync()
            t0 = time.perf_counter()
            v = _embed_one(txt)
            _sync()
            t_emb = time.perf_counter() - t0
            t1 = time.perf_counter()
            lr1.predict_proba(v)
            t_s1_lr.append(t_emb + (time.perf_counter() - t1))
            t2 = time.perf_counter()
            rf1.predict_proba(v)
            t_s1_rf.append(t_emb + (time.perf_counter() - t2))

        t_s2_lr: list[float] = []
        t_s2_rf: list[float] = []
        for txt in s2_texts:
            _sync()
            t0 = time.perf_counter()
            v = _embed_one(txt)
            _sync()
            t_emb = time.perf_counter() - t0
            t1 = time.perf_counter()
            lr2.predict(v)
            t_s2_lr.append(t_emb + (time.perf_counter() - t1))
            t2 = time.perf_counter()
            rf2.predict(v)
            t_s2_rf.append(t_emb + (time.perf_counter() - t2))

    peak_gb = _peak_vram_gb()
    res = {
        "qwen3_emb4b_logreg": {
            "device": f"CUDA ({dtype})",
            "total_params": total_params,
            "trainable_params_probe": dim * 5 + 5,
            "peak_vram_gb": peak_gb,
            "tokens_stage1": s1_tok_stats,
            "tokens_stage2": s2_tok_stats,
            "stage1": _stats_ms(t_s1_lr),
            "stage2_clf": _stats_ms(t_s2_lr),
        },
        "qwen3_emb4b_rf": {
            "device": f"CUDA ({dtype})",
            "total_params": total_params,
            "trainable_params_probe": 0,
            "peak_vram_gb": peak_gb,
            "tokens_stage1": s1_tok_stats,
            "tokens_stage2": s2_tok_stats,
            "stage1": _stats_ms(t_s1_rf),
            "stage2_clf": _stats_ms(t_s2_rf),
        },
    }
    print(
        f"  qwen3_emb4b: S1 p50={res['qwen3_emb4b_logreg']['stage1']['p50_ms']:.1f}ms | "
        f"S2 p50={res['qwen3_emb4b_logreg']['stage2_clf']['p50_ms']:.1f}ms | "
        f"VRAM={peak_gb:.2f}GB | trunc@2048 S1={s1_tok_stats['truncation_rate']:.1%} S2={s2_tok_stats['truncation_rate']:.1%}",
        flush=True,
    )
    del model, tok
    _cleanup()
    return res


def profile_qwen25_7b(splits: Any, dtype: torch.dtype) -> dict[str, Any]:
    print(f"=== Profiling Qwen/Qwen2.5-Coder-7B-Instruct ({dtype}, bs=1) ===", flush=True)
    _cleanup()
    te_bugs = filter_bug_rows(splits.test)
    s1_texts = format_stage1_series(splits.test, QWEN_FMT_CFG)
    s2_texts = format_stage2_series(te_bugs, QWEN_FMT_CFG)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")
    s1_tok_stats = _token_stats(tok, [t[:6000] for t in s1_texts], max_length=2048)
    s2_tok_stats = _token_stats(tok, [t[:4500] for t in s2_texts], max_length=2048)

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        torch_dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    ).eval()
    total_params = _param_count(model)
    first_dev = next(model.parameters()).device
    yes_id = tok.encode("YES", add_special_tokens=False)[0]
    no_id = tok.encode("NO", add_special_tokens=False)[0]

    sys_s1 = "You are a CI risk screener. Answer strictly YES if the build will fail, else NO."
    sys_patch = (
        "You are an automated CI build repair assistant. Output ONLY a minimal fix in tagged "
        "unified diff format ([BUG_PATCH]/[WORKFLOW_PATCH]/[DEPENDENCY_PATCH]) with no prose."
    )

    with torch.no_grad():
        for i in range(3):
            p = tok.apply_chat_template(
                [{"role": "system", "content": sys_s1}, {"role": "user", "content": s1_texts[i][:6000]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tok(p, truncation=True, max_length=2048, return_tensors="pt").to(first_dev)
            _ = model(**enc)
        _sync()

        # Stage 1 (all 118 test rows)
        t_s1: list[float] = []
        for txt in s1_texts:
            p = tok.apply_chat_template(
                [{"role": "system", "content": sys_s1}, {"role": "user", "content": txt[:6000] + "\n\nWill this CI build fail? Answer YES or NO:"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            _sync()
            t0 = time.perf_counter()
            enc = tok(p, truncation=True, max_length=2048, return_tensors="pt").to(first_dev)
            logits = model(**enc).logits[0, -1, :]
            _ = torch.softmax(torch.stack([logits[yes_id].float(), logits[no_id].float()]), dim=0)
            _sync()
            t_s1.append(time.perf_counter() - t0)

        # Stage 2a (zero-shot, all 29 bug rows)
        t_s2a: list[float] = []
        for txt in s2_texts:
            p = tok.apply_chat_template(
                [{"role": "system", "content": SUBTYPE_DEFS}, {"role": "user", "content": txt[:4500] + "\n\nFailure category:"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            _sync()
            t0 = time.perf_counter()
            enc = tok(p, truncation=True, max_length=2048, return_tensors="pt").to(first_dev)
            _ = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
            _sync()
            t_s2a.append(time.perf_counter() - t0)

        # Stage 2b (zero-shot patch gen, all 29 bug rows)
        t_s2b: list[float] = []
        n_toks: list[int] = []
        for txt in s2_texts:
            p = tok.apply_chat_template(
                [{"role": "system", "content": sys_patch}, {"role": "user", "content": txt[:4500] + "\n\nGenerate the tagged fix patch:"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            _sync()
            t0 = time.perf_counter()
            enc = tok(p, truncation=True, max_length=2048, return_tensors="pt").to(first_dev)
            gen = model.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tok.eos_token_id)
            _sync()
            t_s2b.append(time.perf_counter() - t0)
            n_toks.append(int(gen.shape[1] - enc["input_ids"].shape[1]))

    peak_gb = _peak_vram_gb()
    res = {
        "qwen25_7b_zeroshot": {
            "device": f"CUDA ({dtype})",
            "total_params": total_params,
            "trainable_params": 0,
            "peak_vram_gb": peak_gb,
            "tokens_stage1": s1_tok_stats,
            "tokens_stage2": s2_tok_stats,
            "stage1": _stats_ms(t_s1),
            "stage2_clf": _stats_ms(t_s2a),
            "stage2_patch": _gen_stats(t_s2b, n_toks),
        }
    }
    print(
        f"  qwen25_7b: S1 p50={res['qwen25_7b_zeroshot']['stage1']['p50_ms']:.1f}ms | "
        f"S2a p50={res['qwen25_7b_zeroshot']['stage2_clf']['p50_ms']:.1f}ms | "
        f"S2b p50={res['qwen25_7b_zeroshot']['stage2_patch']['p50_s']:.2f}s "
        f"({res['qwen25_7b_zeroshot']['stage2_patch']['tokens_per_s']:.1f} tok/s) | VRAM={peak_gb:.2f}GB",
        flush=True,
    )
    del model, tok
    _cleanup()
    return res


def main() -> None:
    dtype = _gpu_dtype()
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_total_gb = (
        float(torch.cuda.get_device_properties(0).total_memory / (1024**3))
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"Hardware: {hw} ({vram_total_gb:.2f} GB VRAM), dtype={dtype}", flush=True)

    splits = load_splits(ROOT / "data/splits_repo")
    results: dict[str, Any] = {
        "hardware": hw,
        "vram_total_gb": vram_total_gb,
        "dtype": str(dtype),
        "split": "splits_repo (test=118, bugs=29)",
        "batch_size": 1,
        "warmup_iters": WARMUP,
        "models": {},
    }
    import traceback

    for name, fn in (
        ("classical", lambda: profile_classical(splits)),
        ("codebert_codet5", lambda: profile_codebert_and_codet5(splits, dtype=dtype)),
        ("qwen3_emb4b", lambda: profile_qwen3_emb4b(splits, dtype=dtype)),
        ("qwen25_7b", lambda: profile_qwen25_7b(splits, dtype=dtype)),
    ):
        try:
            results["models"].update(fn())
        except Exception as exc:
            print(f"ERROR in {name}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            results["models"][f"{name}_error"] = f"{type(exc).__name__}: {exc}"
            _cleanup()

    out_path = ROOT / "t4_nonfunctional.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
