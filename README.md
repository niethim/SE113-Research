# SE113 CI Defect Screening & Failure Subtyping Pipeline

Two-stage, leak-free Python ML research repository for CI defect screening, 5-class failure subtyping (`TYPE_A`–`TYPE_E`), and categorized unified-diff patch generation.

![Two-Stage CI Defect Screening & Failure Subtyping Pipeline](./docs/figures/pipeline.jpg)

## Workspace Structure (Research Standard)

Organized following a standard reproducible ML/SE research layout separating immutable raw data, intermediate artifacts, versioned configs, installable library code, tests, notebooks, and paper-ready reports:

```text
SE113-Research/
├── configs/                  # Versioned YAML experiment & training configurations
│   └── default.yaml          # 4 GB VRAM-safe defaults, label aliases, lockfile filters
├── data/                     # Data lifecycle (contents gitignored; scaffold tracked via .gitkeep)
│   ├── raw/                  # Immutable source datasets (CSV / Parquet / JSONL)
│   ├── interim/              # Resumable per-repo git extraction checkpoints
│   ├── processed/            # Canonical prepared Parquet tables (prepared.parquet)
│   └── splits/               # Leak-free train.parquet / val.parquet / test.parquet
├── docs/                     # Research documentation & architecture figures
│   └── figures/
│       └── pipeline.jpg      # Two-stage pipeline architecture diagram
├── notebooks/                # Exploratory data analysis & figure-generation notebooks
├── reports/                  # Exported evaluation metrics (eval_report.md, tables, figures)
├── runs/                     # Trained model checkpoints & inference outputs (gitignored)
├── src/
│   └── ci_pipeline/          # Installable Python package (src-layout)
│       ├── contracts.py      # Frozen enums, column allowlists, Pydantic configs
│       ├── io/               # Tabular/JSONL loader & parallel bare-git diff extractor
│       ├── data/             # Leak-free sequence formatters & repo/time splitters
│       ├── models/           # 4 GB VRAM runtime, Stage 1, Stage 2 Clf, Stage 2 Patch
│       ├── eval/             # Classification, BLEU-4/diff metrics & report exporters
│       └── cli.py            # `ci-pipeline` Typer CLI entrypoint
├── tests/                    # 4-tier automated test suite (unit, integration, parity, adversarial)
├── .gitignore                # Ignores agent-docs/, *.json(l), data/*, runs/*, caches
├── .python-version           # Pinned Python 3.12 runtime for PyTorch CUDA wheels
├── pyproject.toml            # Package metadata, dependencies, pytest & ruff config
└── uv.lock                   # Locked dependency graph for reproducible installs
```

### Data & Artifact Rules

- **`data/raw/` is read-only:** Drop incoming CSV/Parquet/JSONL datasets here without modifying source files in place.
- **`data/` and `runs/` contents are gitignored:** Heavy datasets, git caches, and model weights never pollute git history, while `.gitkeep` preserves the folder scaffold.
- **Reproducible exports go in `reports/`:** Markdown evaluation summaries and paper figures live cleanly under `reports/` (note: `*.json` is gitignored by default; force-add or negate in `.gitignore` if you want to version a specific JSON artifact).

## Setup

Requires [`uv`](https://docs.astral.sh/uv/) (Python `>=3.11,<3.13` pinned via `.python-version`):

```bash
uv sync --extra dev
```

Verify the installation:

```bash
uv run pytest --cov=src/ci_pipeline --cov-report=term-missing
uv run ruff check src tests
uv run ci-pipeline --help
```

## End-to-End CLI Workflow

All subcommands emit structured JSON logs to `stderr`, support `--config configs/default.yaml`, and exit non-zero on invalid inputs.

```bash
# 1. Ingest Parquet/CSV/JSON/JSONL from data/raw/, flatten actions_runs[0], and extract prev~1..prev git diffs
uv run ci-pipeline prepare \
  --input data/raw/dataset.parquet \
  --output data/processed/prepared.parquet \
  --config configs/default.yaml \
  --workers 4 \
  --checkpoint-dir data/interim/git_checkpoints
# Add --skip-git if incoming_diff is already precomputed, or --allow-local-repos for local paths.

# 2. Deterministic repo-disjoint (or chronological) train/val/test split with leakage verification
uv run ci-pipeline split \
  --input data/processed/prepared.parquet \
  --output-dir data/splits \
  --strategy repo \
  --seed 42
# Use --allow-single-repo-fallback only for single-repo smoke tests.

# 3. Train Stage 1 binary defect screener (CodeBERT + validation threshold calibration)
uv run ci-pipeline train-s1 \
  --splits-dir data/splits \
  --output-dir runs/stage1 \
  --config configs/default.yaml

# 4. Train Stage 2 5-class failure subtyping classifier (TYPE_A..TYPE_E on bug rows + act[0] logs)
uv run ci-pipeline train-s2-clf \
  --splits-dir data/splits \
  --output-dir runs/stage2_clf \
  --config configs/default.yaml

# 5. Train Stage 2 tagged patch generator (CodeT5-small on failing rows with non-empty patches)
uv run ci-pipeline train-s2-patch \
  --splits-dir data/splits \
  --output-dir runs/stage2_patch \
  --config configs/default.yaml

# 6. Evaluate Stage 1, Stage 2 Classifier, Stage 2 Patch Generator, and two-stage routing
uv run ci-pipeline evaluate \
  --splits-dir data/splits \
  --stage1-dir runs/stage1 \
  --stage2-clf-dir runs/stage2_clf \
  --stage2-patch-dir runs/stage2_patch \
  --output-dir reports/eval \
  --split test

# 7. Run two-stage inference on labeled or unlabeled Parquet/CSV/JSON/JSONL tables
uv run ci-pipeline predict \
  --input data/raw/new_commits.csv \
  --stage1-dir runs/stage1 \
  --stage2-clf-dir runs/stage2_clf \
  --stage2-patch-dir runs/stage2_patch \
  --output runs/predictions.parquet
```

Add `--cpu` to `train-*`, `evaluate`, or `predict` to force CPU execution (e.g., offline smoke runs with local checkpoints).

### Two-Stage Routing (`evaluate` & `predict`)

- Rows predicted `RISKY` by Stage 1 **or** having `act0_failed=True` are routed to Stage 2 (Classifier + Patch Generator) **with `act[0]` CI logs attached** (falling back to `[NO_CI_LOG]` when `actions_runs[0]` is empty).
- Rows predicted `NON-RISKY` with `act0_failed=False` terminate immediately as `PASS` with an empty patch.

## 4 GB VRAM Defaults

Configured in [`configs/default.yaml`](./configs/default.yaml) to train cleanly on local 4 GB GPUs (e.g., NVIDIA RTX A500 Laptop GPU) with automatic `bfloat16`/`fp16` resolution, OOM micro-batch halving, and NaN/Inf loss guards:

| Stage | Model | Max Length | Batch x Grad Accum | Precision & Memory |
| :--- | :--- | :--- | :--- | :--- |
| Stage 1 Screener | `microsoft/codebert-base` | `512` | `2 x 8` (eff. 16) | `fp16: auto` (`bf16` on Ampere+), `gradient_checkpointing: true` |
| Stage 2 Classifier | `microsoft/codebert-base` | `512` | `2 x 8` (eff. 16) | `fp16: auto` (`bf16` on Ampere+), `gradient_checkpointing: true`, `class_weights: balanced` |
| Stage 2 Patch Gen | `Salesforce/codet5-small` | `512 -> 256` | `2 x 8` (eff. 16) | `fp16: auto` (`bf16` on Ampere+ / `fp32` fallback), `gradient_checkpointing: true`, `num_beams: 2` |

## Leakage Guarantees

- **Strict column allowlists (`src/ci_pipeline/contracts.py`, `src/ci_pipeline/data/formatter.py`):**
  - **Stage 1 inputs:** `language`, `previous_commit_message`, `incoming_diff` (`prev~1 -> prev`), `files_changed`, `lines_added`, `lines_deleted`, `changed_paths`. No CI logs (`act0_*`) or future (`T2`) columns ever enter Stage 1.
  - **Stage 2 inputs:** Stage 1 columns plus `actions_runs[0]` (`act0_*`) CI logs only, with `[CI_LOG]` placed before `[DIFF]` inside the 512-token budget.
  - **Forbidden inputs:** `commit_hash`, `commit_message`, `commit_timestamp`, `time_to_patch`, `*_patch`, `*_file_extensions`, `change_type`, `actions_runs[1..2]`, `strategy`, `failure_type`, `filter_status`, `issues`, and `target_tagged_patch` are blocked by `LeakageError` assertions and stripped before inference.
- **Split isolation (`src/ci_pipeline/data/splitter.py`):** Default `--strategy repo` enforces zero repository overlap (`train ∩ val = train ∩ test = val ∩ test = ∅`) and zero `record_id` overlap across splits.
- **Unlabeled inference:** `predict` accepts tables without `failure_type` or `*_patch` columns and never leaks labels into model inputs or outputs.

## References

- Configuration defaults & label aliases: [`configs/default.yaml`](./configs/default.yaml)
- Pipeline architecture diagram: [`docs/figures/pipeline.jpg`](./docs/figures/pipeline.jpg)
