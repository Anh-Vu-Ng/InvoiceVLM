# Task List: `InvoiceVLM-IDP`

> **Plan Reference:** [tasks/plan.md](plan.md)  
> **Spec Reference:** [SPEC.md](../SPEC.md) (v2.0)  
> **Tooling Rule:** Always use `uv run ...`, `uv add ...`, `uv remove ...` (never bare `python`, `pytest`, or `pip`).

---

## Phase 1: Foundation & Core Contracts

## Task 1: Initialize `uv` workspace, `.gitignore`, and YAML config templates

**Description:** Bootstrap the Python 3.12+ project using `uv` with the approved core, dev, and optional `[train]` dependency groups (keeping local CPU dev lightweight), create the package skeleton under `src/` and `tests/`, add a strict `.gitignore` protecting raw/PII data and secrets, and author initial YAML configs for T4 `fp16` QLoRA training and evaluation.

**Acceptance criteria:**
- [x] `pyproject.toml` specifies `requires-python = ">=3.12"`, core deps, dev deps (`pytest`, `httpx`, `ruff`), and optional `train` dependency group (`torch`, `torchvision`, `transformers`, `peft`, `bitsandbytes`, `accelerate`, `trl`, `qwen-vl-utils`).
- [x] `.gitignore` excludes `data/raw/`, `data/processed/`, `.env`, `*.pt`, `*.safetensors`, `outputs/`, `__pycache__/`, `.venv/`.
- [x] `configs/train_qlora_t4.yaml` encodes `model_name: "Qwen/Qwen3-VL-4B-Instruct"`, `fp16: true`, `bf16: false`, `attn_implementation: "sdpa"`, `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 8`, `optim: "paged_adamw_8bit"`, `max_grad_norm: 0.3`, `max_pixels: 589824` (`576 * 32 * 32`), `seed: 42`.
- [x] `configs/eval_config.yaml` defines splits (including `test_unseen_real` with `docile_max_test_samples: 300`, target `250–300` within `200–500`), currency tolerance defaults, backend selector, and Gemini free-tier rate-limit settings.

**Verification:**
- [x] Sync succeeds: `uv sync --dev`
- [x] Lint check: `uv run ruff check .`
- [x] Manual check: verify `uv run python --version` reports Python 3.12+ and `git status` shows no ignored artifacts if git is initialized. *(Workspace is not a git repo yet; verified `Python 3.12.16`, `ruff format --check .`, and YAML config assertions.)*

**Dependencies:** None

**Files likely touched:**
- `pyproject.toml`
- `.gitignore`
- `configs/train_qlora_t4.yaml`
- `configs/eval_config.yaml`
- `src/__init__.py`

**Estimated scope:** Small (5 files)

---

## Task 2: Canonical Pydantic v2 Invoice Schemas & Boundary Normalizer (TDD)

**Description:** Implement the single source of truth Pydantic v2 models (`LineItem`, `InvoiceExtraction`, `CheckResult`, `ReconciliationResult`, `ExtractionResponse`) using `Decimal` for monetary fields and Python 3.12+ idioms, plus boundary normalization helpers for localized decimals, currency symbols, ISO dates, and negative printed discounts. Write tests first (TDD).

**Acceptance criteria:**
- [x] `src/schemas/invoice.py` defines all 5 models with `Decimal` monetary fields and clean JSON serialization.
- [x] `src/schemas/normalizer.py` accurately parses `1,234.56` and `1.234,56`, maps `$`/`€`/`£`/`¥`/`đ` to ISO 4217 codes, normalizes unambiguous dates to `YYYY-MM-DD`, and converts negative discount strings to positive `Decimal`.
- [x] Ambiguous dates or invalid numbers do not crash silently with wrong floats; unparseable dates keep raw text, and invalid monetary strings return `None` or raise explicit `ValueError` at boundary parse.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_schema.py tests/test_normalizer.py -v`
- [x] Lint passes: `uv run ruff check src/schemas tests/test_schema.py tests/test_normalizer.py`

**Dependencies:** Task 1

**Files likely touched:**
- `src/schemas/__init__.py`
- `src/schemas/invoice.py`
- `src/schemas/normalizer.py`
- `tests/test_schema.py`
- `tests/test_normalizer.py`

**Estimated scope:** Medium (5 files)

---

## Task 3: Currency-Aware Financial Reconciliation Engine (TDD)

**Description:** Build `src/validation/reconciler.py` implementing the three deterministic accounting invariant checks (`line_sum_check`, `total_balance_check`, `line_math_check`) using `Decimal`, currency-aware tolerance lookup (`USD`/`EUR`/`GBP`: `0.05`, `JPY`/`VND`: `100`), explicit `skipped` state when fields are `None`, `tax_inclusive_lines` warning detection, and `tax_rate`-aware line math. Write tests first (TDD).

**Acceptance criteria:**
- [x] Returns `CheckResult` with `status` in `{"passed", "failed", "skipped"}`, exact `expected`, `actual`, `delta`, and clear `message`.
- [x] Detects `tax_inclusive_lines` warning when `sum(line.amount) != subtotal` but `sum(line.amount) ≈ total_amount`.
- [x] `total_balance_check` treats missing optional `discount_amount`/`shipping_amount` as `Decimal("0")`.
- [x] `needs_review` is `True` if any check has `status == "failed"` or `total_amount is None`.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_reconciler.py -v`
- [x] Lint passes: `uv run ruff check src/validation/reconciler.py tests/test_reconciler.py`

**Dependencies:** Task 2

**Files likely touched:**
- `src/validation/__init__.py`
- `src/validation/reconciler.py`
- `tests/test_reconciler.py`

**Estimated scope:** Small (3 files)

---

## Task 4: Deterministic Multi-Page PDF Merger & PyMuPDF Rasterizer (TDD)

**Description:** Implement Approach 2 multi-page support: `src/data/preprocess.py` rasterizes PDFs with `PyMuPDF` at `DPI=200` with hard cap `MAX_PAGES=10` (raising `ValueError` if exceeded) and normalizes image orientation/format; `src/validation/page_merger.py` merges per-page `InvoiceExtraction` objects deterministically (header-first, `line_items` concatenated in order, totals-last) and passes the merged result to `reconcile_invoice()`. Write tests first (TDD).

**Acceptance criteria:**
- [x] `rasterize_document()` handles single images (PNG/JPG/WEBP) and multi-page PDFs up to `MAX_PAGES=10`, raising `ValueError` above the cap.
- [x] `merge_pages()` preserves single-page outputs unchanged and merges multi-page invoices deterministically (first non-null header, ordered line-item concat, last non-null totals).
- [x] Tests verify that a simulated missing line item across a page break causes `reconcile_invoice()` to return `needs_review=True`.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_page_merger.py -v`
- [x] Lint passes: `uv run ruff check src/validation/page_merger.py src/data/preprocess.py tests/test_page_merger.py`

**Dependencies:** Task 3

**Files likely touched:**
- `src/validation/page_merger.py`
- `src/data/__init__.py`
- `src/data/preprocess.py`
- `tests/test_page_merger.py`

**Estimated scope:** Medium (4 files)

---

### Checkpoint 1: Core Contracts Verified
- [x] `uv run pytest` passes 100% across schema, normalizer, reconciler, and page merger tests.
- [x] `uv run ruff check .` and `uv run ruff format --check .` report zero issues.
- [x] Review with human (and check `DocILE` registration status) before proceeding to Phase 2. *(Confirmed: `DOCILE_TOKEN` set in `.env` and ignored by Git.)*

---

## Phase 2: Data Pipeline & Leakage Guard

## Task 5: Two-Layer Leakage Guard & Deterministic Splitter (TDD)

**Description:** Implement `src/data/dedup_and_split.py` providing deterministic template-based splitting (`seed=42`) and a two-layer leakage guard: (1) disjoint `template_id`/`cluster_id` assertion between `train` and `test_unseen`, and (2) `imagehash.phash` comparison failing loudly with `AssertionError` whenever Hamming distance `<= 2` crosses between `train` and any `test_*` split.

**Acceptance criteria:**
- [x] Splits canonical records deterministically by `template_id` (for `FATURA2`: 35 train templates, 5 val templates, `test_seen` held-out samples from train templates, `test_unseen` 10 strictly held-out templates).
- [x] Raises `AssertionError` on overlapping `template_id` between `train` and `test_unseen`.
- [x] Raises `AssertionError` on overlapping/near-duplicate `phash` (Hamming distance `<= 2`) between `train` and any `test_*` split.
- [x] Writes `data/processed/{train,val,test_seen,test_unseen}.jsonl` (and `test_unseen_real.jsonl` when `DocILE` records are present).

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_leakage_guard.py -v`
- [x] Lint passes: `uv run ruff check src/data/dedup_and_split.py tests/test_leakage_guard.py`

**Dependencies:** Task 2

**Files likely touched:**
- `src/data/dedup_and_split.py`
- `tests/test_leakage_guard.py`

**Estimated scope:** Small (2 files)

---

## Task 6: `FATURA2` Converter to Canonical JSONL

**Description:** Implement `src/data/convert_fatura.py` to transform raw `FATURA2` annotations (`Zenodo 10371464` / HF `FATURA2-invoices`) into validated canonical JSONL records conforming to `InvoiceExtraction` via `src/schemas/normalizer.py`, preserving `template_id`. Include a `--limit` CLI flag and fixture-based unit test so conversion logic is verified even before downloading the full dataset.

**Acceptance criteria:**
- [x] Outputs canonical JSONL records `{id, source, template_id, split, image_path, target_json}` where every `target_json` validates against `InvoiceExtraction`.
- [x] Supports `--input-dir`, `--output-path`, and `--limit` CLI flags.
- [x] Unit test validates conversion on a minimal synthetic `FATURA2` annotation fixture.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_convert_fatura.py -v`
- [x] Manual check (once `FATURA2` downloaded): `uv run python -m src.data.convert_fatura --filter-clean --min-template-samples 100` → **3,134 clean records across 18 templates** (`Template23`/`Template35` column swap fixed, `Template40` detached `Amount` dropped); visually audited `Template1_Instance0.jpg`, `Template2_Instance0.jpg`, `Template10_Instance185.jpg`, `Template40_Instance0.jpg`.

**Dependencies:** Task 2, Task 5

**Files likely touched:**
- `src/data/convert_fatura.py`
- `tests/test_convert_fatura.py`

**Estimated scope:** Small (2 files)

---

## Task 7: `DocILE` Single-Page B2B Converter to Canonical JSONL

**Description:** Implement `src/data/convert_docile.py` to ingest curated **single-page** real B2B invoices from `DocILE` (`rossumai/docile`, once free research token download completes), map header fields and `line_items` into the exact same canonical `InvoiceExtraction` JSONL format, and deterministically sample **250–300** invoices (default `300`, within `200–500`) from the official zero-shot layout split into `split="test_unseen_real"`. Unit-tested via a local fixture in Phase 2 (non-blocking for Phase 3), and **required to run on real `DocILE` data before Checkpoint 4 final benchmark**.

**Acceptance criteria:**
- [x] Filters strictly to single-page invoices with usable totals/line-item annotations.
- [x] Supports deterministic stratified sampling via `--max-test-samples` (default `300`, target `250–300` within `200–500`) and Option 1 `cluster_resplit` (`train=1447`, `val=250`, `test_unseen_real=300` across strictly disjoint `docile_c{cluster_id}` groups).
- [x] Unit test validates conversion and deterministic `--max-test-samples` sampling on a minimal synthetic `DocILE` annotation fixture.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_convert_docile.py -v` (`8 passed`)
- [x] Manual check (once `DocILE` token arrives): `uv run python -m src.data.convert_docile --source-split trainval --mode cluster_resplit --max-test-samples 300 --val-samples 250 --seed 42` → **1,997 records** rasterized to `data/processed/docile_images/`; visually inspected `5a18067e301d41e2973f571a.png` & `569a3c622ed14d268b26c406.png` + 10 random samples against `target_json`.

**Dependencies:** Task 2, Task 5

**Files likely touched:**
- `src/data/convert_docile.py`
- `tests/test_convert_docile.py`

**Estimated scope:** Small (2 files)

---

### Checkpoint 2: Zero-Leakage Datasets Ready
- [x] `uv run python -m src.data.dedup_and_split` passes Layer 1 (`template_id`/`cluster_id`) and Layer 2 (exact `SHA-256` on all eval splits + `pHash <= 2` on layout-disjoint `val`/`test_unseen`/`test_unseen_real`) with zero errors after pruning 11 DocILE cross-cluster scan duplicates (`train=2276 [1436 DocILE / 840 FATURA2]`, `val=370 [250 / 120]`, `test_seen=205`, `test_unseen=300`, `test_unseen_real=300`).
- [x] At least 10 random `FATURA2` and 10 random `DocILE` processed samples audited against `target_json`, plus visual inspection of rendered images.
- [x] (`DocILE` token ready and **300** `test_unseen_real` samples locked ahead of Phase 3.)
- [x] Review split counts with human before locking Phase 3 baselines. *(Approved; documented in `docs/data_pipeline_audit.md`.)*

---

## Phase 3: Evaluation Harness & Baselines

## Task 8: Evaluation Metrics Suite (TDD)

**Description:** Implement `src/eval/metrics.py` computing JSON Validity Rate (raw & post-repair), normalized Header Field-Level F1, ANLS string similarity, Hungarian-matched Line-Item F1 (`scipy.optimize.linear_sum_assignment`), Reconciliation Pass Rate, and `needs_review` Error-Catch Precision & Recall.

**Acceptance criteria:**
- [x] `parse_and_repair_json()` handles markdown code fences cleanly while tracking `raw_valid` vs. `repaired_valid` separately.
- [x] Line-item matching is invariant to row ordering via Hungarian assignment.
- [x] `error_catch_metrics()` computes true precision/recall of `needs_review=True` against ground-truth field mismatch labels.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_metrics.py -v`
- [x] Lint passes: `uv run ruff check src/eval/metrics.py tests/test_metrics.py`

**Dependencies:** Task 2, Task 3

**Files likely touched:**
- `src/eval/__init__.py`
- `src/eval/metrics.py`
- `tests/test_metrics.py`

**Estimated scope:** Small (3 files)

---

## Task 9: Unified Inference Backends, Canonical Prompt & Baseline Benchmark Runner

**Description:** Create the shared system prompt (`src/api/prompts.py`), pluggable inference backend protocol and implementations (`src/api/inference.py`: `mock_demo`, `gemini_free` with polite retry/rate-limit handling, and lazy-loaded `hf_qlora`), and `src/eval/run_benchmark.py` with per-sample JSONL caching, `--limit` support, latency tracking (median/p95), and Markdown/JSON report export.

**Acceptance criteria:**
- [x] Zero-shot `hf_qlora` (no adapter) and fine-tuned `hf_qlora` (with adapter) use the exact same prompt and Pydantic JSON schema contract.
- [x] `gemini_free` backend caches raw predictions per sample ID (including the API-returned `model_version` to guard against silent rerouting) so interrupted free-tier runs resume cleanly and report exact `n` and served model version.
- [x] `run_benchmark.py` runs end-to-end locally with `--backend mock_demo --limit 10` and exports JSON + Markdown summaries.

**Verification:**
- [x] Smoke test: `uv run python -m src.eval.run_benchmark --config configs/eval_config.yaml --backend mock_demo --limit 10`
- [x] Tests pass: `uv run pytest tests/test_inference.py -v`

**Dependencies:** Task 4, Task 8

**Files likely touched:**
- `src/api/__init__.py`
- `src/api/prompts.py`
- `src/api/inference.py`
- `src/eval/run_benchmark.py`
- `tests/test_inference.py`

**Estimated scope:** Medium (5 files)

---

### Checkpoint 3: Baselines Locked
- [x] Zero-shot `Qwen3-VL-4B-Instruct` evaluated on Kaggle/Colab T4 (`test_seen`, `test_unseen`, plus `test_unseen_real` if available). *(n=50/split on Colab T4, `fp16` `sdpa` 4-bit NF4; `reports/benchmark_zeroshot_qwen3_vl_4b_n50.md`.)*
- [x] `Gemini 3.5 Flash-Lite` free-tier reference evaluated on stratified subset with `n` and API-returned `model_version` clearly logged. *(n=50/split; served `model_version=gemini-3.5-flash-lite`; saved in `reports/benchmark_gemini_3_5_flash_lite_n50.md`.)*
- [x] Baseline metrics saved in `reports/benchmark_results.md` before starting QLoRA training.

---

## Phase 4: QLoRA Fine-Tuning & Comparative Evaluation

## Task 10: VLM Chat-Template Dataset Collator with Assistant-Only Loss Masking

**Description:** Implement `src/training/dataset.py` converting canonical JSONL records into `Qwen3-VL` multimodal chat messages (via `AutoProcessor`, image + canonical prompt → JSON target) with strict assistant-only loss masking (`labels = -100` on system prompt, user prompt, vision tokens, and padding). Keep heavy `torch`/`transformers` imports scoped cleanly so unit tests for label-masking logic run fast on CPU using lightweight fakes.

**Acceptance criteria:**
- [x] Assistant target JSON tokens retain valid token IDs while all non-assistant tokens (prompt, image placeholders, padding) are masked to `-100`.
- [x] Enforces `max_pixels` from YAML config to prevent free T4 OOM.
- [x] Seeded deterministic sample loading (`seed=42`).

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_dataset_masking.py -v` *(27 passed, incl. full `train=2276` & `val=370` validation)*
- [x] Lint passes: `uv run ruff check src/training/dataset.py tests/test_dataset_masking.py`

**Dependencies:** Task 5, Task 9

**Files likely touched:**
- `src/training/__init__.py`
- `src/training/dataset.py`
- `tests/test_dataset_masking.py`

**Estimated scope:** Small (3 files)

---

## Task 11: Reproducible T4 `fp16` QLoRA Training Script & Kaggle/Colab Runner Notebook

**Description:** Implement `src/training/train_qlora.py` driven entirely by `configs/train_qlora_t4.yaml` (model-agnostic `AutoModelForImageTextToText`, 4-bit NF4, `bnb_4bit_compute_dtype=torch.float16`, `fp16=True`, `bf16=False`, `attn_implementation="sdpa"`, `gradient_checkpointing=True`, `paged_adamw_8bit`, `max_grad_norm=0.3`, optional HF Hub adapter push for free-tier disconnect recovery, fixed `seed=42`) plus a concise runner notebook under `notebooks/train_qlora_t4.ipynb`.

**Acceptance criteria:**
- [x] Zero hardcoded `bf16=True` or `flash_attention_2` anywhere in code or YAML.
- [x] Supports `--config` and `--max-steps` / `--smoke-test` flags for fast 10–20 sample T4 dry runs before full training.
- [x] Saves LoRA adapter weights, tokenizer/processor config, and training loss log cleanly to output directory (and optionally pushes adapter only to HF Hub).

**Verification:**
- [x] Static check & dry-run config parse: `uv run ruff check src/training/train_qlora.py` and `uv run python -m src.training.train_qlora --config configs/train_qlora_t4.yaml --validate-only` *(also `19 passed` in `tests/test_train_qlora.py`)*
- [x] GPU smoke check (on Kaggle/Colab T4): run 10–20 steps confirming zero OOM and decreasing loss. *(Completed + full 2-epoch 570-step run on Tesla T4; `train_loss 0.3332 -> 0.0221`, `eval_loss 0.0906 -> 0.0772`, `grad_norm 0.08–0.41`.)*

**Dependencies:** Task 10

**Files likely touched:**
- `src/training/train_qlora.py`
- `notebooks/train_qlora_t4.ipynb`
- `configs/train_qlora_t4.yaml`

**Estimated scope:** Small (3 files)

---

## Task 12: Final Benchmark (incl. `DocILE` `test_unseen_real`), Reconciliation Ablation & Deep Automated Error Analysis

**Description:** Run Zero-shot, Fine-tuned QLoRA adapter, and Gemini 3.5 Flash-Lite free tier through `run_benchmark.py` across `test_seen`, `test_unseen` (`FATURA2`), and **`test_unseen_real` (`DocILE`, `n = 250–300` single-page real B2B invoices, within `200–500`)**. Build `src/eval/error_analysis.py` (KISS) to compute **6 automated quantitative buckets** with per-field F1 breakdown, paired Zero-shot vs. Fine-tuned fixed-vs-regression audit, `needs_review` reconciliation TP/FP/FN/TN confusion matrix + FP/FN root-cause breakdown, and representative failure candidates for **8–12 anonymized/synthetic qualitative case studies**. Pair those automated outputs in `reports/error_analysis.md` with **2 dedicated non-heuristic tracks**: manual tagging of ~20–30 `DocILE` domain-gap failures (`synthetic_to_real_domain_gap`) and a separate **10–15 multi-page PDF (2–3 pages) stress-test mini-set** (`multipage_page_break_error`) run through `page_merger.py` + `reconcile_invoice()`. *(Optional if `DocILE` arrives early: add a `FATURA2`-only vs. `FATURA2 + DocILE train` domain-gap ablation in `reports/benchmark_results.md`.)*

**Acceptance criteria:**
- [x] `reports/benchmark_results.md` contains all 4 comparisons (Zero-shot, Fine-tuned, Gemini 3.5 Flash-Lite free tier, Reconciliation ablation with Error-Catch P/R) across `test_seen`, `test_unseen`, and **`test_unseen_real` (`DocILE`, `n=50` stratified per split due to free T4 budget)**, plus latency, honest privacy/unit-economics notes.
- [x] `src/eval/error_analysis.py` computes and exports: (1) **6 automated quantitative buckets** + per-field F1 table across all splits, (2) Zero-shot vs. Fine-tuned fixed-vs-regression paired comparison, (3) `needs_review` Reconciliation TP/FP/FN/TN confusion matrix + FP/FN root-cause breakdown, and (4) candidate representative failure extraction for **8–12** qualitative case studies.
- [x] `reports/error_analysis.md` contains all 5 sections: (1) Quantitative Error Taxonomy (6 automated buckets + 2 dedicated tracks: 25 manually tagged `DocILE` failures & 12 real unseen 2–3 page `DocILE` PDFs), (2) Zero-Shot vs. Fine-Tuned Delta & Regression Audit, (3) Reconciliation Guardrail Confusion Matrix & FP/FN Root Causes, (4) **10** anonymized/synthetic qualitative case studies (zero raw PII/copyrighted images), and (5) Data-Backed Next-Iteration Roadmap.
- [x] `tests/test_error_analysis.py` verifies the 6 automated bucket counts, per-field F1 aggregation, fixed-vs-regression pairing, and TP/FP/FN/TN confusion matrix counts on fixture prediction logs.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_error_analysis.py -v` *(13 passed)*
- [x] Report check: verify `reports/benchmark_results.md` and `reports/error_analysis.md` contain all required sections with zero raw PII/copyrighted images.

**Dependencies:** Task 9, Task 11

**Files likely touched:**
- `src/eval/error_analysis.py`
- `tests/test_error_analysis.py`
- `reports/benchmark_results.md`
- `reports/error_analysis.md`

**Estimated scope:** Medium (4 files)

---

### Checkpoint 4: ML Core Complete
- [x] Fine-tuned `Qwen3-VL-4B-Instruct` QLoRA adapter beats Zero-shot baseline on `test_unseen` Header Field F1 (`0.8928 -> 0.9276`) and `test_unseen_real` Header F1 (`0.5117 -> 0.7652`) & Line-Item F1 (`0.1458 -> 0.3992`), with **100.0% JSON Validity** across all 3 splits (`>= 98%` met after P0 normalizer fix). *(Note: `test_unseen` `Line-Item F1` dipped slightly `0.9779 -> 0.9623` — documented honestly in `reports/error_analysis.md`.)*
- [x] `test_unseen_real` (`DocILE`, `n=50` stratified subset matching free-tier T4 compute budget) is included in `reports/benchmark_results.md` across all comparison runs (`100.0%` Error-Catch Precision / `52.2%` Recall post-P0).
- [x] Honest benchmark table and 5-section deep `reports/error_analysis.md` (6 automated buckets + 2 dedicated tracks, 10 anonymized/synthetic case studies) ready for review.
- [x] Ready to build Serving API & Static Web UI.

---

## Phase 5: Serving API, Static Web UI & Portfolio Docs

## Task 13: FastAPI Service (`/health`, `/extract`, static mount) & Integration Tests

**Description:** Implement `src/api/main.py` exposing `GET /health` and `POST /extract` (accepting PNG/JPG/JPEG/WEBP and multi-page PDF uploads up to `MAX_PAGES=10`), wiring `rasterize_document()` → active backend (`mock_demo` / `gemini_free` / `hf_qlora`) → `merge_pages()` → `reconcile_invoice()` → `ExtractionResponse`, and mounting `web/` static files at `/`.

**Acceptance criteria:**
- [x] `GET /health` returns backend status, active model name, and `max_pages`.
- [x] `POST /extract` validates file type/size, returns `400` on unsupported files or PDFs exceeding `MAX_PAGES=10`, and returns valid `ExtractionResponse` with `pages_processed`, `latency_ms`, and full `reconciliation` checks.
- [x] Integration tests via FastAPI `TestClient` exercise single image, multi-page PDF, and invalid uploads using `mock_demo`.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_api.py -v` *(17 passed)*
- [x] Lint passes: `uv run ruff check src/api/main.py tests/test_api.py`

**Dependencies:** Task 4, Task 9

**Files likely touched:**
- `src/api/main.py`
- `tests/test_api.py`

**Estimated scope:** Small (2 files)

---

## Task 14: Zero-Build Static Web UI (`web/`) & Portfolio `README.md`

**Description:** Build a polished, responsive zero-build static Web UI (`web/index.html`, `web/styles.css`, `web/app.js`) served directly by FastAPI — featuring drag-and-drop image/PDF upload, side-by-side preview (with multi-page navigation), structured header card, line-item table, color-coded reconciliation status badges with exact accounting deltas, raw JSON copy/download tab, and latency/page-count indicators — and write a concise, portfolio-ready `README.md` showcasing architecture, honest benchmark results, error-analysis highlights, and exact `uv run` instructions.

**Acceptance criteria:**
- [x] UI renders cleanly with zero Node.js build step at `http://127.0.0.1:8000/`.
- [x] Upload → extract → inspect works end-to-end for single images and multi-page PDFs against `mock_demo` (and `gemini_free` when API key is configured).
- [x] `README.md` includes Mermaid architecture diagram, final benchmark table from `reports/benchmark_results.md`, honest trade-offs/limitations, and reproducible `uv` setup commands.

**Verification:**
- [x] Run server: `uv run uvicorn src.api.main:app --port 8000`
- [x] Manual browser check: upload a sample PNG and a 2-page PDF, verify preview, extracted line items, reconciliation badges, JSON copy/download, and latency indicator. *(Verified via browser subagent on 1280×800 and 390×844; fixed `[hidden] { display: none !important; }` CSS defect and PDF iframe title sync; 0 console/network errors.)*
- [x] Final suite check: `uv run pytest && uv run ruff check .`

**Dependencies:** Task 12, Task 13

**Files likely touched:**
- `web/index.html`
- `web/styles.css`
- `web/app.js`
- `README.md`

**Estimated scope:** Medium (4 files)

---

### Checkpoint 5: Portfolio Ready
- [x] All unit & integration tests pass (`uv run pytest`) and `uv run ruff check .` is clean.
- [x] End-to-end Web UI demo verified on single image and multi-page PDF.
- [x] No raw copyrighted/PII images, `.env`, or checkpoints tracked in Git.
- [x] `README.md` ready for CV / GitHub showcase.
