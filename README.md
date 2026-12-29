# InvoiceVLM-IDP

Structured B2B invoice extraction combining a **QLoRA-fine-tuned `Qwen/Qwen3-VL-4B-Instruct`** vision-language model (trained on a free Google Colab Tesla T4), a **currency-aware `Decimal` Financial Reconciliation Engine**, **deterministic multi-page PDF merging**, and a **FastAPI + zero-build static Web UI**.

## Architecture

```mermaid
flowchart LR
    U["Image / PDF Upload"] --> R["PyMuPDF Rasterizer (DPI=200, MAX_PAGES=10)"]
    R --> B["Pluggable Backend (hf_qlora / gemini_free / mock_demo)"]
    B --> N["Boundary Normalizer (Decimal, ISO Date, Currency, CR/NA)"]
    N --> M["Deterministic Page Merger (Header-first, Lines, Totals-last)"]
    M --> V["Financial Reconciliation Engine (line_sum, total_balance, line_math)"]
    V --> API["FastAPI /extract (ExtractionResponse)"]
    API --> UI["Zero-Build Static Web UI (web/)"]
```

## Key Engineering Highlights

- **Dual-Dataset Pipeline (Zero Leakage):** Built from `DocILE` (real B2B invoices) and quality-gated `FATURA2` (synthetic layouts): `train=2,276` (`1,436` DocILE / `840` FATURA2), `val=370`, `test_seen=205`, `test_unseen=300`, `test_unseen_real=300` (`seed=42`). Two-layer template/cluster + perceptual-hash (`phash`) leakage guard enforced with `0` overlap. Details: [docs/data_pipeline_audit.md](docs/data_pipeline_audit.md).
- **T4 `fp16` QLoRA Training & OOM Fix:** Fine-tuned `Qwen/Qwen3-VL-4B-Instruct` in 4-bit NF4 (`fp16`, `sdpa`, `paged_adamw_8bit`, `r=16, alpha=32`, 7 LLM linear modules = `33.03M / 4.47B` trainable params = `0.7388%`, Vision Encoder frozen) for 2 epochs / 570 steps (`grad_norm` `0.081–0.409`, 0 OOM, 0 NaN). Fixed a `transformers` v5 `SizeDict` bug where `DocILE` scans stayed unresized (~`4,854` tokens / `2.75 GiB` backward OOM) via `cap_image_pixels()` (`max_pixels=589824` → ~`1,050` tokens). `train_loss`: `0.3332 → 0.0221`; `eval_loss`: `0.0906 → 0.0772` (step 500; step 570: `0.0774`). Log: [reports/training_log.json](reports/training_log.json).
- **Currency-Aware `Decimal` Reconciliation & Multi-Page PDF Merging:** Uses `Decimal` (no float drift) with currency-aware tolerances (`USD`/`EUR`/`GBP`: `0.05`, `JPY`/`VND`: `100`), explicit `passed`/`failed`/`skipped` checks (`line_sum_check`, `total_balance_check`, `line_math_check`), tax-inclusive warnings, and deterministic Approach 2 merging (`merge_pages()` + `reconcile_invoice()`).
- **Zero-GPU Serving & Inspection UI:** FastAPI exposes `GET /health` and `POST /extract` with strict upload validation (`400` on invalid type/size/corrupt bytes or `> 10` PDF pages; `502` on backend payload/runtime failures) and serves the vanilla HTML/CSS/JS workbench at `/`.

## Benchmark Results (Checkpoint 4, `n = 50` / split, `seed = 42`, Post-P0)

All three models were evaluated with the exact same prompt, Pydantic v2 schema, and stratified `n=50`/split subset (`150` paired invoices total; full 805-sample T4 evaluation would take ~6–7 hours per model run). Full tables: [reports/benchmark_results.md](reports/benchmark_results.md).

| Split | Model | Valid JSON | Header F1 | Header ANLS | Line-Item F1 | Error-Catch P / R | Latency (med / p95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | Zero-shot `Qwen3-VL-4B` | 100.0% | 0.9085 | 0.9917 | 0.9133 | 69.8% / 90.9% | 25.2 s / 33.7 s |
| **`test_seen`** | **Fine-tuned QLoRA** | **100.0%** | **0.9934** | **0.9995** | **0.9971** | 4.9% / 100.0% | 32.4 s / 42.5 s |
| `test_seen` | `Gemini 3.5 Flash-Lite` | 100.0% | 0.9868 | 1.0000 | 0.9971 | 13.5% / 55.6% | 7.1 s / 12.9 s |
| `test_unseen` | Zero-shot `Qwen3-VL-4B` | 100.0% | 0.8928 | 0.9656 | 0.9779 | 81.6% / 73.8% | 24.4 s / 33.1 s |
| **`test_unseen`** | **Fine-tuned QLoRA** | **100.0%** | **0.9276** | **0.9855** | **0.9623** | 78.9% / 90.9% | 31.4 s / 41.4 s |
| `test_unseen` | `Gemini 3.5 Flash-Lite` | 100.0% | 0.9665 | 0.9971 | 1.0000 | 36.8% / 100.0% | 6.3 s / 17.5 s |
| `test_unseen_real` | Zero-shot `Qwen3-VL-4B` | 100.0% | 0.5117 | 0.7621 | 0.1458 | 100.0% / 42.0% | 19.6 s / 61.7 s |
| **`test_unseen_real`** | **Fine-tuned QLoRA** | **100.0%** | **0.7652** | **0.8611** | **0.3992** | **100.0% / 52.2%** | 29.8 s / 84.9 s |
| `test_unseen_real` | `Gemini 3.5 Flash-Lite` | 100.0% | 0.8000 | 0.9330 | 0.5843 | 100.0% / 17.0% | 6.3 s / 20.6 s |

### Pre-P0 → Post-P0 Error-Driven Ablation (`DocILE` `test_unseen_real`, `fresh_calls=0`)

Two general accounting post-processing fixes derived from error analysis (`'NA'`/`'nil'`/`'CR'` parsing in [src/schemas/normalizer.py](src/schemas/normalizer.py) and `subtotal=None` fallback `line_sum_check` in [src/validation/reconciler.py](src/validation/reconciler.py)) were re-scored identically over frozen raw outputs:

- **Valid JSON:** `96.0%` → **`100.0%`**
- **Header F1:** `0.7510` → **`0.7652`** (closes ~88% of gap to Gemini `0.8000`)
- **Line-Item F1:** `0.3825` → **`0.3992`** (`2.74×` Zero-shot `0.1458`)
- **`currency` F1:** `0.9714` → **`1.0000`** (vs. Gemini `0.8537`)
- **Error-Catch P / R:** `100.0% / 21.7%` (`TP=10, FP=0`) → **`100.0% / 52.2%`** (`TP=24, FP=0`)
- **Multi-page row-drop stress test (`12` unseen 2–3 page `DocILE` PDFs):** `4 / 12` → **`7 / 12` caught** (`skipped_null` halved `8 → 4`)

### Honest Limitations & Positioning

- **Post-hoc ablation note:** **Pre-P0** (`96.0%` Valid JSON, `0.7510` Header F1, `0.3825` Line-Item F1, `21.7%` Error-Catch Recall) is the strictly zero-peeking locked baseline. Because both P0 rules were motivated by inspecting `test_unseen_real` (`n=50`), **Post-P0** results should be read as a post-hoc error-driven ablation; the `0` FP (`100.0%` Precision) fallback rate should be re-confirmed on the remaining `250` untouched `DocILE` invoices.
- **Dataset caveat:** `FATURA2` upstream synthetic `TOTAL` contradicts `subtotal + tax - discount` (`0/501` pass), so reconciliation ablation (`needs_review`) is valid **only** on real `DocILE` (`test_unseen_real`).
- **Latency & economics:** Commercial flash APIs (`gemini-3.5-flash-lite`) are inexpensive at low volume and **4.7× faster** (`6.3s` vs. `29.8s/page` eager greedy decode on free Colab T4). Fine-tuned self-hosted 4B VLMs target regulated B2B teams needing VPC/on-premise data residency and pinned weights, with cost parity arriving only at sustained throughput on optimized serving stacks (`vLLM` / `SGLang`).

## Error Analysis Highlights

Full 5-section analysis (6 automated buckets, 25 manually tagged `DocILE` failures, 12 multi-page PDF stress tests, 10 anonymized/synthetic case studies): [reports/error_analysis.md](reports/error_analysis.md).

- On `test_unseen_real`, Fine-tuned QLoRA records fewer errors than `Gemini 3.5 Flash-Lite` in 4/5 buckets (`header_field_drift` 35 vs 38, `date_or_currency_format_drift` 15 vs 16, `line_item_omission_or_hallucination` 26 vs 30, `tax_inclusive_or_discount_ambiguity` 7 vs 25). The remaining `Line-Item F1` gap concentrates in `line_item_math_or_column_shift` (`20` vs `11`).
- On `test_unseen`, all `13/13` `vendor_name` regressions stem from a single 1-character spelling slip on synthetic `template_10` (`ANLS = 0.9827`).
- **Next-iteration scaling hierarchy (higher-VRAM `L4`/`A100` GPUs):** Isolate gains in order of ROI — **(1)** raise `max_pixels` (`589K → 1M–2M` px) for small-digit OCR noise, **(2)** add LoRA on the vision-language projector/merger with `bf16` + `FlashAttention-2` to target column shifts (`20/50`), and **(3)** A/B scale `4B → 8B` (`Qwen/Qwen3-VL-8B-Instruct`) only alongside P1 data rebalancing & early stopping (weighing overfitting risk on `train=2,276` and ~`1.7–2×` latency/VRAM cost). See [reports/error_analysis.md §5.1](reports/error_analysis.md#51-scaling-trade-offs-on-higher-vram-gpus-l4-24gb--a100-40gb).

## Quickstart (`uv`)

```powershell
# 1. Install CPU development environment
uv sync --dev

# 2. Run tests, linter, and format check
uv run pytest
uv run ruff check .
uv run ruff format --check .

# 3. Start FastAPI + Web UI (default: offline mock_demo backend)
uv run uvicorn src.api.main:app --port 8000
# Open http://127.0.0.1:8000/

# Optional: switch backend via environment variable (set GEMINI_API_KEY in .env)
$env:INVOICE_VLM_BACKEND = "gemini_free"
uv run uvicorn src.api.main:app --port 8000
```

### Training & Evaluation CLI

```powershell
# Validate T4 QLoRA config locally (no GPU required)
uv run python -m src.training.train_qlora --config configs/train_qlora_t4.yaml --validate-only

# Run training on Colab Tesla T4 via notebooks/train_qlora_t4.ipynb
# Launch live Web UI demo on Colab T4 with the fine-tuned adapter via notebooks/demo_web_colab_t4.ipynb
# Run resumable benchmark evaluation
uv run python -m src.eval.run_benchmark --config configs/eval_config.yaml --backend mock_demo --limit 50

# Regenerate automated error analysis summary
uv run python -m src.eval.error_analysis --output-json outputs/reports/error_analysis_summary.json
```

## Project Structure

```text
InvoiceVLM-IDP/
├── configs/        # train_qlora_t4.yaml, eval_config.yaml
├── docs/           # Data pipeline audit, intent doc, archived v1 PRD
├── notebooks/      # Colab T4 QLoRA training, eval, and live Web UI demo notebooks
├── reports/        # Locked Checkpoint 4 benchmark JSON/MD, training log, error analysis
├── src/
│   ├── api/        # main.py (FastAPI), inference.py (backends), prompts.py
│   ├── data/       # preprocess.py (PyMuPDF + pixel cap), converters, leakage guard
│   ├── eval/       # metrics.py, run_benchmark.py, error_analysis.py
│   ├── schemas/    # invoice.py (Pydantic v2 Decimal), normalizer.py
│   ├── training/   # dataset.py (assistant-only mask), train_qlora.py
│   └── validation/ # reconciler.py, page_merger.py
├── tests/          # Unit & FastAPI integration tests
└── web/            # Zero-build static HTML/CSS/JS inspection UI
```

## Privacy & Licensing

Raw/processed datasets (`data/`), environment secrets (`.env`), evaluation caches (`outputs/`), and model checkpoints (`*.pt`, `*.safetensors`) are git-ignored. All case studies in `reports/error_analysis.md` use synthetic `FATURA2` entries or redacted `DocILE` text diffs with zero raw PII or copyrighted invoice images.
