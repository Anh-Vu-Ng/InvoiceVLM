# Spec: `InvoiceVLM-IDP` (v2.0)

> **Status:** Approved (2026-12-21)  
> **Intent Traceability:** [docs/intent/invoice-vlm-idp.md](docs/intent/invoice-vlm-idp.md) (confirmed 2026-12-21)  
> **Supersedes:** [docs/archive/prd-v1.md](docs/archive/prd-v1.md) (v1.0) — streamlined for **\$0 budget**, **2–4 week delivery**, and fixes critical technical risks (T4 `fp16` quantization, multi-page inference merger, `Decimal` currency-aware reconciliation, template-disjoint leakage guard, honest API cost/value framing).

---

## Assumptions

1. **Free-tier GPU environment:** All QLoRA training and local VLM benchmarking run on free **Kaggle** (T4 16GB / P100 16GB) or **Google Colab** (T4 15GB) using `fp16` (`sm_75` Turing GPUs do **not** support native `bf16` or FlashAttention-2).
2. **Local development environment:** Windows workstation running Python 3.12+ managed exclusively with `uv`. Local dev runs CPU unit tests, data preparation scripts, and the FastAPI server using `mock_demo` or `gemini_free` backends.
3. **Dataset scope (MVP):** Clean, reputable English B2B invoices only — **`FATURA2`** (open Zenodo/HF primary) and **`DocILE`** (curated single-page real B2B subset via free research token).
4. **Frontend UI:** Zero-build static HTML/CSS/JS Web UI (`web/index.html`, `web/styles.css`, `web/app.js`) served directly by FastAPI (single server, no Node.js toolchain), replacing Gradio.
5. **Fair evaluation baseline:** Both zero-shot and fine-tuned runs receive the exact same prompt and Pydantic JSON schema contract so fine-tuning gains reflect genuine extraction accuracy rather than prompt asymmetry.

---

## 1. Objective

Build an end-to-end **Intelligent Document Processing (IDP)** portfolio project demonstrating applied Multimodal AI engineering—complementing an existing text-only RAG project for **Fresher / Junior AI Engineer** applications:

1. Unify 1–2 reputable English B2B invoice datasets into a strict **Canonical Pydantic Schema** with zero template/image leakage across splits.
2. Fine-tune **`Qwen/Qwen3-VL-4B-Instruct`** via **QLoRA (`fp16`)** on single-page invoices within free-tier T4 16GB VRAM limits.
3. Support **multi-page PDFs at inference time (Approach 2)**: rasterize pages via `PyMuPDF`, run single-page extraction per page, deterministically merge via `merge_pages()`, and validate cross-page completeness with the reconciliation engine.
4. Enforce accounting invariants with a deterministic **`Decimal` Financial Reconciliation Engine** (currency-aware tolerances, tax-inclusive detection, and explicit `skipped` state for missing fields) that flags suspicious extractions with `needs_review = True`.
5. Deliver an **honest benchmark & error analysis** comparing Zero-shot Qwen3-VL-4B, Fine-tuned Qwen3-VL-4B, Gemini 3.5 Flash-Lite (free tier), and Reconciliation ablation on seen vs. unseen invoice layouts.
6. Expose the pipeline through a clean **FastAPI** backend and **vibe-coded Web UI** supporting single images and multi-page PDFs.

### Non-Goals (Out of Scope)
- Multi-image VLM training (Approach 1 — high OOM risk on free T4).
- `vLLM` serving or paid cloud GPUs (RunPod, A100, etc.).
- Collecting/annotating Vietnamese VAT invoices or combining 3–4 datasets at once (`drew-ipp/invoice-extraction-benchmark` is strictly optional after MVP).
- Full ERP features, authentication, databases, or heavy CI/Docker orchestration.
- Uploading raw copyrighted/PII images to public GitHub or Hugging Face repositories.

---

## 2. Capability Map & Build Order

| Module ID | Responsibility | Depends On |
| :--- | :--- | :--- |
| `core-contracts` | Canonical Pydantic v2 schemas (`Decimal`), boundary normalization helpers, currency-aware `reconciler.py`, deterministic `page_merger.py` | — |
| `data-pipeline` | `FATURA2` & optional `DocILE` converters → canonical JSONL, two-layer leakage guard (template-disjoint + `phash`), PDF rasterizer | `core-contracts` |
| `evaluation` | JSON repair/validity check, Header Field F1 / ANLS, Hungarian Line-Item F1, Reconciliation error-catch precision/recall, benchmark runner & Markdown error analysis | `core-contracts`, `data-pipeline` |
| `training` | VLM chat-template dataset/collator with assistant-only loss masking, reproducible T4 `fp16` QLoRA script, YAML config & HF Hub checkpointing | `core-contracts`, `data-pipeline` |
| `serving-ui` | FastAPI service (`GET /health`, `POST /extract`), pluggable backends (`hf_qlora`, `gemini_free`, `mock_demo`), vibe-coded Web UI in `web/` | `core-contracts`, `data-pipeline` |

**Build order:** `core-contracts` → `data-pipeline` → `evaluation` (baselines) → `training` → `evaluation` (fine-tuned + ablation + error analysis) → `serving-ui`.

---

## 3. Domain Architecture & Technical Design

### 3.1 Data Strategy (2 Clean English Datasets)

| Role | Dataset | Access | Split Rule |
| :--- | :--- | :--- | :--- |
| **Primary (MVP Backbone)** | **FATURA2** (`Zenodo 10371464` / HF `FATURA2-invoices`) | Open, free | 10,000 synthetic B2B invoices across 50 templates. Split strictly by `template_id`: **35 train**, **5 val**, **`test_seen`** (held-out samples from the 35 train templates), **`test_unseen`** (10 strictly held-out templates). |
| **Real-World Generalization Benchmark (Required for Final Benchmark; non-blocking in Phases 1–3)** | **DocILE** (`rossumai/docile`) | Free research token via `docile.rossum.ai` | Curated **250–300 single-page real B2B invoices** (target sweet spot within `200–500`, with line items & totals) from `DocILE`'s official zero-shot layout split as **`test_unseen_real`** to prove real-world generalization beyond synthetic `FATURA2` layouts. Visually inspect 10–15 converted samples to verify clean schema mapping before benchmarking. If `DocILE` train split is also mixed in, strictly enforce zero `cluster_id` and `phash` overlap with `test_unseen_real`. |

- **Non-blocking Phases 1–3, Required Final Benchmark:** Phases 1–3 execute end-to-end on `FATURA2` first so local dev never stalls waiting for token approval. Once the `DocILE` research token is obtained, its converter outputs the exact same canonical JSONL format and plugs directly into training/evaluation without altering downstream modules; **`test_unseen_real` (`n = 250–300` real `DocILE` invoices, within `200–500`) is required in the final benchmark table at Checkpoint 4**. If the token arrives early, run an optional **Domain-Gap Ablation** comparing QLoRA trained on `FATURA2`-only vs. `FATURA2 + DocILE train` (disjoint `cluster_id` & `phash`).
- **Unified JSONL Record:**
  ```json
  {
    "id": "fatura2_tpl01_00042",
    "source": "fatura2",
    "template_id": "tpl_01",
    "split": "train",
    "image_path": "data/raw/fatura2/images/...",
    "target_json": { "...": "validated InvoiceExtraction dict" }
  }
  ```
- **Two-Layer Leakage Guard (`src/data/dedup_and_split.py`):**
  1. **Layout/Template Disjoint Check:** Assert `set(train_templates).isdisjoint(test_unseen_templates)`.
  2. **Perceptual Hash Check:** Compute `imagehash.phash` across all splits; raise an `AssertionError` if any Hamming distance `<= 2` crosses between `train` and any `test_*` split.
- **Optional Future Benchmark:** `drew-ipp/invoice-extraction-benchmark` (never used in training) may be added post-MVP as an optional multi-page stress test for `page_merger.py`.

---

### 3.2 Canonical Schema & Financial Reconciliation (`core-contracts`)

All monetary fields use `decimal.Decimal` (serialized cleanly as JSON numbers/strings at API boundaries) and Python 3.12+ union/collection idioms (`X | None`, `list[...]`).

- **Models (`src/schemas/invoice.py`):**
  - `LineItem`: `description: str`, `quantity: Decimal | None`, `unit_price: Decimal | None`, `tax_rate: Decimal | None`, `amount: Decimal | None`.
  - `InvoiceExtraction`: `vendor_name`, `vendor_tax_id`, `invoice_number`, `invoice_date`, `due_date`, `currency` (ISO 4217), `subtotal`, `discount_amount` (positive), `shipping_amount`, `tax_amount`, `total_amount`, `line_items: list[LineItem]`.
  - `CheckResult`: `name: str`, `status: Literal["passed", "failed", "skipped"]`, `expected: Decimal | None`, `actual: Decimal | None`, `delta: Decimal | None`, `message: str`.
  - `ReconciliationResult`: `is_valid: bool`, `needs_review: bool`, `checks: list[CheckResult]`, `warnings: list[str]`.
  - `ExtractionResponse`: `extraction: InvoiceExtraction`, `reconciliation: ReconciliationResult`, `pages_processed: int`, `backend: str`, `latency_ms: float`.
- **Boundary Normalizer (`src/schemas/normalizer.py`):**
  - Parses localized decimal separators (`1,234.56` vs. `1.234,56`) to `Decimal`.
  - Maps unambiguous currency symbols (`$`, `€`, `£`, `¥`, `đ`) to ISO 4217 codes.
  - Normalizes dates to `YYYY-MM-DD` (retaining raw string only if unparseable).
  - Normalizes negative printed discount values to positive `discount_amount`.
- **Currency-Aware Tolerance Map (`src/validation/reconciler.py`):**
  - `USD`, `EUR`, `GBP`: `Decimal("0.05")`
  - `JPY`, `VND`: `Decimal("100")`
  - Default fallback: `Decimal("0.05")`
- **Three Deterministic Accounting Checks** (returning `skipped` when required fields are `None` so partial ground truth/scans do not trigger false failures):
  1. **`line_sum_check`**: compares `sum(item.amount)` vs. `subtotal` within tolerance. If it fails *but* `sum(item.amount) ≈ total_amount`, record a `tax_inclusive_lines` warning instead of treating it solely as an extraction error.
  2. **`total_balance_check`**: `subtotal + tax_amount + shipping_amount - discount_amount ≈ total_amount` (treating `None` optional `discount_amount` / `shipping_amount` as `Decimal("0")`).
  3. **`line_math_check`**: per line item, checks `quantity * unit_price ≈ amount`, and if `tax_rate` is present, accepts `quantity * unit_price * (1 + tax_rate / 100) ≈ amount`.
- **`needs_review`** is `True` if any check has `status == "failed"` or if `total_amount is None`.

---

### 3.3 Multi-Page PDF Inference Merger — Approach 2 (`src/validation/page_merger.py`)

Training remains strictly **single-page**. Multi-page PDFs are supported exclusively at inference time with zero extra GPU VRAM:

1. `PyMuPDF` (`fitz`) rasterizes PDF pages to RGB PNGs at `DPI = 200`, enforcing a hard cap of `MAX_PAGES = 10` (raising a clean `ValueError` beyond the cap).
2. Each page image runs through the exact same single-page extraction backend.
3. **`merge_pages(pages: list[InvoiceExtraction]) -> InvoiceExtraction`** combines results deterministically:
   - **Header fields** (`vendor_name`, `vendor_tax_id`, `invoice_number`, `invoice_date`, `due_date`, `currency`): first non-null scanning pages `0 → N-1`.
   - **`line_items`**: concatenated sequentially in page order `0 → N-1`.
   - **Summary totals** (`subtotal`, `discount_amount`, `shipping_amount`, `tax_amount`, `total_amount`): last non-null scanning pages `N-1 → 0`.
4. The merged `InvoiceExtraction` passes through `reconcile_invoice()`. Any missed row across page breaks or split-table failure surfaces automatically via `needs_review = True`.

---

### 3.4 QLoRA Training Configuration (`configs/train_qlora_t4.yaml` — \$0 Free Tier)

- **Base Model:** `Qwen/Qwen3-VL-4B-Instruct` (non-Thinking variant; loaded model-agnostically via `AutoModelForImageTextToText` + `AutoProcessor` so falling back to `Qwen/Qwen2.5-VL-3B-Instruct` is a 1-line YAML change if needed)
- **Quantization:** 4-bit NF4 (`load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.float16`)
- **Precision & Attention (T4 Turing `sm_75` Safe):** `fp16=True`, `bf16=False`, `attn_implementation="sdpa"` (do **not** force FlashAttention-2)
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
- **Memory & Optimization:**
  - `per_device_train_batch_size=1`, `gradient_accumulation_steps=8` (effective batch size `8`)
  - `gradient_checkpointing=True` (`use_reentrant=False`)
  - `optim="paged_adamw_8bit"`
  - `learning_rate=2e-4`, `max_grad_norm=0.3`, cosine schedule, 5% warmup, `num_train_epochs=2` (configurable; lower LR to `1e-4` / `5e-5` if T4 `fp16` smoke test hits instability)
  - `max_pixels=576 * 32 * 32` (`589824`, matching Qwen3-VL `patch_size=16, spatial_merge_size=2`; YAML-configurable; raise cautiously on larger GPUs)
- **Loss Masking:** Assistant-only loss (`labels = -100` for system prompt, user prompt, and vision tokens) so gradients focus solely on structured JSON output.
- **Fault Tolerance & Reproducibility:** Fixed `seed=42` (Python/NumPy/PyTorch); save adapter checkpoints every `N` steps and optionally push adapters to Hugging Face Hub (private/public adapter only, never dataset images) to survive Colab/Kaggle session disconnects.

---

### 3.5 Evaluation Harness & Honest Benchmark Matrix (`evaluation`)

Four comparison runs on the exact same held-out splits (`test_seen`, `test_unseen`, and **`test_unseen_real` — required `DocILE` split of `n = 250–300` real single-page B2B invoices**, target sweet spot within `200–500`):

1. **Zero-shot Baseline:** `Qwen/Qwen3-VL-4B-Instruct` (same prompt & schema contract)
2. **Fine-tuned Model (Ours):** `Qwen/Qwen3-VL-4B-Instruct` + QLoRA adapter
3. **Commercial Free-Tier Reference:** `Gemini 3.5 Flash-Lite` (`gemini-3.5-flash-lite` free tier, run on a stratified rate-limited subset if quota requires — clearly labeled `n` and API-returned `model_version` in cache/report to prevent silent model rerouting)
4. **Reconciliation Ablation:** Fine-tuned outputs with vs. without `reconcile_invoice()` guardrail, measuring **Error-Catch Precision & Recall** (how reliably `needs_review=True` flags invoices that actually contain a ground-truth error)
*(Optional if `DocILE` token arrives early: **Domain-Gap Ablation** comparing QLoRA trained on `FATURA2`-only vs. `FATURA2 + DocILE train` with strict zero `cluster_id`/`phash` overlap against `test_unseen_real`.)*

**Metrics (`src/eval/metrics.py`):**
- **JSON Validity Rate** (raw output & post-repair)
- **Header Field-Level F1** (exact/normalized match + ANLS for string fields)
- **Line-Item Matching F1** (Hungarian matching via `scipy.optimize.linear_sum_assignment` on `description`, `quantity`, `unit_price`, `amount`)
- **Financial Reconciliation Pass Rate** (using currency-aware `reconciler.py`)
- **Error-Catch Precision / Recall** of `needs_review=True`
- **Inference Latency** (median / p95 seconds per page on T4)

**Honest Economics Positioning:** Do **not** claim "≥ 60% cheaper than Gemini Flash" without real GPU-hour utilization math. Commercial flash APIs are already inexpensive at low volume; benchmark notes will transparently compare **privacy / on-premise deployability, predictable latency, and schema fidelity** alongside estimated cost at low vs. high batch throughput.

**Outputs:** `reports/benchmark_results.md` and a comprehensive 5-section `reports/error_analysis.md`:
1. **Quantitative Error Taxonomy (6 Automated Buckets + 2 Dedicated Tracks) & Per-Field Breakdown** across `test_seen`, `test_unseen`, and `test_unseen_real` (Zero-shot vs. Fine-tuned vs. Gemini 3.5 Flash-Lite):
   - *6 automated quantitative buckets* (`src/eval/error_analysis.py`): `json_malformed`, `header_field_drift` (with per-field F1 breakdown), `date_or_currency_format_drift`, `line_item_omission_or_hallucination`, `line_item_math_or_column_shift`, and `tax_inclusive_or_discount_ambiguity`.
   - *2 dedicated non-heuristic tracks*: `synthetic_to_real_domain_gap` (manually tagged on ~20–30 real failure samples from `DocILE` `test_unseen_real` covering scan noise/blur, stamps, handwriting, and non-standard layouts) and `multipage_page_break_error` (evaluated on a separate **10–15 multi-page PDF [2–3 pages] stress-test mini-set** run through `page_merger.py` + `reconcile_invoice()`, since the 3 main benchmark splits are strictly single-page).
2. **Zero-Shot vs. Fine-Tuned Delta & Regression Audit:** Quantified counts of errors fixed by QLoRA vs. regressions introduced by fine-tuning (e.g., overfitting to synthetic `FATURA2` null-field patterns).
3. **Reconciliation Guardrail Confusion Matrix (`needs_review`):** TP / FP / FN / TN counts, Error-Catch Precision & Recall, and explicit root-cause breakdown of False Negatives (semantic header errors or offsetting arithmetic errors that pass math checks) and False Positives (tax-inclusive or rounding edge cases).
4. **Qualitative Case Studies (8–12 structured cases):** Sharp, non-redundant side-by-side Ground Truth vs. Zero-shot vs. Fine-tuned vs. Reconciler Verdict (1–2 representative cases per major error mode) using synthetic `FATURA2` or anonymized/redacted `DocILE` text diffs (zero raw PII/copyrighted images), each with Root Cause and Concrete Fix.
5. **Data-Backed Next-Iteration Roadmap:** Prioritized engineering improvements tied directly to the highest-frequency error buckets.

---

### 3.6 Serving & Vibe-Coded Web UI (`serving-ui`)

- **FastAPI Backend (`src/api/main.py`):**
  - `GET /health` → backend status, active model name, max pages limit.
  - `POST /extract` → accepts image (`png`, `jpg`, `jpeg`, `webp`) or `pdf` upload; runs preprocessing/rasterization → pluggable backend → `merge_pages()` → `reconcile_invoice()` → returns `ExtractionResponse`.
- **Pluggable Inference Backends (`src/api/inference.py`):**
  - `hf_qlora`: local/Colab GPU 4-bit Qwen3-VL-4B + LoRA adapter.
  - `gemini_free`: Gemini 3.5 Flash-Lite free tier API (enables zero-GPU live demo).
  - `mock_demo`: deterministic fixture backend (enables instant offline CPU testing & UI development).
- **Vibe-Coded Web UI (`web/` — zero-build static HTML/CSS/JS):**
  - Served directly by FastAPI (`StaticFiles` / root route) with no Node.js build step required.
  - Upload zone (image or multi-page PDF) with side-by-side page preview carousel.
  - Structured header summary card + inspectable line-item table.
  - Color-coded reconciliation badge (`PASS` / `NEEDS REVIEW` / `WARNING`) listing exact accounting checks and deltas.
  - Raw JSON tab with copy/download buttons and processing latency / page count badge.

---

## 4. Tech Stack

- **Language & Tooling:** Python `>=3.12`, `uv` (mandatory package/runner)
- **Core Dependencies:** `pydantic>=2.9`, `pymupdf`, `pillow`, `imagehash`, `numpy`, `scipy`, `pandas`, `pyyaml`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `google-genai` (optional for `gemini_free` eval/demo)
- **Dev Dependencies:** `pytest`, `httpx`, `ruff`
- **Optional `[train]` Group (installed on Kaggle/Colab GPU only):** `torch`, `torchvision`, `transformers`, `peft`, `bitsandbytes`, `accelerate`, `trl`, `qwen-vl-utils`

*(Exact pinned versions will be resolved and locked via `uv.lock` during Phase 1 setup.)*

---

## 5. Commands

```powershell
# Project setup & dependency sync (CPU local dev)
uv sync --dev

# Install GPU training stack (run on Kaggle / Colab GPU environment)
uv sync --group train

# Unit & integration tests
uv run pytest
uv run pytest tests/test_reconciler.py -v

# Lint & format checks
uv run ruff check .
uv run ruff format --check .

# Data pipeline (once raw data is placed in data/raw/)
uv run python -m src.data.convert_fatura
uv run python -m src.data.dedup_and_split

# Evaluation smoke test (20 samples) & benchmark report
uv run python -m src.eval.run_benchmark --config configs/eval_config.yaml --limit 20

# Local FastAPI server (mock_demo or gemini_free backend)
uv run uvicorn src.api.main:app --reload --port 8000
```

---

## 6. Project Structure

```text
InvoiceVLM-IDP/
├── docs/
│   ├── archive/
│   │   └── prd-v1.md               # Archived original v1.0 draft
│   └── intent/
│       └── invoice-vlm-idp.md      # Confirmed Statement of Intent
├── tasks/
│   ├── plan.md                     # Implementation plan & risks
│   └── todo.md                     # Ordered 14-task checklist & checkpoints
├── configs/
│   ├── train_qlora_t4.yaml         # T4 fp16 QLoRA config
│   └── eval_config.yaml            # Splits, tolerances, backend selection
├── data/                           # Git-ignored raw & processed datasets
│   ├── raw/
│   └── processed/                  # train.jsonl, val.jsonl, test_seen.jsonl, test_unseen.jsonl
├── src/
│   ├── schemas/
│   │   ├── invoice.py              # Pydantic v2 models (Decimal)
│   │   └── normalizer.py           # Boundary decimal/currency/date normalizer
│   ├── validation/
│   │   ├── reconciler.py           # Currency-aware accounting invariant engine
│   │   └── page_merger.py          # Approach 2 deterministic multi-page merger
│   ├── data/
│   │   ├── convert_fatura.py       # FATURA2 → canonical JSONL
│   │   ├── convert_docile.py       # DocILE → canonical JSONL (non-blocking)
│   │   ├── dedup_and_split.py      # Template-disjoint + phash leakage guard
│   │   └── preprocess.py           # PyMuPDF rasterizer (DPI=200, MAX_PAGES=10)
│   ├── training/
│   │   ├── dataset.py              # Chat-template collator + assistant-only mask
│   │   └── train_qlora.py          # Reproducible QLoRA script (fp16, sdpa)
│   ├── eval/
│   │   ├── metrics.py              # JSON valid, Field F1, ANLS, Hungarian F1
│   │   ├── run_benchmark.py        # Zero-shot vs Fine-tuned vs Gemini vs Ablation
│   │   └── error_analysis.py       # Failure categorization & Markdown export
│   └── api/
│       ├── main.py                 # FastAPI (/health, /extract)
│       └── inference.py            # hf_qlora / gemini_free / mock_demo backends
├── web/                            # Zero-build static Web UI served by FastAPI
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── notebooks/                      # Kaggle / Colab QLoRA runner notebooks
├── reports/                        # benchmark_results.md, error_analysis.md
├── tests/
│   ├── test_schema.py
│   ├── test_normalizer.py
│   ├── test_reconciler.py
│   ├── test_page_merger.py
│   ├── test_leakage_guard.py
│   ├── test_metrics.py
│   └── test_api.py
├── pyproject.toml                  # Managed via uv
├── SPEC.md                         # This specification (v2.0)
└── README.md                       # Portfolio showcase README
```

---

## 7. Code Style

Modern Python 3.12+, `pathlib.Path`, built-in generic types, `X | None` unions, `Decimal` for monetary math, concise docstrings, and fail-fast internal functions (catch specific exceptions only at external boundaries):

```python
from decimal import Decimal
from pathlib import Path
from pydantic import BaseModel, Field

CURRENCY_TOLERANCE: dict[str, Decimal] = {
    "USD": Decimal("0.05"),
    "EUR": Decimal("0.05"),
    "GBP": Decimal("0.05"),
    "JPY": Decimal("100"),
    "VND": Decimal("100"),
}


class LineItem(BaseModel):
    """Single extracted invoice line item."""

    description: str
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    tax_rate: Decimal | None = None
    amount: Decimal | None = None


def tolerance_for(currency: str | None) -> Decimal:
    """Return reconciliation tolerance appropriate for the ISO 4217 currency."""
    if currency is None:
        return Decimal("0.05")
    return CURRENCY_TOLERANCE.get(currency.upper(), Decimal("0.05"))


def load_jsonl_path(path: Path) -> Path:
    """Fail loudly if a required JSONL artifact is missing."""
    if not path.is_file():
        raise FileNotFoundError(f"Expected JSONL file not found: {path}")
    return path
```

---

## 8. Testing Strategy

- **Runner:** `uv run pytest` (with `ruff` for lint/format).
- **Unit tests (TDD for `core-contracts`):**
  - `test_schema.py` & `test_normalizer.py`: localized numbers, currency mapping, ISO dates, negative discounts, `null` tolerance.
  - `test_reconciler.py`: passing/failing/skipped checks, `USD` vs. `JPY`/`VND` tolerances, tax-inclusive `line_sum_check` warning, `tax_rate` line math.
  - `test_page_merger.py`: single-page passthrough, multi-page header-first/total-last/line-item concat, cross-page missing line item triggering `needs_review = True`.
  - `test_leakage_guard.py`: verifies `AssertionError` triggers on overlapping `template_id` or near-duplicate `phash` (Hamming distance `<= 2`).
  - `test_metrics.py`: JSON repair/validity, ANLS edge cases, Hungarian matching regardless of row order, error-catch precision/recall.
- **API Integration tests (`test_api.py`):** FastAPI `TestClient` exercising `/health` and `/extract` with `mock_demo` backend for PNG and multi-page PDF uploads, plus `MAX_PAGES` rejection.
- **GPU Smoke Check:** Run 10–20 samples through `train_qlora.py` and `run_benchmark.py` before launching full Kaggle/Colab training.

---

## 9. Boundaries

- **Always:**
  - Use `uv run` / `uv add` / `uv remove` exclusively (never bare `python`, `pytest`, or `pip`).
  - Import `InvoiceExtraction` and `LineItem` from `src/schemas/invoice.py` as the single source of truth.
  - Fail loudly with `AssertionError` if any template or `phash` leakage occurs between `train` and `test_*`.
  - Keep batch sizes, `max_pixels`, tolerances, and backend selection configurable via YAML.
  - Run `uv run pytest` and `uv run ruff check .` before considering any phase complete.
- **Ask first:**
  - Adding major new dependencies outside the approved stack.
  - Changing the canonical `InvoiceExtraction` field contract once converters/training exist.
  - Modifying `MAX_PAGES` or expanding scope to additional datasets (`drew-ipp`, Vietnamese receipts).
- **Never:**
  - Commit API keys, `.env` files, raw copyrighted/PII invoice images, or large model checkpoints to Git.
  - Force `bf16=True` or `flash_attention_2` in T4 training configs.
  - Add speculative `try/except` wrappers around internal logic to silence failures.
  - Remove or skip failing tests to make a check pass.

---

## 10. Success Criteria

- [ ] **Contracts & Tests:** `uv run pytest` passes 100% across schema, normalizer, reconciler, page merger, leakage guard, metrics, and API tests; `uv run ruff check .` reports zero errors.
- [ ] **Zero Leakage Verified:** `dedup_and_split.py` generates canonical JSONL splits with verified zero `template_id` and `phash` overlap between `train` and `test_*`.
- [ ] **Fine-Tuning Win:** Fine-tuned `Qwen3-VL-4B-Instruct` QLoRA adapter runs cleanly on free T4 `fp16` and beats Zero-shot baseline on **`test_unseen` Header Field F1** and **Line-Item F1**, achieving **≥ 98% JSON Validity Rate**.
- [ ] **Real-World Generalization Evaluated:** `reports/benchmark_results.md` includes `DocILE` `test_unseen_real` (`n = 250–300` curated single-page real B2B invoices, within `200–500`) across all comparison runs, with 10–15 converted samples visually audited for schema-mapping fidelity.
- [ ] **Reconciliation Utility Proven:** `reports/benchmark_results.md` transparently reports Reconciliation Pass Rate **and** `needs_review` Error-Catch Precision/Recall alongside the Zero-shot vs. Fine-tuned vs. Gemini 3.5 Flash-Lite free-tier comparison.
- [ ] **Deep Error Analysis Published:** `reports/error_analysis.md` completes all 5 required sections (6 automated buckets + 2 dedicated tracks [~20–30 manually tagged `DocILE` domain-gap failures & 10–15 multi-page PDF stress-test mini-set] + per-field breakdown, Zero-shot vs. Fine-tuned fixed-vs-regression audit, reconciler TP/FP/FN/TN confusion matrix, 8–12 anonymized/synthetic qualitative case studies with root causes & fixes, and prioritized next-iteration roadmap).
- [ ] **End-to-End Demo:** FastAPI + vibe-coded Web UI accepts both single images and multi-page PDFs (Approach 2 merger), rendering structured fields, line items, reconciliation badges, JSON export, and latency.
- [ ] **Portfolio Ready:** Polished `README.md` with architecture diagram, honest benchmark table, sample demo GIF/screenshots, and exact reproducibility instructions.

---

## 11. Resolved Decisions

Confirmed by the user on 2026-12-21 before Phase 2 planning:

1. **`DocILE` timing & benchmark requirement:** Registering the free research token at `docile.rossum.ai` now. Phases 1–3 remain non-blocking on **`FATURA2`** so local dev never stalls, while **`DocILE` `test_unseen_real` (`n = 250–300` single-page real B2B invoices, within `200–500`) is required** in the final benchmark table at Checkpoint 4 (with 10–15 converted samples visually audited to rule out converter errors). If the token arrives early, optionally add a `FATURA2`-only vs. `FATURA2 + DocILE train` domain-gap ablation.
2. **`prd.md` v1 handling:** Archived to [docs/archive/prd-v1.md](docs/archive/prd-v1.md).
3. **`web/` frontend style:** **Zero-build static HTML/CSS/JS** (`web/index.html`, `web/styles.css`, `web/app.js`) served directly by FastAPI (single server, no Node.js toolchain).
4. **Deep error analysis (`reports/error_analysis.md`):** Expanded into a 5-section interviewer-grade analysis combining **6 automated quantitative buckets** (via `src/eval/error_analysis.py`) + **2 dedicated non-heuristic tracks** (manual tagging of ~20–30 `DocILE` domain-gap failures + a 10–15 multi-page PDF stress-test mini-set), per-field F1 breakdown, Zero-shot vs. Fine-tuned fixed-vs-regression audit, `needs_review` TP/FP/FN/TN confusion matrix, **8–12** sharp anonymized/synthetic qualitative case studies, and a data-backed next-iteration roadmap.
5. **Base model upgrade (`Qwen/Qwen3-VL-4B-Instruct`):** Switched from `Qwen/Qwen2.5-VL-3B-Instruct` to `Qwen/Qwen3-VL-4B-Instruct` (non-Thinking) with `32×32` pixel alignment (`max_pixels=589824 = 576 * 32 * 32`), `paged_adamw_8bit`, `max_grad_norm=0.3`, and model-agnostic `AutoModelForImageTextToText` + `AutoProcessor` loading (preserving a 1-line YAML fallback to `Qwen/Qwen2.5-VL-3B-Instruct` if needed).
