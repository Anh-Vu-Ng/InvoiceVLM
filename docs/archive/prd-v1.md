# Product Requirements Document (PRD)
## Project Name: Structured B2B Invoice Extraction via Fine-Tuned VLM & Financial Reconciliation (`InvoiceVLM-IDP`)

**Version:** 1.0  
**Target Role Alignment:** Fresher / Junior AI Engineer (Applied AI, Multimodal / Document AI, Fine-tuning & Serving)  
**Author / Owner:** Anh Vu Nguyen-Van  
**Execution Workflow:** Collaborative development with AI Coding Agent (Antigravity)

---

## 1. Executive Summary & Objectives

### 1.1. Problem Statement
Traditional OCR pipelines (e.g., Tesseract / PaddleOCR + Regex/heuristics) break easily on unseen B2B invoice layouts, nested line-item tables, multi-page documents, and degraded scans. Conversely, calling proprietary frontier VLMs (e.g., GPT-4o / Gemini Pro Vision) for every document incurs high per-page API cost, latency, and data-privacy concerns for enterprise finance workflows.

### 1.2. Solution Overview
Build an end-to-end **Intelligent Document Processing (IDP)** system that:
1. Unifies multi-source international B2B invoice datasets (`DocILE`, `FATURA2`, `drew-ipp/invoice-extraction-benchmark`) into a strict **Canonical JSON Schema (Pydantic)**.
2. Fine-tunes an open-source small Vision-Language Model (**Qwen2.5-VL-3B-Instruct** or **Qwen2.5-VL-7B-Instruct**) using **QLoRA** to extract header fields, tax details, and nested `line_items[]`.
3. Implements a **Financial Reconciliation Engine** (deterministic Python math & schema validator) that checks accounting invariants (`sum(line_items) == subtotal`, `subtotal + tax - discount + shipping == total`). If validation fails, the system flags `needs_review = true` (or triggers a configurable fallback/self-correction path).
4. Benchmarks the fine-tuned SLM against zero-shot open-source baseline and a proprietary API model across **Accuracy (seen vs. unseen layout)**, **Hard/OOD stress tests**, **Latency (TTFT / end-to-end)**, and **Cost per 1,000 pages**.
5. Exposes the pipeline via a containerized **FastAPI** service with a clean **Streamlit/Gradio** demo UI for portfolio showcase.

### 1.3. Success Metrics (Target KPIs)
| Metric | Definition | Target |
| :--- | :--- | :--- |
| **JSON Schema Validity Rate** | % of predictions parsing cleanly into Pydantic schema without post-hoc crashes | $\ge 98\%$ |
| **Header Field-Level F1** | Exact/normalized match F1 across vendor, invoice_id, dates, currency, totals | $\ge 0.88$ (Seen) / $\ge 0.80$ (Unseen layout) |
| **Line-Item Matching F1** | Hungarian/greedy matched row F1 on `description`, `quantity`, `unit_price`, `amount` | $\ge 0.80$ (Seen) / $\ge 0.72$ (Unseen layout) |
| **Financial Reconciliation Rate** | % of predicted invoices passing accounting invariant checks within tolerance $\epsilon = 0.05$ | $\ge 85\%$ |
| **Cross-lingual VN Zero-Shot** | Header F1 on 30–50 curated Vietnamese VAT/receipt samples (zero-shot evaluation) | Baseline reported clearly |
| **Inference Efficiency** | Median/p95 latency & estimated cost per 1,000 pages vs. commercial VLM API | $\ge 60\%$ cost reduction at competitive F1 |

---

## 2. Scope & Non-Goals

### In Scope (MVP + Portfolio Grade)
- Multi-source data ingestion, image hashing deduplication, and schema normalization (`DocILE` + `FATURA2` + `drew-ipp/invoice-extraction-benchmark`).
- Optional **Cross-lingual Zero-Shot Test Set** (30–50 Vietnamese VAT/receipt samples, PII-masked).
- **QLoRA Fine-tuning** pipeline (`PyTorch`, `Transformers`, `PEFT`, `Accelerate`) reproducible on Colab/Kaggle/RunPod (16GB–24GB VRAM).
- Evaluation suite supporting **Seen vs. Unseen Layout splits**, **Hard/Multi-page Stress Test**, and **Financial Reconciliation**.
- Inference & serving API (`FastAPI`, `Docker`) supporting **vLLM** or HuggingFace/4-bit backend + interactive demo UI.
- Comprehensive `README.md` with architecture diagram, benchmark table, error analysis, and live/recorded demo instructions.

### Out of Scope (Non-Goals)
- Full multi-tenant ERP web app, user authentication, or payment workflows.
- Training a VLM from scratch.
- Uploading raw copyrighted/PII-containing images to public GitHub/Hugging Face repositories (store only scripts, links, synthetic samples, and masked evaluation thumbnails).

---

## 3. Data Strategy & Canonical Schema

### 3.1. Datasets
| Role | Dataset | Notes for Agent |
| :--- | :--- | :--- |
| **Primary Train / Val / Test (Real B2B)** | **DocILE** (`github.com/rossumai/docile`) | Use curated subset (e.g., 2,000–3,500 annotated docs with clear `line_items` and totals). Preserve official `zero-shot layout` test split for unseen-layout eval. |
| **Secondary Train / Unseen Layout Eval** | **FATURA / FATURA2** (`Zenodo 10371464`) | 50 templates; reserve specific template IDs strictly for **inter-template (unseen)** evaluation. |
| **Hard / Stress Test Set** | **`drew-ipp/invoice-extraction-benchmark`** (HF) | Multi-page (1–8 pages), shipping, discounts, degraded scans. **Never include in training.** |
| **Optional OOD Cross-Lingual Eval** | Local curated 30–50 VN VAT/receipt samples | Kept strictly outside repo or PII-masked; used only for zero-shot transfer reporting. |

### 3.2. Canonical JSON Schema (Pydantic Contract)
All dataset converters and model outputs **must** conform to this exact schema:

```python
from pydantic import BaseModel, Field
from typing import List, Optional

class LineItem(BaseModel):
    description: str = Field(..., description="Product or service description")
    quantity: Optional[float] = Field(None, description="Item quantity")
    unit_price: Optional[float] = Field(None, description="Price per unit")
    tax_rate: Optional[float] = Field(None, description="Line-level tax percentage if present")
    amount: Optional[float] = Field(None, description="Total line amount")

class InvoiceExtraction(BaseModel):
    vendor_name: Optional[str] = Field(None, description="Supplier/seller company name")
    vendor_tax_id: Optional[str] = Field(None, description="VAT / Tax ID / EIN if present")
    invoice_number: Optional[str] = Field(None, description="Unique invoice identifier")
    invoice_date: Optional[str] = Field(None, description="ISO format YYYY-MM-DD when parseable")
    due_date: Optional[str] = Field(None, description="ISO format YYYY-MM-DD when parseable")
    currency: Optional[str] = Field(None, description="ISO 4217 currency code e.g. USD, EUR, VND")
    subtotal: Optional[float] = Field(None, description="Amount before tax and shipping")
    discount_amount: Optional[float] = Field(None, description="Total discount amount (positive number)")
    shipping_amount: Optional[float] = Field(None, description="Shipping or handling fee")
    tax_amount: Optional[float] = Field(None, description="Total VAT / sales tax amount")
    total_amount: Optional[float] = Field(None, description="Final payable total amount")
    line_items: List[LineItem] = Field(default_factory=list, description="Extracted table rows")
```

### 3.3. Data Engineering Requirements
1. **Normalization Rules:**
   - Normalize decimal separators (`1,234.56` vs `1.234,56`) into standard Python `float`.
   - Normalize currency symbols (`$`, `€`, `£`, `đ`) into ISO 4217 codes where unambiguous.
   - Normalize dates to `YYYY-MM-DD` (fallback to raw string if ambiguous).
2. **Deduplication & Leakage Guard:**
   - Compute perceptual hash (`imagehash` / `phash`) across all train/val/test images.
   - Fail the build script if any image hash overlaps between train and test splits.
3. **Output Format for Training:**
   - Store unified records as `JSONL` with fields: `id`, `source`, `split` (`train`, `val`, `test_seen`, `test_unseen`, `test_hard`), `image_path`, `target_json`.

---

## 4. System Architecture & Technical Stack

```text
[PDF / Image Upload]
        │
        ▼
[Preprocessing: PDF→PNG (DPI=200), Orientation Fix, Resolution Cap]
        │
        ▼
[VLM Inference Engine (Qwen2.5-VL-3B + QLoRA Adapter)]
   ├── Mode A: HuggingFace 4-bit (Dev / Low VRAM)
   └── Mode B: vLLM Serving (Production Benchmark)
        │
        ▼
[Pydantic Parser & Canonical Normalizer]
        │
        ▼
[Financial Reconciliation Engine]
   ├── Check 1: sum(line_items.amount) ≈ subtotal (±0.05)
   ├── Check 2: subtotal + tax + shipping - discount ≈ total (±0.05)
   └── Check 3: qty * unit_price ≈ line.amount (±0.05)
        │
        ├── PASS ──► Return JSON (confidence="high", needs_review=False)
        └── FAIL ──► Attach audit flags & optional fallback hook (needs_review=True)
```

### Recommended Tech Stack
- **ML / Fine-tuning:** `PyTorch`, `Transformers`, `PEFT` (QLoRA 4-bit NF4), `bitsandbytes`, `Accelerate`, `qwen-vl-utils`.
- **Data & Validation:** `Pydantic v2`, `Pandas`, `Pillow`, `pdf2image` / `PyMuPDF`, `imagehash`.
- **Evaluation:** Custom Python evaluator (`scikit-learn` / `scipy.optimize.linear_sum_assignment` for line-item matching), `ANLS` / normalized edit similarity.
- **Serving & Ops:** `FastAPI`, `Uvicorn`, `vLLM` (optional GPU profile), `Docker`, `docker-compose`, `pytest`, `GitHub Actions` (CI).
- **Demo UI:** `Gradio` or `Streamlit` (side-by-side image preview, extracted JSON, reconciliation badge, latency display).

---

## 5. Proposed Repository Structure (Agent Blueprint)

```text
InvoiceVLM-IDP/
├── configs/
│   ├── train_qlora_3b.yaml       # Hyperparameters, LoRA r/alpha, target modules
│   └── eval_config.yaml          # Model endpoints, tolerance epsilon, splits
├── data/                         # Git-ignored raw & processed data
│   ├── raw/
│   └── processed/                # train.jsonl, val.jsonl, test_*.jsonl
├── src/
│   ├── schemas/
│   │   └── invoice.py            # Canonical Pydantic models
│   ├── data/
│   │   ├── convert_docile.py     # DocILE → Canonical JSONL
│   │   ├── convert_fatura.py     # FATURA2 → Canonical JSONL
│   │   ├── convert_drew_bench.py # drew-ipp benchmark → Canonical JSONL
│   │   ├── dedup_and_split.py    # Perceptual hashing & leakage check
│   │   └── preprocess_image.py   # PDF rasterization, resize, rotation
│   ├── training/
│   │   ├── dataset.py            # VLM chat-template collation
│   │   └── train_qlora.py        # Reproducible QLoRA training script
│   ├── validation/
│   │   └── reconciler.py         # Deterministic accounting invariant checks
│   ├── eval/
│   │   ├── metrics.py            # JSON valid, Field F1, Line-Item F1, ANLS
│   │   ├── run_benchmark.py      # Evaluate baseline vs fine-tuned vs API
│   │   └── error_analysis.py     # Categorize failures & export Markdown report
│   ├── api/
│   │   ├── main.py               # FastAPI service (/extract, /health, /metrics)
│   │   └── inference.py          # Unified inference wrapper (HF / vLLM / API)
│   └── ui/
│       └── app.py                # Gradio/Streamlit interactive demo
├── tests/
│   ├── test_schema.py
│   ├── test_reconciler.py
│   └── test_metrics.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 6. Model Training & Evaluation Plan

### 6.1. Training Configuration (Baseline QLoRA)
- **Base Model:** `Qwen/Qwen2.5-VL-3B-Instruct` (fits comfortably on 16GB–24GB VRAM; easy upgrade path to `7B` if GPU permits).
- **Quantization:** 4-bit NF4 (`bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=bfloat16`).
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target all linear attention & MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Image Resolution Cap:** Cap `max_pixels` carefully (e.g., `1024 * 28 * 28` or `1280 * 28 * 28`) to prevent OOM while keeping small table digits readable.
- **Optimization:** `lr=2e-4` (cosine schedule, 5% warmup), gradient accumulation to reach effective batch size `16`, `2–3` epochs.
- **System Prompt:** Fixed concise prompt enforcing JSON-only output matching `InvoiceExtraction` schema with `null` for missing fields.

### 6.2. Comparative Benchmark Matrix
Every run **must** populate this exact table in `reports/benchmark_results.md`:
1. **Zero-shot Base VLM:** `Qwen2.5-VL-3B-Instruct` (no fine-tuning).
2. **Fine-tuned VLM (Ours):** `Qwen2.5-VL-3B-Instruct` + QLoRA Adapter.
3. **Commercial API Reference:** e.g., `Gemini 2.5 Flash` or `GPT-4o-mini` (using same prompt & schema).
4. **Ablation:** Fine-tuned VLM **with vs. without** Financial Reconciliation flag/fallback.

Evaluated across 3 splits:
- `test_seen` (same template distribution as train)
- `test_unseen` (DocILE zero-shot layout + FATURA2 held-out templates)
- `test_hard` (`drew-ipp/invoice-extraction-benchmark`)

---

## 7. Implementation Milestones (For Antigravity Execution)

| Phase | Deliverables | Acceptance Criteria (Done When...) |
| :--- | :--- | :--- |
| **Phase 1: Foundation & Contracts** | Repo scaffold, `src/schemas/invoice.py`, `src/validation/reconciler.py`, `tests/` | `pytest tests/` passes 100%; schema and reconciliation math handle `null`, discounts, shipping, and rounding errors cleanly. |
| **Phase 2: Data Pipeline** | Converters for `DocILE`, `FATURA2`, `drew-ipp`; `dedup_and_split.py`; sample sanity checker | JSONL files generated with zero train/test `phash` overlap; random 10 samples inspected and verified visually against target JSON. |
| **Phase 3: Eval Harness & Baselines** | `src/eval/metrics.py`, `run_benchmark.py`; baseline scores for Zero-shot Qwen2.5-VL-3B & API | Benchmark script runs end-to-end on a 50-sample smoke subset and exports Markdown/JSON report. |
| **Phase 4: QLoRA Fine-Tuning** | `train_qlora.py`, `configs/train_qlora_3b.yaml`, loss/eval logging | Training converges cleanly without OOM; fine-tuned adapter beats Zero-shot baseline on `test_unseen` and `JSON Validity`. |
| **Phase 5: Serving, UI & Docs** | `src/api/main.py`, `Dockerfile`, `src/ui/app.py`, `error_analysis.py`, polished `README.md` | `docker-compose up` serves `/extract` returning JSON + reconciliation flags; README includes final benchmark table, latency/cost analysis, and architecture diagram. |

---

## 8. Working Agreements for Coding Agent (Antigravity)

When executing tasks from this PRD, the agent should follow these rules:
1. **Work Phase-by-Phase:** Do not generate Phase 4 training scripts until Phase 1 tests pass and Phase 2 data format is confirmed.
2. **Contract First:** Always import `InvoiceExtraction` and `LineItem` from `src/schemas/invoice.py`—never duplicate JSON field definitions across scripts.
3. **Fail Loudly on Data Leakage:** `dedup_and_split.py` must raise an assertion error if duplicate perceptual hashes cross between `train` and any `test_*` split.
4. **Hardware Awareness:** Keep batch sizes, `max_pixels`, and quantization configurable via YAML so code runs identically on local dev (smoke test) and cloud GPU (full training).
5. **Reproducibility:** Seed Python, NumPy, and PyTorch (`seed=42`) in all data-splitting and training scripts.