# Implementation Plan: `InvoiceVLM-IDP`

> **Spec Reference:** [SPEC.md](../SPEC.md) (v2.0, Approved 2026-12-21)  
> **Intent Reference:** [docs/intent/invoice-vlm-idp.md](../docs/intent/invoice-vlm-idp.md)  
> **Task List:** [tasks/todo.md](todo.md)

## Overview

Build `InvoiceVLM-IDP`, a \$0-budget, 2–4 week portfolio project delivering structured B2B invoice extraction via a QLoRA fine-tuned `Qwen/Qwen3-VL-4B-Instruct` model, paired with a deterministic `Decimal` Financial Reconciliation Engine, Approach 2 multi-page PDF inference merging, an honest multi-baseline evaluation harness (Zero-shot vs. Fine-tuned vs. Gemini 3.5 Flash-Lite free tier + reconciliation ablation), and a FastAPI + zero-build static HTML/CSS/JS Web UI.

## Architecture Decisions

- **Single source of truth contract:** All converters, evaluators, training collators, and API responses import `InvoiceExtraction`, `LineItem`, `CheckResult`, `ReconciliationResult`, and `ExtractionResponse` from `src/schemas/invoice.py` using Pydantic v2, `Decimal` monetary types, and Python 3.12+ idioms (`X | None`, `list[...]`).
- **Non-blocking dual-dataset ingestion:** `FATURA2` (open Zenodo/HF synthetic, 50 templates) acts as the MVP backbone so Phases 1–3 never stall waiting for approval. `DocILE` (free research token, single-page real B2B) plugs into the exact same canonical JSONL format and provides the **required** `test_unseen_real` (`250–300` curated single-page real B2B invoices, within `200–500`) real-world generalization split for the final benchmark at Checkpoint 4, with an optional `FATURA2`-only vs. `FATURA2 + DocILE train` domain-gap ablation if the token arrives early. Both pass a two-layer leakage guard (`template_id` disjoint check + `imagehash.phash` Hamming distance `<= 2`).
- **Approach 2 multi-page PDF support:** Training stays strictly single-page to protect free T4 VRAM. At inference time, `PyMuPDF` rasterizes PDFs (`DPI=200`, `MAX_PAGES=10`), each page runs through the single-page backend, `merge_pages()` applies deterministic header-first / line-item-concat / total-last merging, and `reconcile_invoice()` validates cross-page completeness.
- **T4-safe `fp16` QLoRA training:** `Qwen/Qwen3-VL-4B-Instruct` (loaded model-agnostically via `AutoModelForImageTextToText` + `AutoProcessor`) 4-bit NF4 with `bnb_4bit_compute_dtype=torch.float16`, `fp16=True`, `bf16=False`, `attn_implementation="sdpa"`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `paged_adamw_8bit`, `max_grad_norm=0.3`, `max_pixels=576*32*32`, assistant-only loss masking (`-100` on prompt/vision tokens), and periodic adapter checkpointing to HF Hub / Kaggle output.
- **Pluggable serving + zero-build UI:** FastAPI serves `GET /health`, `POST /extract`, and static `web/{index.html,styles.css,app.js}` from a single server with zero Node.js tooling. Backends (`mock_demo`, `gemini_free`, `hf_qlora`) share a unified interface so local CPU dev and automated tests run smoothly at \$0.

## Dependency Graph

```text
Task 1: uv workspace & configs
    │
    └── Task 2: Pydantic schemas & normalizer (core-contracts)
            ├── Task 3: Currency-aware reconciler (core-contracts)
            │       └── Task 4: Multi-page merger & PyMuPDF rasterizer
            │               │
            │               ▼ [Checkpoint 1: Core Contracts]
            │
            ├── Task 5: Leakage guard & deterministic splitter (data-pipeline)
            │       ├── Task 6: FATURA2 converter (data-pipeline)
            │       └── Task 7: DocILE single-page converter (non-blocking)
            │               │
            │               ▼ [Checkpoint 2: Zero-Leakage Datasets]
            │
            ├── Task 8: Evaluation metrics suite (evaluation)
            │       └── Task 9: Inference backends, prompt & baseline runner
            │               │
            │               ▼ [Checkpoint 3: Baselines Locked]
            │
            ├── Task 10: VLM chat-template collator & loss masking (training)
            │       └── Task 11: T4 fp16 QLoRA script & Kaggle/Colab notebook
            │               └── Task 12: Fine-tuned eval, ablation & error analysis
            │                       │
            │                       ▼ [Checkpoint 4: ML Core Complete]
            │
            └── Task 13: FastAPI service & integration tests (serving-ui)
                    └── Task 14: Static HTML/CSS/JS Web UI & portfolio README
                            │
                            ▼ [Checkpoint 5: Portfolio Ready]
```

## Task List (Index — details in [tasks/todo.md](todo.md))

### Phase 1: Foundation & Core Contracts
- [x] Task 1: Initialize `uv` workspace, `.gitignore`, and YAML config templates (S)
- [x] Task 2: Canonical Pydantic v2 Invoice Schemas & Boundary Normalizer — TDD (M)
- [x] Task 3: Currency-Aware Financial Reconciliation Engine — TDD (S)
- [x] Task 4: Deterministic Multi-Page PDF Merger & PyMuPDF Rasterizer — TDD (M)
- [x] **Checkpoint 1:** Core Contracts Verified

### Phase 2: Data Pipeline & Leakage Guard
- [x] Task 5: Two-Layer Leakage Guard & Deterministic Splitter — TDD (S)
- [x] Task 6: `FATURA2` Converter to Canonical JSONL (S)
- [x] Task 7: `DocILE` Single-Page B2B Converter to Canonical JSONL (`300` real `test_unseen_real` + Option 1 `cluster_resplit`) (S)
- [x] **Checkpoint 2:** Zero-Leakage Datasets Ready *(verified: `train=2276`, `val=370`, `test_seen=205`, `test_unseen=300`, `test_unseen_real=300`, 0 leakage; audited in `docs/data_pipeline_audit.md`)*

### Phase 3: Evaluation Harness & Baselines
- [x] Task 8: Evaluation Metrics Suite — JSON Validity, Field F1/ANLS, Hungarian Line-Item F1, Error-Catch P/R (S)
- [x] Task 9: Unified Inference Backends, Canonical Prompt & Baseline Benchmark Runner (M)
- [x] **Checkpoint 3:** Baselines Locked (Zero-shot Qwen3-VL-4B & Gemini 3.5 Flash-Lite Free Tier) *(n=50/split; `reports/benchmark_results.md`)*

### Phase 4: QLoRA Fine-Tuning & Comparative Evaluation
- [x] Task 10: VLM Chat-Template Dataset Collator with Assistant-Only Loss Masking (S)
- [x] Task 11: Reproducible T4 `fp16` QLoRA Training Script & Kaggle/Colab Runner Notebook (S)
- [x] Task 12: Final Benchmark (including `DocILE` `test_unseen_real`), Reconciliation Ablation & **Deep** Automated Error Analysis (`reports/error_analysis.md`) (M)
- [x] **Checkpoint 4:** ML Core Complete *(n=50/split due to free Colab T4 compute budget; `reports/benchmark_results.md` + 5-section `reports/error_analysis.md` locked)*

### Phase 5: Serving API, Static Web UI & Portfolio Docs
- [x] Task 13: FastAPI Service (`/health`, `/extract`, static mount) & Integration Tests (S)
- [x] Task 14: Zero-Build Static Web UI (`web/`) & Portfolio `README.md` (M)
- [x] **Checkpoint 5:** Portfolio Ready *(381 tests passed, ruff clean, end-to-end browser check passed on PNG & 2-page PDF at 1280×800 and 390×844)*

## Parallelization Opportunities

- **Now / During Phase 1:** User registers for the free `DocILE` research token (`docile.rossum.ai`) and prepares `FATURA2` download while we build Tasks 1–4 locally.
- **After Task 2:** Task 8 (`src/eval/metrics.py` + `tests/test_metrics.py`) only depends on `core-contracts` and can be built in parallel with Tasks 6–7 dataset converters.
- **After Task 13:** Drafting `web/` UI styling/copy and recording demo screenshots can happen while final `DocILE` / QLoRA runs finish on Kaggle/Colab.

## Risks and Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Free T4 OOM, `fp16` NaN, or session disconnect during QLoRA | High | Enforce `batch=1`, `grad_accum=8`, `max_pixels=576*32*32`, `fp16=True`, `paged_adamw_8bit`, `max_grad_norm=0.3`; run a 10–20 sample GPU smoke test before full training (lowering LR or falling back to `Qwen/Qwen2.5-VL-3B-Instruct` via a 1-line YAML change if needed); save/push checkpoints periodically. |
| `DocILE` token approval delay or converter mismatch | Medium | Run Phases 1–3 immediately on `FATURA2` while tracking `docile.rossum.ai` token approval early so `250–300` `test_unseen_real` samples are locked before Checkpoint 4; visually audit 10–15 converted `DocILE` samples immediately after running `convert_docile.py` to rule out schema-mapping errors. |
| `FATURA2` synthetic-to-real negative transfer | Medium | Report `test_unseen` (`FATURA2` held-out templates) and `test_unseen_real` (`DocILE` zero-shot layouts) separately; if `DocILE` arrives early, run an optional `FATURA2`-only vs. `FATURA2 + DocILE train` ablation (strictly disjoint `cluster_id` & `phash`) and analyze regressions honestly in `reports/error_analysis.md`. |
| Gemini 3.5 Flash-Lite Free Tier daily rate limits | Medium | Add `--limit` stratified sampling, polite retry/backoff, and per-sample JSONL caching so eval runs resume cleanly and report exact sample count `n`. |
| Reconciliation false-fails on tax-inclusive or partial invoices | Medium | Use `skipped` status when required fields are `None`, emit `tax_inclusive_lines` warning when `sum(line_items) ≈ total_amount`, and apply currency-aware `Decimal` tolerances (`USD/EUR/GBP`: `0.05`, `JPY/VND`: `100`). |

## Open Questions

None — all open decisions from `SPEC.md` v2.0 are resolved.
