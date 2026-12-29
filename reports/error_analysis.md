# Deep Error Analysis — `InvoiceVLM-IDP` (Checkpoint 4, Post-P0)

> **Privacy & Copyright Compliance:** Zero raw PII, real vendor names, real tax IDs, real invoice numbers, or copyrighted `DocILE` images appear in this report. `DocILE` case studies use redacted identifiers (`[VENDOR_*]`, `[TAX_ID_REDACTED]`, `[INV_REDACTED]`) while preserving exact numerical/structural diffs. `FATURA2` examples use synthetic Faker data.

- **Automated analyzer:** [src/eval/error_analysis.py](../src/eval/error_analysis.py) (`uv run python -m src.eval.error_analysis --output-json outputs/reports/error_analysis_summary.json`).
- **Scope:** `150` paired invoices (`n=50` stratified per split across `test_seen`, `test_unseen`, `test_unseen_real`, `seed=42`) evaluated across Zero-shot `Qwen3-VL-4B`, Fine-tuned `Qwen3-VL-4B` QLoRA, and `Gemini 3.5 Flash-Lite`, **plus** 2 dedicated non-heuristic tracks (25 manually audited real `DocILE` failures + 12 real unseen 2–3 page `DocILE` PDFs). Re-scored identically (`fresh_calls=0`) after the two error-driven P0 fixes in [normalizer.py](../src/schemas/normalizer.py) and [reconciler.py](../src/validation/reconciler.py). *(Methodological note: this is a post-hoc re-scoring of frozen raw outputs motivated by test error inspection; strictly zero-peeking Pre-P0 locked numbers are preserved in [benchmark_results.md](benchmark_results.md#2-error-driven-p0-post-processing-ablation-zero-gpu-zero-retraining), and fallback reconciler Precision should be re-confirmed on untouched unseen invoices.)*

---

## 1. Quantitative Error Taxonomy (6 Automated Buckets + 2 Dedicated Tracks)

### 1.1 Six Automated Error Buckets (`n = 50` / split, Post-P0; samples may hit multiple buckets)

| Split | Model | Error Samples | `json_malformed` | `header_field_drift` | `date_or_currency_format_drift` | `line_item_omission_or_hallucination` | `line_item_math_or_column_shift` | `tax_inclusive_or_discount_ambiguity` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | Zero-shot `Qwen3-VL-4B` | 33/50 | 0 | 29 | 1 | 6 | 2 | 24 |
| `test_seen` | **Fine-tuned QLoRA** | **2/50** | 0 | **1** | **0** | **1** | **0** | **0** |
| `test_seen` | `Gemini 3.5 Flash-Lite` | 9/50 | 0 | 8 | 0 | 1 | 0 | 4 |
| `test_unseen` | Zero-shot `Qwen3-VL-4B` | 42/50 | 0 | 40 | 2 | 1 | 3 | 13 |
| `test_unseen` | **Fine-tuned QLoRA** | **33/50** | 0 | **28** | **0** | **0** | 6 | **0** |
| `test_unseen` | `Gemini 3.5 Flash-Lite` | 14/50 | 0 | 14 | 0 | 0 | 0 | 2 |
| `test_unseen_real` | Zero-shot `Qwen3-VL-4B` | 50/50 | **0** | 50 | 34 | 37 | 18 | 29 |
| `test_unseen_real` | **Fine-tuned QLoRA** | **46/50** | **0** *(was 2)* | **35** | **15** | **26** | 20 | **7** |
| `test_unseen_real` | `Gemini 3.5 Flash-Lite` | 47/50 | 0 | 38 | 16 | 30 | 11 | 25 |

**Key signal:** After P0, **every model on every split achieves `0` `json_malformed` errors (`100.0%` valid JSON)**. On `test_unseen_real`, Fine-tuned QLoRA achieves **fewer** errors than `Gemini 3.5 Flash-Lite` in 4 of the 5 remaining buckets (`header_field_drift` 35 vs 38, `date_or_currency_format_drift` 15 vs 16, `line_item_omission_or_hallucination` 26 vs 30, `tax_inclusive_or_discount_ambiguity` 7 vs 25). The entire remaining `Line-Item F1` gap (`0.3992` vs `0.5843`) concentrates in **`line_item_math_or_column_shift` (`20` vs `11`)**.

### 1.2 Per-Field Header F1 Breakdown (All Splits, Fine-tuned QLoRA, Post-P0)

| Field | `test_seen` | `test_unseen` | `test_unseen_real` (ZS → FT → GEM) |
| :--- | :---: | :---: | :---: |
| `vendor_name` | 1.0000 | 0.7400 | 0.5679 → 0.6000 → 0.6364 |
| `vendor_tax_id` | 1.0000 | 0.6216 | 0.0833 → **0.7000** → 0.8696 |
| `invoice_number` | 0.9730 | 0.9800 | 0.6742 → **0.8090** → 0.9333 |
| `invoice_date` | 1.0000 | 1.0000 | 0.4598 → **0.7789** → 0.9184 |
| `due_date` | 1.0000 | 1.0000 | 0.3333 → **0.6250** → 0.8889 |
| `currency` | 1.0000 | 1.0000 | 0.8293 → **1.0000** → 0.8537 |
| `subtotal` | 1.0000 | 1.0000 | 0.1509 → 0.2500 → 0.3889 |
| `discount_amount` | 1.0000 | 1.0000 | 0.0000 → 0.0000 → 0.0000 |
| `shipping_amount` | 0.0000 | 0.0000 | 0.0000 → 0.0000 → 0.0000 |
| `tax_amount` | 1.0000 | 1.0000 | 0.3200 → **0.5714** → 0.6000 |
| `total_amount` | 0.9800 | 1.0000 | 0.5979 → **0.7800** → 0.9000 |
| **`Line-Item F1`** | **0.9971** | **0.9623** | 0.1458 → **0.3992** → 0.5843 |

### 1.3 Dedicated Track 1: `synthetic_to_real_domain_gap` (25 Manually Audited `DocILE` Failures)

Manual audit of the first **25** Fine-tuned QLoRA failures in `test_unseen_real` (no heuristics):

| Domain-Gap Subtype | Count (/25) | Share | Concrete Pattern Observed |
| :--- | :---: | :---: | :--- |
| `column_mapping_or_null_prior` | 4 | 16% | Drops `subtotal`, `tax_amount`, `quantity`, or `unit_price` to `null` (or shifts row columns) following sparse `DocILE` train priors. |
| `ocr_digit_or_date_noise` | 4 | 16% | Single-digit/character confusion on blurry scans (e.g., `1999-01-08` vs `1999-01-18`, `34569.00` vs `34669.00`, `455.00` vs `465.00`). |
| `annotation_span_or_missing_gt` | 4 | 16% | Model extracts a valid printed field absent in GT, or GT contains an upstream OCR typo (`up=25000` when `amount=25.00` and model correctly read `25.000`). |
| `non_standard_layout_extra_rows` | 3 | 12% | Non-table blocks / subtotal / payment-received rows emitted as extra `line_items` (e.g., `gt=1, ft=3` or `gt=4, ft=7`). |
| `scan_low_contrast_omission` | 3 | 12% | Missed `vendor_name` / `invoice_date` / `vendor_tax_id` on low-contrast stamps, logos, or skewed headers. |
| `line_table_omission_or_span` | 2 | 8% | Missed 1–2 rows in dense multi-row tables (`gt=9, ft=7`; `gt=3, ft=2`). |
| `non_standard_layout_summary_pick` | 2 | 8% | Selected a wrong summary number (e.g., prior balance / subtotal) as `total_amount`. |
| `accounting_token_notation` *(resolved P0)* | 1 | 4% | `'NA'` monetary placeholder (plus `'26.10CR'` in the full `n=50` set) — **now normalized cleanly (`100.0%` valid JSON)**. |
| `eu_decimal_or_column_shift` | 1 | 4% | European thousands dot ambiguity (`130.000` vs `130000`) plus shifted `unit_price` (`208.00`). |
| `tax_inclusive_net_vs_gross` | 1 | 4% | Model emitted gross unit price/amount (`6.52`/`6.54`) where `DocILE` GT annotated net (`6.24`). |
| **Total manually tagged** | **25** | **100%** | |

### 1.4 Dedicated Track 2: `multipage_page_break_error` (12 Real Unseen 2–3 Page `DocILE` PDFs)

From `241` eligible unseen-cluster 2–3 page `DocILE` invoice PDFs (`line_item_extractions` spanning `≥ 2` pages), a deterministic sample of **12 PDFs** (`seed=42`) was run through real `rasterize_document()` → per-page extraction slicing → `merge_pages()` → `reconcile_invoice()`, plus a controlled **continuation-page row-drop stress test**:

- **Rasterization & deterministic merge fidelity:** **`12 / 12` clean** (`totals_lost=0`, `header_drift=0`, `line_count_mismatch=0`).
- **Sparse annotation reality:** `5 / 12` PDFs yielded `0` line items after strict `parse_docile_annotation()` (missing description or amount in raw `DocILE`).
- **Clean reconciliation (post-P0):** `7 / 12` passed (`needs_review=False`); `5 / 12` flagged due to upstream `DocILE` rounding/total inconsistencies or missing `total_amount`.
- **Continuation-page row-drop stress test (before P0 → after P0):**
  - `caught` (`needs_review=True`): `4 / 12` → **`7 / 12`** (**+3** multi-page documents caught automatically by the new `subtotal=None` fallback!).
  - `skipped_null`: `8 / 12` → **`4 / 12`** (`-50%` blindspots!).
  - `missed` (checked and silently passed): `1 / 12` *(offsetting missing item + tax ambiguity)*.

---

## 2. Zero-Shot vs. Fine-Tuned Delta & Regression Audit (Post-P0)

Paired sample-level comparison on identical `id`s (`n=50` per split, `seed=42`):

| Split | `fixed_full` | `improved_partial` | `unchanged_clean` | `unchanged_error` | `regressed` | Net Positive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_seen`** | **31** | **2** | 17 | 0 | **0** | **33 improved / 0 regressed** |
| **`test_unseen`** | **10** | **3** | 7 | 15 | **15** | **13 improved / 15 regressed** *(see note)* |
| **`test_unseen_real`** | **4** | **43** | 0 | 1 | **2** *(was 3)* | **47 improved (94%) / 2 regressed** |

**Honest regression analysis:**
1. **Why `test_unseen` shows 15 regressions:** **All `13 / 13` `vendor_name` regressions** are the exact same 1-character typo on synthetic **`template_10`**: `'Mclean-Cochran'` → `'Mclean-Cocharan'` (`ANLS` stays **`0.9827`**!). Because `FATURA2` reuses one synthetic company name across every invoice of a template, one tiny spelling slip multiplies into 13 sample-level regressions. The minor `Line-Item F1` dip (`0.9779 → 0.9623`) stems from 8 partial line-item mismatches (concentrated on `template_02` continuation rows).
2. **Why `test_unseen_real` dropped from 3 → 2 minor regressions:** The previously severe regression (`docile_d610036c3d6b4fc3aa37a82e`, `0.308 → 0.0` due to `'26.10CR'`) is **eliminated** by the P0 normalizer fix.
3. **Hidden prior shift (`subtotal=null`):** QLoRA predicts `subtotal=null` aggressively when `subtotal` *is* printed (`P=1.00`, `R=0.14`) — now mitigated at reconciliation time by the P0 fallback, though still worth rebalancing in training data v2.

---

## 3. Reconciliation Guardrail Confusion Matrix & FP/FN Root Causes (Post-P0)

| Split | Model | TP | FP | FN | TN | Error-Catch P / R | FP Root Causes | FN Root Causes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `test_seen` | Zero-shot | 30 | 13 | 3 | 4 | 69.8% / 90.9% | `fatura2_upstream_total_bug`: 12; `other_fp`: 1 | `line_item_drift_unverified`: 2; `skipped_null`: 1 |
| `test_seen` | Fine-tuned | 2 | 39 | 0 | 9 | 4.9% / 100.0% | `fatura2_upstream_total_bug`: 17; `other_fp` *(total fallback)*: 22 | *(none)* |
| `test_seen` | Gemini | 5 | 32 | 4 | 9 | 13.5% / 55.6% | `fatura2_upstream_total_bug`: 13; `other_fp` *(total fallback)*: 19 | `offsetting_math`: 4 |
| `test_unseen` | Zero-shot | 31 | 7 | 11 | 1 | 81.6% / 73.8% | `fatura2_upstream_total_bug`: 7 | `semantic_header_only`: 9; `offsetting_math`: 2 |
| `test_unseen` | Fine-tuned | 30 | 8 | 3 | 9 | 78.9% / 90.9% | `fatura2_upstream_total_bug`: 8 | `semantic_header_only`: 3 |
| `test_unseen` | Gemini | 14 | 24 | 0 | 12 | 36.8% / 100.0% | `fatura2_upstream_total_bug`: 13; `other_fp` *(total fallback)*: 11 | *(none)* |
| **`test_unseen_real`** | Zero-shot | 21 | **0** | 29 | 0 | **100.0%** / 42.0% | *(none)* | `line_item_drift_unverified`: 18; `skipped_null`: 7; `offsetting_math`: 4 |
| **`test_unseen_real`** | **Fine-tuned** | **24** | **0** | **22** | **4** | **100.0% / 52.2%** | *(none)* | `line_item_drift_unverified`: 13; `semantic_header_only`: 6; **`skipped_null`: 2 (was 30!)**; `offsetting_math`: 1 |
| **`test_unseen_real`** | Gemini | 8 | **0** | 39 | 3 | **100.0%** / 17.0% | *(none)* | `line_item_drift_unverified`: 26; `offsetting_math`: 8; `semantic_header_only`: 3; `skipped_null`: 2 |

- **Biggest P0 win:** On real `DocILE` invoices (`test_unseen_real`), `skipped_null_subtotal_or_line_fields` collapsed from **`30 → 2` (`-93.3%`)**, driving Fine-tuned Error-Catch Recall from **`21.7% → 52.2%`** (`TP=10 → 24`) while preserving **`100.0%` Precision (`0` false positives)**.
- **Note on `FATURA2` `other_fp`:** Because `FATURA2`'s synthetic `TOTAL` is inconsistent on rendered images (`0/501`), the new `subtotal=None` fallback check against `total_amount` flags clean `FATURA2` extractions too — confirming again why reconciliation ablation must be evaluated strictly on real `DocILE` invoices.

---

## 4. Qualitative Case Studies (10 Anonymized / Synthetic Cases)

### Case 1 — Valid JSON Rejected by Literal `'NA'` *(Resolved by P0)*
- **Doc:** `docile_c3fb1ae263a34aab94da6f6e` (redacted `DocILE`).
- **Before P0:** Zero-shot and Fine-tuned both returned syntactically valid JSON with `line_items[].amount = "NA"`, rejected by `parse_decimal()` (`score = 0.0`).
- **After P0:** `'NA'` maps cleanly to `None`; valid JSON parsed and scored properly (**`100.0%` JSON validity**).
- **Root Cause:** Boundary parser missing literal `'NA'`/`'nil'` null tokens.

### Case 2 — Credit Suffix `'26.10CR'` Severe Regression *(Resolved by P0)*
- **Doc:** `docile_d610036c3d6b4fc3aa37a82e` (redacted `DocILE`).
- **Before P0:** Valid JSON (`610` chars), printed credit `"26.10CR"` rejected (`ZS 0.308 → FT 0.000`, worst regression).
- **After P0:** Trailing `CR` parsed as `Decimal("-26.10")`; severe parse regression completely eliminated.
- **Root Cause:** Real B2B accounting convention uses trailing `CR` for credits.

### Case 3 — Major QLoRA Win: Complete Recovery from Zero-Shot Collapse (`top_fixed`)
- **Doc:** `docile_f7fd10ed75fe4a9290d4c443` (redacted `DocILE`, `ZS 0.000 → FT 0.875`).
- **Zero-shot:** Collapsed completely (`score = 0.000`).
- **Fine-tuned:** Recovered accurate `currency`, dates, totals, and line items (`score = 0.875`).
- **Root Cause (ZS):** 4B base model struggled with schema alignment on dense non-standard B2B layout without domain fine-tuning.

### Case 4 — `FATURA2` `subtotal` Hallucination Eliminated (`tax_inclusive_or_discount_ambiguity` fixed)
- **Doc:** `fatura2_Template4_Instance194` (synthetic `FATURA2`, `ZS 0.500 → FT 1.000`).
- **Zero-shot:** Miscomputed `subtotal`, failing `line_sum_check`.
- **Fine-tuned:** Exact match across every header field and line item (`1.000`), `line_math_check = passed`.

### Case 5 — `template_10` 1-Character Spelling Regression (`header_field_drift`)
- **Doc:** `fatura2_Template10_Instance198` (synthetic `FATURA2` — representative of **all 13** `test_unseen` `vendor_name` regressions).
- **GT / Zero-shot:** `"Mclean-Cochran"` | **Fine-tuned:** `"Mclean-Cocharan"` (`ANLS = 0.923`; split `vendor_name ANLS = 0.9827`).
- **Reconciler Verdict:** `FN` (`semantic_header_only_error`).
- **Concrete Fix (P2):** Diversify synthetic vendor names or early-stop at step 500 (lowest `eval_loss = 0.0772`).

### Case 6 — `subtotal=null` Blindspot Turned into Caught `TP` *(Resolved by P0)*
- **Doc:** `docile_34fe381b6950405f85877cce` (redacted `DocILE`).
- **GT:** `subtotal = 973.00`, `4` items | **Fine-tuned:** `subtotal = None`, `7` items (3 extra rows).
- **Before P0:** `total_balance_check = skipped` → silent `FN`.
- **After P0:** Fallback `line_sum_check` compares adjusted line sum against `total_amount` → **flagged `TP` (`needs_review = True`)**.

### Case 7 — EU Thousands Separator & Column Shift (`line_item_math_or_column_shift`)
- **Doc:** `docile_adcf240913504cc4a807808f` (redacted `DocILE`).
- **GT:** `li[0]`: `qty = 130.000`, `unit_price = None`, `amount = 864.50`, `total_amount = 5187.00`.
- **Fine-tuned:** `li[0]`: `qty = 130000`, `unit_price = 208.00`, `amount = 864.50`, `total_amount = 624.00`.
- **Reconciler Verdict:** `line_math_check = failed` → **Caught `TP`**.
- **Concrete Fix (P1):** Higher `max_pixels` on larger GPU (`L4`/`A100`) + unfreezing vision-language projector/merger.

### Case 8 — Single-Digit OCR Error on Blurry Scan (`ocr_digit_or_date_noise`)
- **Doc:** `docile_930ba1223d3f45a5a577ac43` (redacted `DocILE`).
- **GT:** `li[0].amount = 34569.00` | **Fine-tuned:** `li[0].amount = 34669.00` (`5 → 6`, off by `100.00`).
- **Concrete Fix (P1):** Higher-resolution image tiles / higher `max_pixels` budget beyond T4's `589,824` px cap.

### Case 9 — Net vs. Gross Tax-Inclusive Ambiguity (`tax_inclusive_or_discount_ambiguity`)
- **Doc:** `docile_7046b41705304c2f96917aa8` (redacted `DocILE`).
- **GT:** `subtotal = 168.03`, `tax_amount = 7.56`, `total_amount = 175.59`, `li[0].amount = 6.24` (net).
- **Fine-tuned:** `subtotal = None`, `tax_amount = 67.50`, `total_amount = 175.50`, `li[0]`: `unit_price = 6.54`, `amount = 6.52` (gross).
- **Concrete Fix (P1):** Explicit net-vs-gross preference rule in `SYSTEM_PROMPT`.

### Case 10 — Multi-Page PDF Boundary Row Drop (`multipage_page_break_error`)
- **Doc:** `docile_253e267f5d2a4e2ab50f524b` (3-page unseen `DocILE` PDF, `20` line items across pages).
- **Clean Merge:** `rasterize_document()` → `3` pages → `merge_pages()` preserved `20/20` items, header, and totals (`totals_lost=False`, `header_drift=False`).
- **After P0:** Row-drop detection across the 12-PDF stress set improved from **`4 / 12 → 7 / 12`**, cutting `skipped_null` in half (`8 → 4`).

---

## 5. Data-Backed Next-Iteration Roadmap

| Priority | Status | Action | Evidence / Measured Impact |
| :---: | :---: | :--- | :--- |
| **P0** | ✅ **Done** | Map `'NA'`/`'nil'` → `None` & trailing `'CR'` → negative `Decimal` in `normalizer.py` | Valid JSON **`96.0% → 100.0%`**, eliminated worst regression (`docile_d610036c...`). |
| **P0** | ✅ **Done** | Add `subtotal=None` fallback `line_sum_check` vs `total_amount` in `reconciler.py` | Error-Catch Recall **`21.7% → 52.2%`** at **`100.0%` Precision** (`skipped_null` FN `30 → 2`); multi-page catch `4/12 → 7/12`. |
| **P1** | Planned | Rebalance `train.jsonl` with higher share of complete-`subtotal` / `tax_amount` / `qty` `DocILE` invoices + explicit net-vs-gross prompt rule | Targets `subtotal` recall (`0.14`) and `tax_inclusive_or_discount_ambiguity` (`7/50`). |
| **P1** | Planned | Raise `max_pixels` (e.g., `1,003,520` on L4/A100) + LoRA on **vision projector/merger** | Targets `line_item_math_or_column_shift` (**`20/50`** vs `11/50` Gemini) — largest remaining gap (`Line-Item F1 0.3992 → >0.55`). |
| **P2** | Planned | Select best `eval_loss` checkpoint (step 500) + broader synthetic vendor names + larger `n=250–300` eval | Targets `template_10` typo (`13` sample regressions) and tighter confidence intervals. |
| **P2** | Planned | Controlled A/B scale-up from `Qwen3-VL-4B-Instruct` → `Qwen3-VL-8B-Instruct` (paired with P1 data rebalancing & early stopping) | Targets complex layouts, multilingual diacritics, and net-vs-gross reasoning after resolution & projector gains are isolated. |
| **P2** | Planned | Optimize serving stack (`vLLM` / `AWQ` / continuous batching) beyond free Colab T4 | Targets `4.7×` latency gap (`29.8s` T4 vs `6.3s` Gemini API). |

### 5.1 Scaling Trade-Offs on Higher-VRAM GPUs (`L4 24GB` / `A100 40GB+`)

When additional GPU VRAM becomes available, increasing parameter count (`4B → 8B`) is only **one** of three levers — and usually **not** the highest-ROI first step. In recommended A/B order:

1. **Raise image resolution (`max_pixels`: `589,824 → 1M–2M` px) — *highest ROI first step*:** On free T4 (`16 GB`), scans are capped at `589,824` px (~`768×768`) to avoid backward OOM, which blurs small decimals and handwritten/curved receipt digits (`ocr_digit_or_date_noise`). Raising `max_pixels` improves fine-grained digit accuracy even while keeping the `4B` model.
2. **Unfreeze vision-language projector/merger LoRA + `bf16` + `FlashAttention-2`:** Directly targets `line_item_math_or_column_shift` (`20/50` vs `11/50` Gemini — the single largest remaining `Line-Item F1` gap) while providing more stable gradients and lower activation overhead than T4 `fp16` + `sdpa`.
3. **Scale base model size (`Qwen/Qwen3-VL-4B-Instruct` → `Qwen/Qwen3-VL-8B-Instruct`):** Improves robustness on complex layouts, multilingual diacritics, and net-vs-gross ambiguity — *with two practical caveats:*
   - **Overfitting risk on small train sets (`train=2,276`):** Even the `4B` model reached its lowest `eval_loss` at step `500` (`0.0772`) and absorbed `DocILE`'s `subtotal=null` prior. Pair any `8B` run with P1 data rebalancing and early stopping.
   - **Inference latency & VRAM trade-off:** `8B` is typically ~`1.7–2×` slower and heavier to serve than `4B`. In production, a high-resolution `4B` (`max_pixels >= 1M`) + projector LoRA + optimized serving (`vLLM`) often sits higher on the accuracy/latency Pareto frontier than a low-resolution `8B`.
