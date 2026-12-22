# Benchmark Results — `InvoiceVLM-IDP` (Checkpoint 3 Locked Baselines)

- **Evaluation protocol:** Identical canonical prompt ([src/api/prompts.py](../src/api/prompts.py)), Pydantic schema ([src/schemas/invoice.py](../src/schemas/invoice.py)), `seed=42`, stratified `n=50` samples per split (`150` total invoices).
- **Zero-shot Baseline:** `Qwen/Qwen3-VL-4B-Instruct:zero-shot` on Google Colab T4 (`4-bit NF4`, `dtype=torch.float16`, `sdpa`, `max_pixels=589824`, `max_new_tokens=1536`). Raw report: [benchmark_zeroshot_qwen3_vl_4b_n50.md](benchmark_zeroshot_qwen3_vl_4b_n50.md) | [JSON](benchmark_zeroshot_qwen3_vl_4b_n50.json).
- **Commercial Free-Tier Reference:** `gemini-3.5-flash-lite` (API-returned `model_version=gemini-3.5-flash-lite`, `max_output_tokens=4096`). Raw report: [benchmark_gemini_3_5_flash_lite_n50.md](benchmark_gemini_3_5_flash_lite_n50.md) | [JSON](benchmark_gemini_3_5_flash_lite_n50.json).

---

## 1. Master Comparison Table (`n = 50` / split)

| Split | Model | Raw JSON | Repaired JSON | Header F1 | Header ANLS | Line-Item F1 | Recon Pass | Latency (med / p95 ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | Zero-shot `Qwen3-VL-4B` | 100.0% | 100.0% | 0.9085 | 0.9917 | 0.9133 | 18.0% | 25,244.5 / 33,729.1 |
| `test_seen` | Fine-tuned `Qwen3-VL-4B` QLoRA | *TBD — Phase 4* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `test_seen` | `Gemini 3.5 Flash-Lite` | 100.0% | 100.0% | 0.9868 | 1.0000 | 0.9971 | 74.0% | 7,138.3 / 12,914.5 |
| `test_unseen` | Zero-shot `Qwen3-VL-4B` | 100.0% | 100.0% | 0.8928 | 0.9656 | 0.9779 | 24.0% | 24,361.9 / 33,116.9 |
| `test_unseen` | Fine-tuned `Qwen3-VL-4B` QLoRA | *TBD — Phase 4* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `test_unseen` | `Gemini 3.5 Flash-Lite` | 100.0% | 100.0% | 0.9665 | 0.9971 | 1.0000 | 50.0% | 6,282.1 / 17,507.1 |
| `test_unseen_real` | Zero-shot `Qwen3-VL-4B` | 98.0% | 98.0% | 0.5077 | 0.7410 | 0.1485 | 56.0% | 19,628.7 / 61,717.1 |
| `test_unseen_real` | Fine-tuned `Qwen3-VL-4B` QLoRA | *TBD — Phase 4* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `test_unseen_real` | `Gemini 3.5 Flash-Lite` | 100.0% | 100.0% | 0.8000 | 0.9330 | 0.5843 | 88.0% | 6,263.3 / 20,610.0 |

> **Dataset caveat (Option 1):** `total_balance_check` and Reconciliation Ablation (`needs_review`) are valid **only** on `DocILE` (`test_unseen_real`). On `FATURA2` (`test_seen`, `test_unseen`), upstream synthetic `TOTAL` values contradict `subtotal + tax - discount` on the rendered images (`0/501` pass), so evaluate `FATURA2` on extraction metrics, `line_sum_check`, and `line_math_check`.

---

## 2. Reconciliation Guardrail & `needs_review` Confusion Matrix

| Split | Model | `line_sum_check` (P/F/S) | `total_balance_check` (P/F/S) | `line_math_check` (P/F/S) | TP | FP | FN | TN | Error-Catch P / R |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | Zero-shot `Qwen3-VL-4B` | 18/24/8 | 0/17/33 | 42/2/6 | 29 | 12 | 4 | 5 | 70.7% / 87.9% |
| `test_seen` | `Gemini 3.5 Flash-Lite` | 17/0/33 | 0/13/37 | 41/0/9 | 0 | 13 | 9 | 28 | 0.0% / 0.0% |
| `test_unseen` | Zero-shot `Qwen3-VL-4B` | 10/15/25 | 2/29/19 | 25/0/25 | 31 | 7 | 11 | 1 | 81.6% / 73.8% |
| `test_unseen` | `Gemini 3.5 Flash-Lite` | 12/0/38 | 0/25/25 | 25/0/25 | 12 | 13 | 2 | 23 | 48.0% / 85.7% |
| **`test_unseen_real`** | **Zero-shot `Qwen3-VL-4B`** | **19/18/12** | **12/6/31** | **14/5/30** | **22** | **0** | **28** | **0** | **100.0% / 44.0%** |
| **`test_unseen_real`** | **`Gemini 3.5 Flash-Lite`** | **21/4/25** | **10/2/38** | **21/2/27** | **6** | **0** | **41** | **3** | **100.0% / 12.8%** |

---

## 3. Per-Field Header F1 on `test_unseen_real` (`DocILE`, `n = 50`)

| Field | Zero-shot `Qwen3-VL-4B` | `Gemini 3.5 Flash-Lite` | Gap (Gemini − Zero-shot) | Fine-tuned QLoRA |
| :--- | :---: | :---: | :---: | :---: |
| `vendor_name` | 0.5679 | 0.6364 | +0.0685 | *TBD* |
| `vendor_tax_id` | 0.0833 | 0.8696 | +0.7863 | *TBD* |
| `invoice_number` | 0.6742 | 0.9333 | +0.2591 | *TBD* |
| `invoice_date` | 0.4598 | 0.9184 | +0.4586 | *TBD* |
| `due_date` | 0.3333 | 0.8889 | +0.5556 | *TBD* |
| `currency` | 0.8293 | 0.8537 | +0.0244 | *TBD* |
| `subtotal` | 0.1509 | 0.3889 | +0.2380 | *TBD* |
| `discount_amount` | 0.0000 | 0.0000 | 0.0000 | *TBD* |
| `shipping_amount` | 0.0000 | 0.0000 | 0.0000 | *TBD* |
| `tax_amount` | 0.3200 | 0.6000 | +0.2800 | *TBD* |
| `total_amount` | 0.5979 | 0.9000 | +0.3021 | *TBD* |
| **`Line-Item F1`** | **0.1485** | **0.5843** | **+0.4358** | *TBD* |

---

## 4. Key Baseline Takeaways (Pre-QLoRA)

1. **Massive real-world domain headroom for QLoRA fine-tuning:** Zero-shot `Qwen3-VL-4B` already achieves strong syntax (`98–100%` valid JSON) and decent synthetic scores (`Header F1` `0.89–0.91`, `Line-Item F1` `0.91–0.98`), but collapses on real B2B `DocILE` invoices (`Header F1=0.5077`, **`Line-Item F1=0.1485`**, `vendor_tax_id=0.0833`, `subtotal=0.1509`, `tax_amount=0.3200`).
2. **High-precision reconciliation guardrail on real invoices:** On `test_unseen_real` (`DocILE`), `reconcile_invoice()` achieves **`100.0%` Error-Catch Precision** (`0` false positives) on both baselines — flagging `44.0%` (`TP=22/50`) of Zero-shot Qwen3-VL-4B errors and `12.8%` (`TP=6/47`) of Gemini errors automatically without falsely flagging clean invoices.
3. **Zero-shot `Qwen3-VL-4B` arithmetic/hallucination weakness on `FATURA2`:** Notice `line_sum_check` failed `24/42` times on `test_seen` and `15/25` times on `test_unseen` for Zero-shot Qwen3-VL-4B (versus `0` failures for Gemini 3.5 Flash-Lite), proving it frequently predicts inconsistent `subtotal` values (`0.6757` F1 on `test_seen`).
4. **Honest latency comparison:** On free Colab T4 (`4-bit NF4`, eager greedy decode `do_sample=False`), Zero-shot `Qwen3-VL-4B` runs at `19.6–25.2s/page` median vs. `6.3–7.1s/page` for the hosted `gemini-3.5-flash-lite` API.
