# Benchmark Results — `zeroshot_qwen3_vl_4b`

- **Backend:** `hf_qlora`
- **Model:** `Qwen/Qwen3-VL-4B-Instruct`
- **Served `model_version`(s):** `Qwen/Qwen3-VL-4B-Instruct:zero-shot`
- **Seed:** `42` | **Limit per split:** `50`

## Split Summary

| Split | n | Raw JSON | Repaired JSON | Header F1 | Header ANLS | Line-Item F1 | Recon Pass | Error-Catch P / R | Latency (med / p95 ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | 50 | 100.0% | 100.0% | 0.9085 | 0.9917 | 0.9133 | 14.0% | 69.8% / 90.9% | 25244.5 / 33729.1 |
| `test_unseen` | 50 | 100.0% | 100.0% | 0.8928 | 0.9656 | 0.9779 | 24.0% | 81.6% / 73.8% | 24361.9 / 33116.9 |
| `test_unseen_real` | 50 | 100.0% | 100.0% | 0.5117 | 0.7621 | 0.1458 | 58.0% | 100.0% / 42.0% | 19628.7 / 61717.1 |

> **Note (Option 1 dataset caveat):** `total_balance_check` and Reconciliation Ablation (`needs_review`) are valid on `DocILE` (`test_unseen_real`). On `FATURA2` (`test_seen`, `test_unseen`), upstream synthetic `TOTAL` values contradict `subtotal + tax - discount` on the rendered images (`0/501` pass), so report only extraction metrics, `line_sum_check`, and `line_math_check` for `FATURA2`.

## Reconciliation Checks & `needs_review` Confusion Matrix

| Split | `line_sum_check` (P/F/S) | `total_balance_check` (P/F/S) | `line_math_check` (P/F/S) | TP | FP | FN | TN | Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | 18/26/6 | 0/17/33 | 42/2/6 | 30 | 13 | 3 | 4 | 86.0% |
| `test_unseen` | 10/15/25 | 2/29/19 | 25/0/25 | 31 | 7 | 11 | 1 | 76.0% |
| `test_unseen_real` | 19/18/13 | 13/6/31 | 15/5/30 | 21 | 0 | 29 | 0 | 42.0% |

## Per-Field Header F1

| Field | `test_seen` | `test_unseen` | `test_unseen_real` |
| :--- | :---: | :---: | :---: |
| `vendor_name` | 0.9296 | 1.0000 | 0.5610 |
| `vendor_tax_id` | 0.0000 | 0.3243 | 0.0800 |
| `invoice_number` | 0.9189 | 0.9600 | 0.6889 |
| `invoice_date` | 1.0000 | 0.9800 | 0.4773 |
| `due_date` | 0.9545 | 0.9600 | 0.4000 |
| `currency` | 1.0000 | 1.0000 | 0.8434 |
| `subtotal` | 0.6757 | 0.8276 | 0.1481 |
| `discount_amount` | 0.9655 | 1.0000 | 0.0000 |
| `shipping_amount` | 0.0000 | 0.0000 | 0.0000 |
| `tax_amount` | 0.8235 | 0.8929 | 0.3077 |
| `total_amount` | 0.9400 | 0.9400 | 0.5918 |
