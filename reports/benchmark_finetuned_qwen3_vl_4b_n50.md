# Benchmark Results — `finetuned_qwen3_vl_4b`

- **Backend:** `hf_qlora`
- **Model:** `Qwen/Qwen3-VL-4B-Instruct`
- **Served `model_version`(s):** `Qwen/Qwen3-VL-4B-Instruct+adapter:final_adapter`
- **Seed:** `42` | **Limit per split:** `50`

## Split Summary

| Split | n | Raw JSON | Repaired JSON | Header F1 | Header ANLS | Line-Item F1 | Recon Pass | Error-Catch P / R | Latency (med / p95 ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | 50 | 100.0% | 100.0% | 0.9934 | 0.9995 | 0.9971 | 18.0% | 4.9% / 100.0% | 32403.2 / 42520.4 |
| `test_unseen` | 50 | 100.0% | 100.0% | 0.9276 | 0.9855 | 0.9623 | 24.0% | 78.9% / 90.9% | 31357.3 / 41433.9 |
| `test_unseen_real` | 50 | 100.0% | 100.0% | 0.7652 | 0.8611 | 0.3992 | 52.0% | 100.0% / 52.2% | 29787.9 / 84935.5 |

> **Note (Option 1 dataset caveat):** `total_balance_check` and Reconciliation Ablation (`needs_review`) are valid on `DocILE` (`test_unseen_real`). On `FATURA2` (`test_seen`, `test_unseen`), upstream synthetic `TOTAL` values contradict `subtotal + tax - discount` on the rendered images (`0/501` pass), so report only extraction metrics, `line_sum_check`, and `line_math_check` for `FATURA2`.

## Reconciliation Checks & `needs_review` Confusion Matrix

| Split | `line_sum_check` (P/F/S) | `total_balance_check` (P/F/S) | `line_math_check` (P/F/S) | TP | FP | FN | TN | Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | 17/24/9 | 0/17/33 | 41/0/9 | 2 | 39 | 0 | 9 | 82.0% |
| `test_unseen` | 12/13/25 | 0/25/25 | 25/0/25 | 30 | 8 | 3 | 9 | 76.0% |
| `test_unseen_real` | 25/23/2 | 0/0/50 | 12/8/30 | 24 | 0 | 22 | 4 | 48.0% |

## Per-Field Header F1

| Field | `test_seen` | `test_unseen` | `test_unseen_real` |
| :--- | :---: | :---: | :---: |
| `vendor_name` | 1.0000 | 0.7400 | 0.6000 |
| `vendor_tax_id` | 1.0000 | 0.6216 | 0.7000 |
| `invoice_number` | 0.9730 | 0.9800 | 0.8090 |
| `invoice_date` | 1.0000 | 1.0000 | 0.7789 |
| `due_date` | 1.0000 | 1.0000 | 0.6250 |
| `currency` | 1.0000 | 1.0000 | 1.0000 |
| `subtotal` | 1.0000 | 1.0000 | 0.2500 |
| `discount_amount` | 1.0000 | 1.0000 | 0.0000 |
| `shipping_amount` | 0.0000 | 0.0000 | 0.0000 |
| `tax_amount` | 1.0000 | 1.0000 | 0.5714 |
| `total_amount` | 0.9800 | 1.0000 | 0.7800 |
