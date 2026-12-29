# Benchmark Results — `gemini_3_5_flash_lite`

- **Backend:** `gemini_free`
- **Model:** `gemini-3.5-flash-lite`
- **Served `model_version`(s):** `gemini-3.5-flash-lite`
- **Seed:** `42` | **Limit per split:** `50`

## Split Summary

| Split | n | Raw JSON | Repaired JSON | Header F1 | Header ANLS | Line-Item F1 | Recon Pass | Error-Catch P / R | Latency (med / p95 ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | 50 | 100.0% | 100.0% | 0.9868 | 1.0000 | 0.9971 | 26.0% | 13.5% / 55.6% | 7138.3 / 12914.5 |
| `test_unseen` | 50 | 100.0% | 100.0% | 0.9665 | 0.9971 | 1.0000 | 24.0% | 36.8% / 100.0% | 6282.1 / 17507.1 |
| `test_unseen_real` | 50 | 100.0% | 100.0% | 0.8000 | 0.9330 | 0.5843 | 84.0% | 100.0% / 17.0% | 6263.3 / 20610.0 |

> **Note (Option 1 dataset caveat):** `total_balance_check` and Reconciliation Ablation (`needs_review`) are valid on `DocILE` (`test_unseen_real`). On `FATURA2` (`test_seen`, `test_unseen`), upstream synthetic `TOTAL` values contradict `subtotal + tax - discount` on the rendered images (`0/501` pass), so report only extraction metrics, `line_sum_check`, and `line_math_check` for `FATURA2`.

## Reconciliation Checks & `needs_review` Confusion Matrix

| Split | `line_sum_check` (P/F/S) | `total_balance_check` (P/F/S) | `line_math_check` (P/F/S) | TP | FP | FN | TN | Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_seen` | 17/24/9 | 0/13/37 | 41/0/9 | 5 | 32 | 4 | 9 | 74.0% |
| `test_unseen` | 12/13/25 | 0/25/25 | 25/0/25 | 14 | 24 | 0 | 12 | 76.0% |
| `test_unseen_real` | 38/7/5 | 10/2/38 | 21/2/27 | 8 | 0 | 39 | 3 | 16.0% |

## Per-Field Header F1

| Field | `test_seen` | `test_unseen` | `test_unseen_real` |
| :--- | :---: | :---: | :---: |
| `vendor_name` | 0.9429 | 1.0000 | 0.6364 |
| `vendor_tax_id` | 1.0000 | 0.6757 | 0.8696 |
| `invoice_number` | 1.0000 | 1.0000 | 0.9333 |
| `invoice_date` | 1.0000 | 1.0000 | 0.9184 |
| `due_date` | 1.0000 | 1.0000 | 0.8889 |
| `currency` | 1.0000 | 1.0000 | 0.8537 |
| `subtotal` | 1.0000 | 1.0000 | 0.3889 |
| `discount_amount` | 1.0000 | 1.0000 | 0.0000 |
| `shipping_amount` | 0.0000 | 0.0000 | 0.0000 |
| `tax_amount` | 0.8667 | 0.9615 | 0.6000 |
| `total_amount` | 1.0000 | 1.0000 | 0.9000 |
