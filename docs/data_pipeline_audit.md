# Báo cáo Kiểm toán Dữ liệu & Quyết định Thiết kế Pipeline (`InvoiceVLM-IDP`)

- **Dự án:** `InvoiceVLM-IDP` (v2.0)
- **Ngày:** 2026-12-22
- **Nhánh:** `feature/phase2-data-pipeline`
- **Trạng thái:** Verified & Approved — Checkpoint 2
- **Tài liệu & Mã nguồn liên quan:**
  - [SPEC.md](../SPEC.md)
  - [docs/intent/invoice-vlm-idp.md](intent/invoice-vlm-idp.md)
  - [src/data/convert_fatura.py](../src/data/convert_fatura.py)
  - [src/data/convert_docile.py](../src/data/convert_docile.py)
  - [src/data/dedup_and_split.py](../src/data/dedup_and_split.py)

---

## 1. Tóm tắt điều hành (Executive Summary)

Dự án hướng tới fine-tune QLoRA `Qwen/Qwen3-VL-4B-Instruct` (`fp16`, ngân sách \$0, GPU T4 16GB) để trích xuất hóa đơn B2B 1 trang thành JSON chuẩn hóa (`InvoiceExtraction`), kết hợp tầng kiểm toán kế toán `Decimal` (`reconcile_invoice()`) và xử lý PDF nhiều trang ở tầng inference (`merge_pages()`).

Sau khi kiểm toán toàn bộ hai bộ dữ liệu thô (`10,000` mẫu `FATURA2` tổng hợp và `5,680` tài liệu `DocILE` thực tế), chúng tôi phát hiện cả hai đều có **lỗi cấu trúc nghiêm trọng** nếu đưa thẳng vào train/eval:
- `FATURA2`: `100%` file thiếu `TABLE.text` (chỉ có bounding box), hơn `65%` mẫu bị hỏng/mất/đảo cột khi rơi vào `OTHER.text`, và **`0/501` mẫu có `total_balance_check` khớp** do lỗi sinh số `TOTAL` trên chính ảnh gốc.
- `DocILE`: split chính thức `train.json`/`val.json` bị **rò rỉ `144/204` clusters** (`116/171` trên nhóm 1 trang), `25.0%` là tài liệu nhiều trang, `947` tài liệu 1 trang là `order` (lịch phát sóng TV/radio thiếu `58.6%` mô tả dòng hàng), và tồn tại `11` bản scan near-duplicate xuyên cluster.

Vì vậy, dự án áp dụng **Phương án 1 (`DocILE-first + Clean FATURA2`)**: lọc chặt để `DocILE` 1 trang làm nòng cốt (`63.1%` train, `67.6%` val, và `100%` `test_unseen_real`), kết hợp `18` template `FATURA2` sạch đã kiểm chứng toán học (`36.9%` train, `32.4%` val, và các tập kiểm tra có kiểm soát `test_seen`/`test_unseen`). Kết quả thu được **`3,451` bản ghi sạch** trên 5 split (`train=2,276`, `val=370`, `test_seen=205`, `test_unseen=300`, `test_unseen_real=300`) với **`0` rò rỉ layout/ảnh**.

---

## 2. Tình trạng dữ liệu gốc trước khi xử lý (Pre-Processing Data Audit)

### 2.1. `FATURA2` (Synthetic Invoices)

- **Quy mô thô:** `10,000` file JSON (`Annotations/Original_Format/*.json`) + `10,000` ảnh JPG tương ứng, phân bổ đều trên **`50` templates × `200` instances/template**.
- **Các lỗi đã kiểm chứng trên dữ liệu thô:**
  1. **`TABLE.text` rỗng `100%` (`0/10,000`):** Trường `TABLE` chỉ chứa bounding box, không có nội dung text; toàn bộ text bảng bị dồn chung vào `OTHER.text` (`10,000/10,000`).
  2. **Hỏng/lệch cấu trúc cột trong `OTHER.text`:**
     - Mất cột trong text (ví dụ `Template1` mất hẳn cột `PRICE` trong `OTHER.text`).
     - Tách rời cột: cột `Amount` bị đẩy xuống cuối văn bản rời khỏi hàng dữ liệu (`Template40`).
     - Đảo thứ tự cột: `Price` đứng trước `Quantity` (`Template23`, `Template35`).
     - Bố cục 3 cột thực sự không có cột `Amount` ngay trên ảnh gốc (`Template2`, `Template4`, `Template17`, `Template28`).
     - Bảng không có dòng tiêu đề (`Template11`, `Template16`, `Template34`).
  3. **Lỗi toán học ở trường `TOTAL` (Upstream Synthetic Bug):** Trên các mẫu có đủ trường để chạy `total_balance_check` (`subtotal + tax - discount = total`), **`0/501` mẫu khớp (`100%` sai lệch trên chính ảnh gốc)**. Kiểm chứng trực quan trên `Template1_Instance0.jpg`: `725.30 + 28.18 - 13.42 = 740.06`, nhưng con số in trực tiếp trên hóa đơn là `734.33`.
  4. **Nhãn không đồng nhất & nhiễu định dạng:**
     - `1,200/10,000` file dùng key động `GST(x%)` thay vì `TAX`.
     - `1,000/10,000` file có `GSTIN_SELLER`, `600/10,000` file có `GSTIN_BUYER` (dễ map nhầm mã số thuế người mua sang người bán).
     - Chỉ `6,800/10,000` file có `SELLER_NAME`.
     - `1,600/10,000` file thiếu `TOTAL` (chỉ `8,400/10,000` parse được `total_amount`).
     - Dấu câu dư sau số tiền (ví dụ `` `$26.27.` `` ở `Template13_Instance94.json`, `` `$75.87.` `` ở `Template24_Instance148.json`), ký tự `(` dư trước mã số thuế, và cột `TAX` chứa giá trị tiền `` `$0.00` `` thay vì tỷ lệ `%`.
  5. **Thiên lệch domain tổng hợp (Synthetic Domain Bias):** Chỉ `50` layout nền trắng, font máy tính sạch, số dòng ngắn (`2–5` dòng/hóa đơn) — khác xa hóa đơn B2B thực tế (scan mờ, dấu mộc, bảng dài, đa tiền tệ).
  6. **False-positive `pHash` nội bộ template:** Các hóa đơn khác nhau nhưng cùng 1 template nền trắng có thể đạt `pHash Hamming <= 2` dù `SHA-256` hoàn toàn khác nhau.

### 2.2. `DocILE` (`annotated-trainval` — Real B2B Invoices)

- **Quy mô thô:** `5,680` tài liệu (`train.json` = `5,180`, `val.json` = `500`, `trainval.json` = `5,680`), gồm PDF gốc, annotation JSON và dữ liệu OCR.
- **Các lỗi & đặc điểm đã kiểm chứng trên dữ liệu thô:**
  1. **Rò rỉ dữ liệu (Data Leakage) nghiêm trọng trong split chính thức:**
     - Toàn bộ tập: `train.json` (`1,003` clusters) và `val.json` (`204` clusters) trùng nhau tới **`144/204` clusters (`70.6%`)**.
     - Nhóm 1 trang: `train.json` (`891` clusters) và `val.json` (`171` clusters) trùng nhau tới **`116/171` clusters (`67.8%`)**.
     - Nếu dùng trực tiếp split chính thức để chọn checkpoint hoặc đánh giá, mô hình sẽ đo khả năng ghi nhớ layout đã thấy thay vì tổng quát hóa.
  2. **Tài liệu nhiều trang (`1,419/5,680` = `25.0%`):** `4,261` tài liệu 1 trang, `1,124` tài liệu 2 trang, `295` tài liệu 3+ trang — vượt phạm vi single-page training để bảo vệ VRAM T4 16GB.
  3. **Chứng từ phi hóa đơn (`1,086/4,261` tài liệu 1 trang):**
     - Phân bố toàn bộ (`5,680`): `tax_invoice` (`3,850`), `order` (`1,440`), `purchase_order` (`128`), `receipt` (`116`), `sales_order` (`75`), `proforma` (`29`), `credit_note` (`24`), `utility_bill` (`12`), `debit_note` (`6`).
     - Phân bố 1 trang (`4,261`): `tax_invoice` (`3,008`), `receipt` (`111`), `proforma` (`26`), `credit_note` (`17`), `utility_bill` (`8`), `debit_note` (`5`), và nhóm không phải hóa đơn: `order` (`947`), `purchase_order` (`92`), `sales_order` (`47`).
     - Đặc biệt nhóm `order` (lịch phát sóng TV/radio PIF) thiếu `line_item_description` tới **`58.6%` (`555/947`)**.
  4. **Thiếu nhãn cốt lõi trên hóa đơn 1 trang (`1,178/3,175`):** `189` tài liệu thiếu `total_amount`; thêm `989` tài liệu không có bất kỳ line item nào đủ cả `description` và `amount`.
  5. **Nhiễu gán nhãn thực tế & đa xuất hiện:**
     - Một trường có thể xuất hiện ở nhiều bbox trên cùng một trang (cần quy tắc chọn xác định theo tọa độ).
     - `metadata.currency` có **`1,191/5,680`** mẫu mang nhãn `"other"` (bên cạnh `usd: 4,453`, `gbp: 14`, `eur: 8`, `jpy: 7`, `chf: 3`, `czk: 2`, `cad: 1`, `nok: 1`).
     - Định dạng số thực tế đa dạng: số âm kế toán trong ngoặc `(11,471.00)`, dấu `-` hậu tố, ký tự footnote `*†‡#`, tiền tố ISO.
     - Vẫn tồn tại một tỷ lệ nhỏ lỗi gán nhãn thượng nguồn từ người thật (ví dụ `569a3c622ed14d268b26c406.png` gán nhầm `tax_detail_tax='21,200.0'` từ cột `tax_detail_rate='21.200.00'`).
  6. **Scan trùng lặp gần (Near-duplicate) xuyên cluster:** `11` tài liệu trong `train` có `pHash Hamming <= 2` so với `val` (`4`) hoặc `test_unseen_real` (`7`) dù khác `cluster_id`.

---

## 3. Kiến trúc Pipeline xử lý dữ liệu (Phương án 1: `DocILE-first + Clean FATURA2`)

```mermaid
flowchart TD
    F0["FATURA2 Raw (10,000 files, 50 templates)"] --> F1["convert_fatura.py (OTHER.text parser + aliases)"]
    F1 --> F2["is_clean_fatura_extraction + min>=100/tpl (3,134 files, 18 templates)"]
    F2 --> F3["Template Split (12 train / 2 val / 4 unseen, seed=42)"]
    F3 --> F4["Stratified Capping (train<=70/tpl=840, val<=120, unseen<=300, seen=205)"]

    D0["DocILE trainval (5,680 docs, PDF+JSON)"] --> D1["Filter 1-page + Invoice doc_type (3,175 docs)"]
    D1 --> D2["parse_docile_annotation + require total & >=1 item (1,997 docs, 598 clusters)"]
    D2 --> D3["cluster_resplit (seed=42) + 200 DPI PNG rasterization"]
    D3 --> D4["DocILE Splits (train=1,447, val=250, test_unseen_real=300)"]

    F4 --> M["Merge Splits (dedup_and_split.py)"]
    D4 --> M
    M --> G1["Layer 1: assert_template_disjoint (0 overlap on 5 disjoint pairs)"]
    G1 --> G2["Layer 2: SHA-256 (all eval) + pHash<=2 (disjoint eval) -> prune 11 DocILE dups"]
    G2 --> O1["train.jsonl (2,276: 63.1% DocILE / 36.9% FATURA2)"]
    G2 --> O2["val.jsonl (370: 67.6% DocILE / 32.4% FATURA2)"]
    G2 --> O3["test_seen.jsonl (205: 100% FATURA2)"]
    G2 --> O4["test_unseen.jsonl (300: 100% FATURA2)"]
    G2 --> O5["test_unseen_real.jsonl (300: 100% DocILE)"]
```

### 3.1. Pipeline `FATURA2` ([src/data/convert_fatura.py](../src/data/convert_fatura.py))

| Bước lọc | Số mẫu còn lại | Số mẫu bị loại | Ghi chú |
| :--- | :---: | :---: | :--- |
| Dữ liệu thô (`Original_Format`) | `10,000` | — | `50` templates × `200` instances |
| Parse được `total_amount` | `8,400` | `1,600` | Bỏ hóa đơn không trích xuất được tổng tiền |
| Parse được `>= 1` `line_item` | `5,109` | `3,291` | Rơi khi `OTHER.text` không có dòng bảng hợp lệ |
| Qua `is_clean_fatura_extraction()` | `3,439` | `1,670` | `27` templates có ít nhất 1 mẫu sạch |
| Qua `--min-template-samples 100` | **`3,134`** | `305` | Giữ **`18` templates**; loại `9` template thưa (`23` template có `0` mẫu sạch) |

- **18 templates được giữ lại:** `template_02` (`200`), `template_04` (`200`), `template_09` (`173`), `template_10` (`170`), `template_11` (`174`), `template_13` (`191`), `template_14` (`195`), `template_16` (`192`), `template_17` (`200`), `template_23` (`118`), `template_25` (`135`), `template_28` (`200`), `template_34` (`140`), `template_35` (`100`), `template_41` (`181`), `template_44` (`198`), `template_45` (`199`), `template_49` (`168`).
- **9 templates bị loại do `< 100` mẫu sạch (`305` mẫu):** `template_12` (`1`), `template_31` (`21`), `template_32` (`23`), `template_36` (`46`), `template_40` (`38`), `template_43` (`32`), `template_46` (`63`), `template_48` (`5`), `template_50` (`76`).
- **Quy tắc chuyển đổi cốt lõi:**
  - Ánh xạ nhãn qua `_FIELD_ALIASES`: chỉ lấy `GSTIN_SELLER` (bỏ qua `GSTIN_BUYER`), bỏ dấu `(` dư trước Tax ID, gom key động khớp `_GST_KEY_RE` (`GST(x%)`) vào `tax_amount`.
  - Parser đa bố cục cho `OTHER.text` (fallback khi `TABLE` rỗng text): hỗ trợ `qty_first`, `price_before_qty`, bố cục 3 cột không có cột `Amount` (giữ `amount=None` trung thực với ảnh), làm sạch tiền tố `# ID` và dấu `|`, chuyển cột `TAX` dạng tiền (như `` `$0.00` ``) thành `tax_rate=None`, từ chối bảng bị tách cột `Amount` (`Template40`), fallback không header dựa trên tiền tố tiền tệ + kiểm tra tích `qty * unit_price ≈ amount`, và xác thực token số bằng `_is_table_numeric_token` (gọi `_try_decimal(token.rstrip("%")) is not None` để loại bỏ lỗi như `` `$26.27.` ``).
  - Cổng chất lượng `is_clean_fatura_extraction()` (`_CLEAN_TOLERANCE = Decimal("0.05")`): yêu cầu có `total_amount`, `>= 1` line item với mô tả chứa từ chữ cái, từng dòng đủ 3 số phải thỏa `|qty * unit_price - amount| <= 0.05`, và tổng các dòng phải khớp `subtotal` (nếu có) hoặc có ít nhất 2 dòng đủ cả `quantity`, `unit_price`, `amount`.
  - **Giữ nguyên giá trị `TOTAL` in trên ảnh**, không ghi đè bằng công thức toán học.

### 3.2. Pipeline `DocILE` ([src/data/convert_docile.py](../src/data/convert_docile.py))

| Bước lọc | Số mẫu còn lại | Số mẫu bị loại | Ghi chú |
| :--- | :---: | :---: | :--- |
| Dữ liệu thô (`trainval.json`) | `5,680` | — | Gồm toàn bộ `train` + `val` chính thức |
| Chỉ giữ tài liệu 1 trang (`page_count == 1`) | `4,261` | `1,419` | Bảo vệ thiết kế single-page training |
| Chỉ giữ `document_type` thuộc nhóm hóa đơn | `3,175` | `1,086` | Loại `order`, `purchase_order`, `sales_order` |
| Có `total_amount` hợp lệ | `2,986` | `189` | Loại thiếu tổng tiền cuối |
| Có `>= 1` line item đủ `description` + `amount` | **`1,997`** | `989` | `598` clusters (`tax_invoice: 1,919`, `receipt: 54`, `proforma: 11`, `utility_bill: 6`, `credit_note: 5`, `debit_note: 2`) |
| Sau pruning near-duplicate ở `train` | **`1,986`** | `11` | `4` trùng với `val`, `7` trùng với `test_unseen_real` |

- **Quy tắc chuyển đổi & khử mơ hồ xác định (deterministic):**
  - Trường header (đa xuất hiện): chọn bbox **trên cùng** (`min y0`, tie-break `min x0`).
  - Trường tổng tiền (đa xuất hiện): khử trùng lặp các giá trị `Decimal` bằng nhau; nếu vẫn khác nhau, chọn bbox **dưới cùng** (`max y0`).
  - Chọn `net` hay `gross` ở dòng hàng: đặt `prefer_net=True` khi hóa đơn có đồng thời `subtotal` (`amount_total_net`) và `tax_amount`, ngược lại ưu tiên `gross`.
  - Chuỗi suy luận tiền tệ: `currency_code_amount_due` → `metadata.currency` (nếu khác `"other"`) → regex ký hiệu/ISO trên các chuỗi tiền tệ → `None`.
  - `_try_parse_docile_decimal()`: xử lý dấu `-` ở cuối số, ký tự footnote `*†‡#`, tiền tố ISO 3 chữ cái trước khi gọi `parse_decimal()`.
  - Rasterize PDF sang PNG tại `200 DPI` bằng `PyMuPDF` (`data/processed/docile_images/`).
  - Chia lại theo cụm (`assign_docile_cluster_splits`, `mode="cluster_resplit"`, `seed=42`): `test_unseen_real=300`, `val=250`, `train=1,447` (trước khi cắt 11 near-dup), gắn khóa `docile_c{cluster_id}` vào cả `cluster_id` và `template_id`.

### 3.3. Ghép tập, Cân bằng tỷ lệ & Two-Layer Leakage Guard ([src/data/dedup_and_split.py](../src/data/dedup_and_split.py))

- **Chia template cho `18` template `FATURA2` sạch (`seed=42`):**
  - `12` train templates (`template_04`, `template_11`, `template_13`, `template_14`, `template_16`, `template_23`, `template_25`, `template_28`, `template_34`, `template_35`, `template_44`, `template_45`), trích `10%` mỗi template (`205` mẫu) sang `test_seen`.
  - `2` val templates (`template_09`, `template_41`).
  - `4` unseen templates (`template_02`, `template_10`, `template_17`, `template_49`).
- **Giới hạn phân tầng (Stratified Capping) để `DocILE` giữ vai trò chính:**
  - `--max-fatura-train-per-template 70` → `840` mẫu `FATURA2` trong `train`.
  - `--max-fatura-val 120` → `120` mẫu `FATURA2` trong `val`.
  - `--max-fatura-test-unseen 300` → `300` mẫu `FATURA2` trong `test_unseen`.
- **Two-Layer Leakage Guard:**
  - **Lớp 1 (`assert_template_disjoint`):** Kiểm tra `0` giao nhau về `template_id`/`cluster_id` trên toàn bộ 5 cặp split phải rời nhau: `(train, val)`, `(train, test_unseen)`, `(train, test_unseen_real)`, `(val, test_unseen)`, `(val, test_unseen_real)`.
  - **Lớp 2 (`assert_phash_no_leakage` & `prune_train_phash_duplicates`):**
    - So khớp byte tuyệt đối bằng **`SHA-256` trên mọi split eval** (bao gồm `test_seen`).
    - So khớp gần bằng **NumPy `pHash` chunked với ngưỡng `Hamming <= 2` chỉ trên các split rời layout** (`val`, `test_unseen`, `test_unseen_real`).
    - Kết quả thực chạy: cắt đúng **`11` bản ghi `DocILE` trùng gần xuyên cluster** (`4` vs `val`, `7` vs `test_unseen_real`) và **`0` false-positive** trên `FATURA2`.

---

## 4. Kết quả sau xử lý & Kiểm chứng (Post-Processing Audit)

### 4.1. Phân bố 5 split cuối cùng (`seed=42`, `0` leakage)

| Split | Tổng | `DocILE` | `FATURA2` | Số layout duy nhất | Chi tiết |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `train.jsonl` | **`2,276`** | `1,436` (`63.1%`) | `840` (`36.9%`) | `420` | `408` clusters `DocILE` + `12` templates `FATURA2` |
| `val.jsonl` | **`370`** | `250` (`67.6%`) | `120` (`32.4%`) | `95` | `93` clusters `DocILE` + `2` templates `FATURA2` |
| `test_seen.jsonl` | **`205`** | `0` (`0%`) | `205` (`100%`) | `12` | Cùng `12` template train, file ảnh khác hoàn toàn (`SHA-256` disjoint) |
| `test_unseen.jsonl` | **`300`** | `0` (`0%`) | `300` (`100%`) | `4` | Template chưa từng thấy: `template_02, 10, 17, 49` |
| `test_unseen_real.jsonl` | **`300`** | `300` (`100%`) | `0` (`0%`) | `95` | `95` clusters `DocILE` hoàn toàn chưa thấy |
| **Tổng cộng** | **`3,451`** | **`1,986`** | **`1,465`** | — | **5 cặp disjoint đều đạt `0` overlap** |

### 4.2. Độ phủ trường (Field Coverage) & Thống kê `line_items`

| Trường | `DocILE` (`n=1,986`) | `FATURA2` (`n=1,465`) |
| :--- | :---: | :---: |
| `vendor_name` | `1,668` (`84.0%`) | `1,124` (`76.7%`) |
| `vendor_tax_id` | `396` (`19.9%`) | `425` (`29.0%`) |
| `invoice_number` | `1,749` (`88.1%`) | `1,196` (`81.6%`) |
| `invoice_date` | `1,920` (`96.7%`) | `1,465` (`100.0%`) |
| `due_date` | `342` (`17.2%`) | `590` (`40.3%`) |
| `currency` | `1,486` (`74.8%`) | `1,465` (`100.0%`) |
| `subtotal` | `285` (`14.4%`) | `815` (`55.6%`) |
| `discount_amount` | `0` (`0.0%`) | `342` (`23.3%`) |
| `shipping_amount` | `0` (`0.0%`) | `0` (`0.0%`) |
| `tax_amount` | `341` (`17.2%`) | `501` (`34.2%`) |
| `total_amount` | `1,986` (`100.0%`) | `1,465` (`100.0%`) |
| **`line_items` (số dòng/hóa đơn)** | `min=1, max=41, avg=3.75` (`7,448` dòng) | `min=2, max=5, avg=3.46` (`5,071` dòng) |
| `line_item.quantity` | `34.1%` | `100.0%` |
| `line_item.unit_price` | `32.3%` | `99.1%` |
| `line_item.tax_rate` | `0.1%` | `0.0%` |
| `line_item.amount` | `100.0%` | `77.7%` *(do layout 3 cột)* |

### 4.3. Baseline đối soát kế toán (`reconcile_invoice()`) trên tập dữ liệu cuối

| Nguồn dữ liệu | Kiểm tra | `passed` | `failed` | `skipped` | Tỷ lệ pass (trên mẫu đánh giá được) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `DocILE` (`n=1,986`) | `line_sum_check` | `259` | `26` | `1,701` | `90.9%` |
| `DocILE` (`n=1,986`) | `total_balance_check` | `145` | `42` | `1,799` | `77.5%` |
| `DocILE` (`n=1,986`) | `line_math_check` | `502` | `141` | `1,343` | `78.1%` |
| `FATURA2` (`n=1,465`) | `line_sum_check` | `485` | `0` | `980` | `100.0%` |
| `FATURA2` (`n=1,465`) | `total_balance_check` | **`0`** | **`501`** | `964` | **`0.0%`** *(lỗi tổng tiền gốc)* |
| `FATURA2` (`n=1,465`) | `line_math_check` | `1,126` | `0` | `339` | `100.0%` |

### 4.4. Kiểm tra trực quan (Visual Audit) & Kiểm thử tự động

- **6 ảnh mẫu đã kiểm tra trực tiếp đối chiếu với `target_json`:**
  1. `Template1_Instance0.jpg`: xác nhận lỗi `TOTAL` in trên ảnh gốc (`725.30 + 28.18 - 13.42 = 740.06`, ảnh in `734.33`) và thiếu cột `PRICE` trong `OTHER.text`.
  2. `Template2_Instance0.jpg`: xác nhận `template_02` thực sự chỉ có 3 cột (`Description | QUANTITY | PRICE`), chứng minh `amount=None` là trung thực với ảnh.
  3. `Template40_Instance0.jpg`: xác nhận `template_40` có 4 cột nhưng cột `Amount` bị tách xuống đáy `OTHER.text`, lý giải việc guard loại sạch `template_40`.
  4. `Template10_Instance185.jpg` (`test_unseen`): khớp `100%` với `target_json` (5 line items, `tax_rate=None`).
  5. `docile_images/5a18067e301d41e2973f571a.png` (`test_unseen_real`): khớp `100%`, bao gồm khoản hoàn tiền âm `(11,471.00)` → `-11471.00`.
  6. `docile_images/569a3c622ed14d268b26c406.png` (`test_unseen_real`): header và line items khớp; giá trị `tax_amount='21200.0'` được xác nhận là **lỗi gán nhãn thượng nguồn của `DocILE`** (`tax_detail_tax='21,200.0'`, `tax_detail_rate='21.200.00'`), không phải lỗi converter.
- **Kiểm thử tự động:** `uv run pytest -q` → **`231 passed in 3.57s`**; `uv run ruff check .` → clean; `uv run ruff format --check .` → `23 files already formatted`.

---

## 5. Phân tích Ưu / Nhược điểm (Pros & Cons)

### Ưu điểm (Pros)
- **Độ đa dạng thực tế cao:** `408` clusters `DocILE` trong `train` và `95` clusters hoàn toàn mới trong `test_unseen_real`, phản ánh sát hóa đơn B2B thực tế (scan, font đa dạng, tới `41` dòng/hóa đơn, có số âm hoàn tiền).
- **Bảo toàn Visual Grounding:** Không chỉnh sửa nhân tạo trường `TOTAL` của `FATURA2` hay bịa `amount` cho layout 3 cột, giúp mô hình học đọc đúng pixel trên ảnh thay vì hallucinate số.
- **Bù trừ độ phủ trường (Complementary Coverage):** `FATURA2` sạch bổ sung các trường `DocILE` rất thiếu hoặc bằng `0%`: `discount_amount` (`23.3%` vs `0.0%`), `due_date` (`40.3%` vs `17.2%`), `subtotal` (`55.6%` vs `14.4%`), `quantity` (`100.0%` vs `34.1%`), `unit_price` (`99.1%` vs `32.3%`).
- **Benchmark 3 tầng tổng quát hóa:** Tách rõ `test_seen` (in-distribution synthetic), `test_unseen` (out-of-template synthetic) và `test_unseen_real` (out-of-cluster real B2B) để báo cáo trung thực domain gap.
- **Kiểm soát rò rỉ toán học & tái lập được:** Hai lớp guard (`template_id`/`cluster_id` + `SHA-256`/`pHash <= 2`) đảm bảo `0` leakage; toàn bộ pipeline chạy cố định với `seed=42`.
- **Phù hợp ràng buộc \$0 / T4 16GB:** Quy mô `train=2,276` đủ lớn cho QLoRA `Qwen3-VL-4B-Instruct` nhưng vẫn gọn để lặp thí nghiệm nhanh trong session T4 miễn phí.

### Nhược điểm & Hạn chế đã biết (Cons & Known Limitations)
- **Tỷ lệ loại bỏ cao:** Loại `68.7%` mẫu `FATURA2` thô (`10,000 → 3,134`, dùng `1,465` trong 5 split) và `65.0%` tài liệu `DocILE` thô (`5,680 → 1,986`).
- **Không thể dùng `FATURA2` cho `total_balance_check`:** Do lỗi sinh số tổng tiền gốc (`0/501` pass), `FATURA2` chỉ đánh giá được độ chính xác trích xuất, `line_sum_check` và `line_math_check`, không dùng được cho Reconciliation Ablation.
- **Thiên lệch/thiếu nhãn còn lại của `DocILE`:** `0.0%` `discount_amount` và `shipping_amount`, `tax_rate` chỉ `0.1%`, `subtotal` `14.4%`, `tax_amount` `17.2%`; đồng thời vẫn sót một phần nhỏ nhiễu gán nhãn từ con người thượng nguồn (giới hạn cố hữu của dữ liệu thật).
- **`22.3%` dòng hàng `FATURA2` có `amount=None`:** Xuất phát từ các template 3 cột thực sự không in cột `Amount` (`template_02, 04, 17, 28`) — cần xử lý cẩn thận trong metric so khớp dòng ở Phase 3.
- **Giới hạn single-page ở tầng train:** Các hóa đơn `DocILE` `2+` trang (`1,419` tài liệu) bị loại khỏi train và được xử lý ở tầng inference bằng Cách 2 (`rasterize_document()` → single-page VLM → `merge_pages()`).

---

## 6. Tại sao chọn phương pháp này? (ADR — Rationale & Rejected Alternatives)

### Quyết định
Áp dụng **Phương án 1: `DocILE-first + Clean FATURA2`** với `cluster_resplit` trên `DocILE`, lọc toán học + `min_template_samples=100` trên `FATURA2`, capping phân tầng, giữ nguyên `TOTAL` trên ảnh, và Two-Layer Leakage Guard (`SHA-256` trên mọi eval split + `pHash <= 2` trên các split rời layout).

### Bảng so sánh các phương án đã cân nhắc

| Phương án | Điểm mạnh | Điểm yếu chí mạng | Quyết định |
| :--- | :--- | :--- | :---: |
| **Phương án 1: `DocILE-first + Clean FATURA2`** *(đã chọn)* | Đa dạng B2B thật, bảng sạch kiểm chứng toán học, đủ trường `discount`/`subtotal`/`qty`, `0` leakage, 3 tầng benchmark | Loại nhiều mẫu thô; không dùng `FATURA2` cho `total_balance_check` | **Chấp nhận** |
| **A. Dùng toàn bộ `10,000` `FATURA2` làm chính + `DocILE` test-only** | Dễ làm, dữ liệu train nhiều | `>65%` nhãn bảng hỏng/lệch cột; negative transfer mạnh từ synthetic sang real | Từ chối |
| **B. Chạy lại OCR (`PaddleOCR`/`RapidOCR`) trên `FATURA2` để cứu 32 template** | Có thể tăng thêm số template `FATURA2` | Phức tạp hóa pipeline (trái KISS/YAGNI), đưa pseudo-label OCR nhiễu vào ground truth trong khi `DocILE` đã là nòng cốt | Từ chối |
| **C. Ghi đè toán học `FATURA2` `TOTAL = subtotal + tax - discount`** | Làm `total_balance_check` xanh `100%` | Phá vỡ visual grounding: dạy VLM bịa ra con số trái ngược với pixel in trên hóa đơn | Từ chối |
| **D. Chỉ dùng `DocILE` hoặc giữ nguyên split `train.json`/`val.json` chính thức** | 100% hóa đơn thật | Giữ split chính thức rò rỉ **`116/171` clusters** 1 trang; bỏ hẳn `FATURA2` mất `discount_amount` (`0%` trong `DocILE`), giảm mạnh mật độ `subtotal`/`qty`/`unit_price`, và mất benchmark có kiểm soát `test_seen` vs `test_unseen` | Từ chối |
| **E. Áp `pHash <= 2` cả lên cặp `train` vs `test_seen`** | Đơn giản hơn về code | Chẩn đoán thực nghiệm chứng minh nó **cắt nhầm `746` mẫu `FATURA2` hợp lệ** (`0` trùng `SHA-256`) chỉ vì nền trắng cùng template | Từ chối |

### Lý do chốt từng quyết định kỹ thuật nhỏ hơn
- **Từ chối Phương án E và tách riêng `SHA-256` vs `pHash`:** Khi chạy thử nghiệm lần đầu, `prune_train_phash_duplicates` đã cắt tới `757` mẫu `train`. Truy vết từng cặp chứng minh `746/757` là false-positive `FATURA2` giữa `train` và `test_seen` (`0` trùng `SHA-256`), `0` va chạm với `test_unseen`, và chỉ `11` mẫu là near-duplicate thật của `DocILE`. Vì bản chất `test_seen` cố ý dùng chung template với `train`, yêu cầu hợp lý là khác ảnh tuyệt đối (`SHA-256`), còn `pHash <= 2` chỉ áp dụng cho các cặp rời layout (`val`, `test_unseen`, `test_unseen_real`).
- **Không sửa `TOTAL` của `FATURA2` (Phương án C):** Một mô hình VLM được train trên target mâu thuẫn với chữ in trên ảnh sẽ học hành vi tự tính nhẩm/hallucinate thay vì trích xuất trung thực, làm mất ý nghĩa của tầng kiểm toán kế toán `reconcile_invoice()` ở hạ nguồn (vốn sinh ra chính để *phát hiện* sai lệch từ hóa đơn hoặc dự đoán của VLM).

---

## 7. Ràng buộc cho Phase 3–4 & Lệnh tái lập

### Ràng buộc đánh giá (Downstream Contracts)
1. **Báo cáo tách riêng 3 tập test:** `test_seen` (n=205), `test_unseen` (n=300), và `test_unseen_real` (n=300) — tuyệt đối không gộp chung điểm F1.
2. **Reconciliation Ablation & `total_balance_check`:** Chỉ báo cáo và chạy ablation `needs_review` trên **`test_unseen_real` (`DocILE`)**. Trên `FATURA2`, chỉ báo cáo metric trích xuất, `line_sum_check`, và `line_math_check`, đồng thời chú thích rõ lỗi `TOTAL` thượng nguồn.
3. **So khớp `line_items` có `amount=None`:** Metric Hungarian-matched Line-Item F1 ở `src/eval/metrics.py` cần xử lý chuẩn trường hợp `amount=None` cho các layout 3 cột hợp lệ của `FATURA2` (`22.3%` số dòng).
4. **Phân tích lỗi (`reports/error_analysis.md`):** Khi đánh giá lỗi trên `test_unseen_real`, tách riêng lỗi thực sự của mô hình với nhiễu nhãn thượng nguồn đã ghi nhận trên `DocILE`.

### Lệnh tái lập pipeline (Windows PowerShell / `uv`)

```powershell
# 1. Chuyển đổi và lọc sạch FATURA2 (3,134 mẫu, 18 templates)
uv run python -m src.data.convert_fatura --filter-clean --min-template-samples 100

# 2. Chuyển đổi DocILE 1 trang, cluster_resplit và rasterize 200 DPI (1,997 mẫu, 598 clusters)
uv run python -m src.data.convert_docile --source-split trainval --mode cluster_resplit --max-test-samples 300 --val-samples 250 --seed 42

# 3. Ghép tập, capping phân tầng, cắt 11 near-dup và xác minh Two-Layer Leakage Guard
uv run python -m src.data.dedup_and_split --docile-input data/processed/docile_canonical.jsonl --seed 42 --max-fatura-train-per-template 70 --max-fatura-val 120 --max-fatura-test-unseen 300 --prune-train-phash-dups
```

> **Lưu ý bảo mật:** Không bao giờ ghi cứng hoặc in ra `DOCILE_TOKEN` hay URL tải xuống `DocILE`. Tất cả artifact dữ liệu thô và đã xử lý (`data/raw/`, `data/processed/`) đều được loại trừ trong `.gitignore`.
