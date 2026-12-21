# Statement of Intent — `InvoiceVLM-IDP`

- **Project:** Structured B2B Invoice Extraction via Fine-Tuned VLM & Financial Reconciliation (`InvoiceVLM-IDP`)
- **Date:** 2026-12-21
- **Status:** Confirmed (`yes` by user after `/interview-me`)
- **Supersedes / Refines:** [prd-v1.md](../archive/prd-v1.md) (v1.0)
- **Downstream Spec:** [SPEC.md](../../SPEC.md) (v2.0)

---

## Confirmed Statement of Intent

- **Outcome:** Xây dựng dự án **Fine-tuned VLM trích xuất hóa đơn B2B + Financial Reconciliation** (`InvoiceVLM-IDP`, bản tinh gọn và đã vá các bẫy kỹ thuật của `prd.md` v1.0): fine-tune QLoRA trên **hóa đơn 1 trang tiếng Anh từ 1–2 bộ dữ liệu uy tín, sạch**; tầng Inference hỗ trợ **PDF nhiều trang theo Cách 2** (tách từng trang → extract → deterministic `merge_pages()` → đối soát kế toán); có benchmark & error analysis bài bản và **FastAPI + Web UI** (vibe-coded thay cho Gradio).
- **User:** Chính tác giả — dùng làm **project thứ 2 trên CV/GitHub** (ghép với project RAG sẵn có để phủ cả RAG lẫn Vision + Fine-tuning) khi ứng tuyển vị trí **Fresher / Junior AI Engineer**.
- **Why now:** Hiện mới có duy nhất 1 project RAG và cần hoàn thiện thêm 1 project đủ khác biệt, có chiều sâu thực chiến trong vài tuần tới để ứng tuyển dễ dàng hơn.
- **Success:** Code sạch, tái lập được (`uv`); model fine-tune **vượt rõ Zero-shot trên unseen invoice layouts** (Field F1, Line-Item F1, Reconciliation Rate), có bảng benchmark trung thực với **Gemini API free tier** + phân tích lỗi chi tiết, và có Web UI demo xử lý được ảnh/PDF (gồm nhiều trang) kèm README hoàn chỉnh gắn lên CV.
- **Constraint:** **Ngân sách \$0** (train/eval 100% trên tài nguyên miễn phí như Kaggle/Colab T4 `fp16`, Hugging Face Hub, API free tier) và **thời gian hoàn thiện ~2–4 tuần**.
- **Out of scope:** Không **train multi-image VLM** (Cách 1), không dùng **vLLM / GPU cloud trả phí**, không tự thu thập/gán nhãn **tập hóa đơn VN**, không nhồi 3–4 dataset cùng lúc (`drew-ipp` chỉ là *optional* nếu dư thời gian), và không dựng ERP/auth hay hạ tầng CI/Docker phức tạp.
