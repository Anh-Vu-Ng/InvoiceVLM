"""Unit tests for canonical prompts, inference backends, and benchmark runner."""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pymupdf
import pytest
import yaml
from google.genai import errors
from PIL import Image

from src.api.inference import (
    GeminiFreeBackend,
    HfQloraBackend,
    MockDemoBackend,
    RawPrediction,
    create_backend,
    extract_invoice_document,
    extract_invoice_page,
)
from src.api.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT,
    build_vlm_messages,
    get_canonical_schema_json,
)
from src.eval.run_benchmark import (
    _load_dotenv,
    append_prediction_cache,
    load_prediction_cache,
    render_markdown_report,
    run_benchmark,
    stratified_limit_records,
)
from src.schemas.invoice import InvoiceExtraction, LineItem


def _make_rgb_image(color: tuple[int, int, int] = (245, 245, 245)) -> Image.Image:
    return Image.new("RGB", (64, 64), color)


def _make_two_page_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    for page_num in (1, 2):
        page = doc.new_page(width=200, height=200)
        page.insert_text((20, 40), f"Invoice Page {page_num}")
    doc.save(path)
    doc.close()
    return path


class TestPromptsContract:
    def test_messages_contain_shared_system_and_user_prompts(self) -> None:
        img = _make_rgb_image()
        messages = build_vlm_messages(img)

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"][0]["text"] == SYSTEM_PROMPT
        assert messages[1]["role"] == "user"
        assert messages[1]["content"][0] == {"type": "image", "image": img}
        assert messages[1]["content"][1]["text"] == USER_PROMPT

        schema = json.loads(get_canonical_schema_json())
        assert "line_items" in schema["properties"]
        assert "total_amount" in schema["properties"]


class TestMockDemoAndDocumentExtraction:
    def test_single_page_extraction_and_reconciliation(self) -> None:
        backend = MockDemoBackend()
        img = _make_rgb_image()
        extraction, raw = extract_invoice_page(backend, img)

        assert raw.backend == "mock_demo"
        assert raw.model_version == "mock-demo-v1"
        assert extraction.currency == "USD"
        assert extraction.total_amount == Decimal("165.00")
        assert len(extraction.line_items) == 2

    def test_extract_invoice_page_raises_on_invalid_json(self) -> None:
        backend = MockDemoBackend(raw_response_override="not valid json")
        with pytest.raises(ValueError, match="invalid invoice JSON"):
            extract_invoice_page(backend, _make_rgb_image())

    def test_two_page_pdf_merges_and_reconciles(self, tmp_path: Path) -> None:
        pdf_path = _make_two_page_pdf(tmp_path / "two_page.pdf")

        class _SequencedBackend:
            backend_name = "seq_demo"
            model_name = "seq-v1"

            def __init__(self) -> None:
                self.calls = 0

            def extract_page_raw(self, image: Image.Image) -> RawPrediction:
                self.calls += 1
                if self.calls == 1:
                    payload = {
                        "vendor_name": "Split Vendor Co",
                        "invoice_number": "INV-MP-1",
                        "invoice_date": "2026-02-01",
                        "currency": "USD",
                        "line_items": [
                            {
                                "description": "Page 1 Item",
                                "quantity": "1",
                                "unit_price": "40.00",
                                "amount": "40.00",
                            }
                        ],
                    }
                else:
                    payload = {
                        "subtotal": "100.00",
                        "tax_amount": "10.00",
                        "total_amount": "110.00",
                        "line_items": [
                            {
                                "description": "Page 2 Item",
                                "quantity": "2",
                                "unit_price": "30.00",
                                "amount": "60.00",
                            }
                        ],
                    }
                return RawPrediction(
                    raw_text=json.dumps(payload),
                    latency_ms=12.5,
                    backend=self.backend_name,
                    model_name=self.model_name,
                    model_version="seq-v1",
                )

        response = extract_invoice_document(pdf_path, _SequencedBackend())
        assert response.pages_processed == 2
        assert response.extraction.vendor_name == "Split Vendor Co"
        assert len(response.extraction.line_items) == 2
        assert response.extraction.total_amount == Decimal("110.00")
        assert response.reconciliation.needs_review is False
        assert response.reconciliation.is_valid is True
        assert response.latency_ms == pytest.approx(25.0)


class _FakeGeminiResponse:
    def __init__(self, text: str, model_version: str | None) -> None:
        self.text = text
        self.model_version = model_version


class _FakeGeminiModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeGeminiClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.models = _FakeGeminiModels(outcomes)


class TestGeminiFreeBackend:
    def test_requires_api_key_when_no_client_injected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        backend = GeminiFreeBackend()
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            backend.extract_page_raw(_make_rgb_image())

    def test_retries_429_with_backoff_and_records_model_version(self) -> None:
        sleeps: list[float] = []
        now = [0.0]

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += seconds

        err_429 = errors.APIError(429, {"error": {"message": "rate limited"}})
        ok_resp = _FakeGeminiResponse(
            text='{"vendor_name": "Acme", "total_amount": "10.00", "line_items": []}',
            model_version="gemini-3.5-flash-lite-001",
        )
        client = _FakeGeminiClient([err_429, ok_resp])
        backend = GeminiFreeBackend(
            model_name="gemini-3.5-flash-lite",
            max_retries=3,
            base_delay_seconds=2.0,
            requests_per_minute=0.0,
            client=client,
            sleep_fn=fake_sleep,
            clock_fn=fake_clock,
        )

        pred = backend.extract_page_raw(_make_rgb_image())
        assert pred.backend == "gemini_free"
        assert pred.model_version == "gemini-3.5-flash-lite-001"
        assert "Acme" in pred.raw_text
        assert len(client.models.calls) == 2
        assert sleeps == [2.0]

    def test_fails_fast_on_non_retryable_400(self) -> None:
        sleeps: list[float] = []
        err_400 = errors.APIError(400, {"error": {"message": "bad request"}})
        client = _FakeGeminiClient([err_400])
        backend = GeminiFreeBackend(
            requests_per_minute=0.0,
            client=client,
            sleep_fn=sleeps.append,
        )
        with pytest.raises(errors.APIError):
            backend.extract_page_raw(_make_rgb_image())
        assert len(client.models.calls) == 1
        assert sleeps == []

    def test_enforces_rpm_pacing(self) -> None:
        sleeps: list[float] = []
        now = [100.0]

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += seconds

        resp_1 = _FakeGeminiResponse('{"line_items": []}', "gemini-3.5-flash-lite-001")
        resp_2 = _FakeGeminiResponse('{"line_items": []}', "gemini-3.5-flash-lite-001")
        client = _FakeGeminiClient([resp_1, resp_2])
        backend = GeminiFreeBackend(
            requests_per_minute=10.0,  # 6.0s min spacing
            client=client,
            sleep_fn=fake_sleep,
            clock_fn=fake_clock,
        )

        backend.extract_page_raw(_make_rgb_image())
        now[0] += 1.5
        backend.extract_page_raw(_make_rgb_image())
        assert sleeps == [pytest.approx(4.5)]


class _FakeTokenArray:
    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = rows
        self.shape = (len(rows), len(rows[0]))

    def __getitem__(self, key: Any) -> list[list[int]]:
        if isinstance(key, tuple) and isinstance(key[1], slice):
            return [row[key[1]] for row in self._rows]
        raise TypeError("Unsupported slice")


class _FakeProcessor:
    def __init__(self) -> None:
        self.seen_messages: list[list[dict[str, Any]]] = []
        self.decoded_inputs: list[list[list[int]]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        self.seen_messages.append(messages)
        return "PROMPT"

    def __call__(
        self,
        *,
        text: list[str],
        images: list[Image.Image],
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        assert return_tensors == "pt"
        return {"input_ids": _FakeTokenArray([[10, 11, 12]])}

    def batch_decode(
        self, token_ids: list[list[int]], *, skip_special_tokens: bool = True
    ) -> list[str]:
        self.decoded_inputs.append(token_ids)
        return ['{"vendor_name": "Qwen Co", "line_items": []}']


class _FakeModel:
    def generate(self, **kwargs: Any) -> _FakeTokenArray:
        return _FakeTokenArray([[10, 11, 12, 99, 100]])


class TestHfQloraBackendAndFactory:
    def test_lazy_instantiation_and_zero_shot_vs_adapter_parity(self) -> None:
        unloaded = HfQloraBackend()
        assert unloaded._model is None
        assert unloaded.model_version.endswith(":zero-shot")

        proc_zs = _FakeProcessor()
        proc_ft = _FakeProcessor()
        backend_zs = HfQloraBackend(model=_FakeModel(), processor=proc_zs)
        backend_ft = HfQloraBackend(
            adapter_path="outputs/lora_v1", model=_FakeModel(), processor=proc_ft
        )

        pred_zs = backend_zs.extract_page_raw(_make_rgb_image())
        pred_ft = backend_ft.extract_page_raw(_make_rgb_image())

        assert pred_zs.model_version == "Qwen/Qwen3-VL-4B-Instruct:zero-shot"
        assert pred_ft.model_version == "Qwen/Qwen3-VL-4B-Instruct+adapter:lora_v1"
        assert proc_zs.decoded_inputs == [[[99, 100]]]
        assert proc_ft.decoded_inputs == [[[99, 100]]]
        assert (
            proc_zs.seen_messages[0][0]["content"][0]["text"]
            == proc_ft.seen_messages[0][0]["content"][0]["text"]
            == SYSTEM_PROMPT
        )
        assert (
            proc_zs.seen_messages[0][1]["content"][1]["text"]
            == proc_ft.seen_messages[0][1]["content"][1]["text"]
            == USER_PROMPT
        )

    def test_create_backend_factory_and_invalid_name(self) -> None:
        cfg = {
            "gemini_free": {"model_name": "gemini-3.5-flash-lite", "requests_per_minute": 5},
            "hf_qlora": {"base_model": "Qwen/Qwen3-VL-4B-Instruct", "max_pixels": 589824},
        }
        assert isinstance(create_backend("mock_demo", cfg), MockDemoBackend)
        gem = create_backend("gemini_free", cfg)
        assert isinstance(gem, GeminiFreeBackend)
        assert gem.requests_per_minute == 5
        hf = create_backend("hf_qlora", cfg, adapter_path="outputs/ckpt")
        assert isinstance(hf, HfQloraBackend)
        assert hf.adapter_path == Path("outputs/ckpt")

        with pytest.raises(ValueError, match="Unsupported inference backend"):
            create_backend("unknown_backend", cfg)


class TestRunBenchmark:
    def test_load_dotenv_sets_unset_keys_without_overwriting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "# comment\n"
            "\n"
            'TEST_NEW_KEY="from_file"\n'
            "TEST_SINGLE_KEY='single_val'\n"
            "TEST_EXISTING_KEY=should_not_override\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("TEST_NEW_KEY", raising=False)
        monkeypatch.delenv("TEST_SINGLE_KEY", raising=False)
        monkeypatch.setenv("TEST_EXISTING_KEY", "already_set")

        _load_dotenv(env_file)

        import os

        assert os.environ["TEST_NEW_KEY"] == "from_file"
        assert os.environ["TEST_SINGLE_KEY"] == "single_val"
        assert os.environ["TEST_EXISTING_KEY"] == "already_set"

    def test_stratified_limit_is_deterministic_and_balanced(self) -> None:
        records = [{"id": f"a_{i}", "template_id": "tpl_a"} for i in range(5)] + [
            {"id": f"b_{i}", "template_id": "tpl_b"} for i in range(5)
        ]

        first = stratified_limit_records(records, 4, seed=42)
        second = stratified_limit_records(records, 4, seed=42)
        assert first == second
        assert {rec["template_id"] for rec in first} == {"tpl_a", "tpl_b"}
        assert len(first) == 4

    def test_cache_resume_and_report_export(self, tmp_path: Path) -> None:
        img_paths: list[Path] = []
        for idx in range(3):
            p = tmp_path / f"inv_{idx}.png"
            _make_rgb_image().save(p)
            img_paths.append(p)

        gt = InvoiceExtraction(
            vendor_name="Cache Vendor",
            invoice_number="INV-1",
            currency="USD",
            subtotal=Decimal("50.00"),
            tax_amount=Decimal("5.00"),
            total_amount=Decimal("55.00"),
            line_items=[LineItem(description="Item X", amount=Decimal("50.00"))],
        )
        split_file = tmp_path / "test_unseen_real.jsonl"
        rows = [
            {
                "id": f"rec_{idx}",
                "source": "docile",
                "template_id": f"docile_c{idx}",
                "image_path": img_paths[idx].as_posix(),
                "target_json": gt.model_dump(mode="json"),
            }
            for idx in range(3)
        ]
        split_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        cache_dir = tmp_path / "cache"
        cache_path = cache_dir / "my_run_test_unseen_real.jsonl"
        append_prediction_cache(
            cache_path,
            {
                "id": "rec_0",
                "split": "test_unseen_real",
                "source": "docile",
                "template_id": "docile_c0",
                "backend": "fake",
                "model_name": "fake-v1",
                "model_version": "fake-v1-old",
                "latency_ms": 15.0,
                "raw_text": json.dumps(gt.model_dump(mode="json")),
            },
        )
        assert "rec_0" in load_prediction_cache(cache_path)

        cfg_path = tmp_path / "eval.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "seed": 42,
                    "backend": "mock_demo",
                    "splits": {"test_unseen_real": split_file.as_posix()},
                    "reconciliation": {"default_tolerance": "0.05"},
                }
            ),
            encoding="utf-8",
        )

        class _CountingBackend:
            backend_name = "fake"
            model_name = "fake-v1"

            def __init__(self) -> None:
                self.calls = 0

            def extract_page_raw(self, image: Image.Image) -> RawPrediction:
                self.calls += 1
                return RawPrediction(
                    raw_text=json.dumps(gt.model_dump(mode="json")),
                    latency_ms=20.0,
                    backend="fake",
                    model_name="fake-v1",
                    model_version="fake-v1-new",
                )

        backend = _CountingBackend()
        out_json = tmp_path / "out.json"
        out_md = tmp_path / "out.md"
        summary = run_benchmark(
            cfg_path,
            run_name="my_run",
            cache_dir=cache_dir,
            output_json=out_json,
            output_markdown=out_md,
            backend_instance=backend,
        )

        assert backend.calls == 2
        split_res = summary["splits"][0]
        assert split_res["cache_hits"] == 1
        assert split_res["fresh_calls"] == 2
        assert split_res["model_versions"] == ["fake-v1-new", "fake-v1-old"]
        assert json.loads(out_json.read_text(encoding="utf-8"))["run_name"] == "my_run"

        md = out_md.read_text(encoding="utf-8")
        assert md == render_markdown_report(summary)
        assert "fake-v1-old" in md
        assert "fake-v1-new" in md
        assert "FATURA2" in md
