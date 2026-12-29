"""Pluggable invoice extraction inference backends (mock_demo, gemini_free, hf_qlora)."""

import io
import json
import os
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from src.api.prompts import SYSTEM_PROMPT, USER_PROMPT, build_vlm_messages
from src.data.preprocess import (
    DEFAULT_DPI,
    MAX_PAGES,
    cap_image_pixels,
    normalize_image,
    rasterize_document,
)
from src.eval.metrics import parse_and_repair_json
from src.schemas.invoice import ExtractionResponse, InvoiceExtraction, LineItem
from src.validation.page_merger import merge_and_reconcile
from src.validation.reconciler import DEFAULT_TOLERANCE

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_HF_BASE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_MAX_PIXELS = 589824  # 576 * 32 * 32
DEFAULT_MAX_NEW_TOKENS = 1536
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class RawPrediction:
    """Raw single-page inference output with timing and serving model metadata."""

    raw_text: str
    latency_ms: float
    backend: str
    model_name: str
    model_version: str | None = None


class InvoiceInferenceBackend(Protocol):
    """Protocol implemented by all single-page invoice extraction backends."""

    backend_name: str
    model_name: str

    def extract_page_raw(self, image: Image.Image) -> RawPrediction:
        """Run single-page inference on an RGB Pillow image and return raw text + metadata."""
        ...


def _default_demo_extraction() -> InvoiceExtraction:
    return InvoiceExtraction(
        vendor_name="Acme Supplies Ltd",
        vendor_tax_id="US-12-3456789",
        invoice_number="INV-DEMO-0001",
        invoice_date="2026-01-15",
        due_date="2026-02-15",
        currency="USD",
        subtotal=Decimal("150.00"),
        discount_amount=None,
        shipping_amount=None,
        tax_amount=Decimal("15.00"),
        total_amount=Decimal("165.00"),
        line_items=[
            LineItem(
                description="Cloud Analytics Seat",
                quantity=Decimal("2"),
                unit_price=Decimal("50.00"),
                tax_rate=None,
                amount=Decimal("100.00"),
            ),
            LineItem(
                description="Priority Onboarding Package",
                quantity=Decimal("1"),
                unit_price=Decimal("50.00"),
                tax_rate=None,
                amount=Decimal("50.00"),
            ),
        ],
    )


class MockDemoBackend:
    """Deterministic offline CPU backend returning a balanced invoice fixture."""

    backend_name = "mock_demo"

    def __init__(
        self,
        *,
        model_name: str = "mock-demo-v1",
        fixture_extraction: InvoiceExtraction | None = None,
        raw_response_override: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._fixture = fixture_extraction or _default_demo_extraction()
        self._raw_override = raw_response_override

    def extract_page_raw(self, image: Image.Image) -> RawPrediction:
        start = time.perf_counter()
        _ = normalize_image(image)
        if self._raw_override is not None:
            raw_text = self._raw_override
        else:
            raw_text = json.dumps(self._fixture.model_dump(mode="json"))
        latency_ms = (time.perf_counter() - start) * 1000.0
        return RawPrediction(
            raw_text=raw_text,
            latency_ms=latency_ms,
            backend=self.backend_name,
            model_name=self.model_name,
            model_version=self.model_name,
        )


def _image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    normalize_image(image).save(buffer, format="PNG")
    return buffer.getvalue()


class GeminiFreeBackend:
    """Gemini API free-tier backend with RPM pacing, retries, and model_version logging."""

    backend_name = "gemini_free"

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        max_retries: int = 5,
        base_delay_seconds: float = 4.0,
        requests_per_minute: float = 10.0,
        max_output_tokens: int = 4096,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model_name = model_name
        self._api_key = api_key
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self.requests_per_minute = requests_per_minute
        self.max_output_tokens = max_output_tokens
        self._client = client
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request_ts: float | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        resolved_key = self._api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is required for GeminiFreeBackend when no client is injected."
            )
        from google import genai

        self._client = genai.Client(api_key=resolved_key)
        return self._client

    def _pace_request(self) -> None:
        if self.requests_per_minute <= 0:
            return
        min_interval = 60.0 / self.requests_per_minute
        now = self._clock()
        if self._last_request_ts is not None:
            elapsed = now - self._last_request_ts
            if elapsed < min_interval:
                self._sleep(min_interval - elapsed)
                now = self._clock()
        self._last_request_ts = now

    def extract_page_raw(self, image: Image.Image) -> RawPrediction:
        from google.genai import errors, types

        client = self._get_client()
        png_bytes = _image_to_png_bytes(image)
        contents = [
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            USER_PROMPT,
        ]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            max_output_tokens=self.max_output_tokens,
        )

        start = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace_request()
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0
                return RawPrediction(
                    raw_text=response.text or "",
                    latency_ms=latency_ms,
                    backend=self.backend_name,
                    model_name=self.model_name,
                    model_version=getattr(response, "model_version", None),
                )
            except errors.APIError as exc:
                last_error = exc
                status_code = getattr(exc, "code", None)
                if status_code not in _RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                    raise
                delay = self.base_delay_seconds * (2**attempt)
                self._sleep(delay)

        assert last_error is not None
        raise last_error


class HfQloraBackend:
    """Lazy-loaded Hugging Face 4-bit QLoRA backend supporting zero-shot and adapter runs."""

    backend_name = "hf_qlora"

    def __init__(
        self,
        *,
        base_model: str = DEFAULT_HF_BASE_MODEL,
        adapter_path: Path | str | None = None,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        model: Any | None = None,
        processor: Any | None = None,
    ) -> None:
        self.base_model = base_model
        self.model_name = base_model
        self.adapter_path = Path(adapter_path) if adapter_path is not None else None
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self._model = model
        self._processor = processor

    @property
    def model_version(self) -> str:
        """Identify zero-shot base model vs. fine-tuned adapter variant."""
        if self.adapter_path is not None:
            return f"{self.base_model}+adapter:{self.adapter_path.name}"
        return f"{self.base_model}:zero-shot"

    def _load_model(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        processor = AutoProcessor.from_pretrained(self.base_model)
        image_processor = getattr(processor, "image_processor", None)
        if image_processor is not None:
            shortest_edge = min(self.max_pixels, 256 * 32 * 32)
            size = getattr(image_processor, "size", None)
            if isinstance(size, dict) and "longest_edge" in size:
                image_processor.size = {
                    **size,
                    "longest_edge": self.max_pixels,
                    "shortest_edge": shortest_edge,
                }
            elif size is not None and hasattr(size, "longest_edge"):
                try:
                    size.longest_edge = self.max_pixels
                    if hasattr(size, "shortest_edge"):
                        size.shortest_edge = shortest_edge
                except (AttributeError, TypeError):
                    image_processor.size = {
                        "longest_edge": self.max_pixels,
                        "shortest_edge": shortest_edge,
                    }
            if hasattr(image_processor, "max_pixels"):
                image_processor.max_pixels = self.max_pixels
            if hasattr(image_processor, "min_pixels"):
                image_processor.min_pixels = shortest_edge
        model = AutoModelForImageTextToText.from_pretrained(
            self.base_model,
            quantization_config=bnb_config,
            dtype=torch.float16,
            attn_implementation="sdpa",
            device_map="auto",
        )
        if self.adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(self.adapter_path))
        model.eval()
        self._model = model
        self._processor = processor
        return model, processor

    def extract_page_raw(self, image: Image.Image) -> RawPrediction:
        model, processor = self._load_model()
        norm_image = cap_image_pixels(normalize_image(image), self.max_pixels)
        messages = build_vlm_messages(norm_image)
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(text=[prompt_text], images=[norm_image], return_tensors="pt")
        device = getattr(model, "device", None)
        if device is not None and isinstance(inputs, Mapping):
            moved: dict[str, Any] = {}
            for key, value in inputs.items():
                moved[key] = value.to(device) if hasattr(value, "to") else value
            inputs = moved

        inference_ctx: Any = nullcontext()
        if hasattr(inputs, "get") and hasattr(inputs.get("input_ids"), "shape"):
            input_len = int(inputs["input_ids"].shape[1])
        else:
            input_len = 0

        try:
            import torch

            inference_ctx = torch.inference_mode()
        except ImportError:
            pass

        start = time.perf_counter()
        with inference_ctx:
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        trimmed_ids = generated_ids[:, input_len:] if input_len > 0 else generated_ids
        decoded = processor.batch_decode(trimmed_ids, skip_special_tokens=True)
        raw_text = decoded[0] if decoded else ""
        latency_ms = (time.perf_counter() - start) * 1000.0
        return RawPrediction(
            raw_text=raw_text,
            latency_ms=latency_ms,
            backend=self.backend_name,
            model_name=self.model_name,
            model_version=self.model_version,
        )


def extract_invoice_page(
    backend: InvoiceInferenceBackend,
    image: Image.Image,
) -> tuple[InvoiceExtraction, RawPrediction]:
    """Run single-page extraction and validate into ``InvoiceExtraction``."""
    raw = backend.extract_page_raw(normalize_image(image))
    parsed = parse_and_repair_json(raw.raw_text)
    if not parsed.repaired_valid or parsed.extraction is None:
        raise ValueError(
            f"Backend {backend.backend_name!r} returned invalid invoice JSON: {parsed.error}"
        )
    return parsed.extraction, raw


def extract_invoice_document(
    source: Path | str | bytes,
    backend: InvoiceInferenceBackend,
    *,
    filename: str | None = None,
    dpi: int = DEFAULT_DPI,
    max_pages: int = MAX_PAGES,
    currency_tolerances: dict[str, Decimal] | None = None,
    default_tolerance: Decimal = DEFAULT_TOLERANCE,
) -> ExtractionResponse:
    """Rasterize an image or PDF, extract each page, merge, and reconcile (Approach 2)."""
    pages = rasterize_document(source, filename=filename, dpi=dpi, max_pages=max_pages)
    extractions: list[InvoiceExtraction] = []
    total_latency_ms = 0.0
    for page_image in pages:
        extraction, raw = extract_invoice_page(backend, page_image)
        extractions.append(extraction)
        total_latency_ms += raw.latency_ms

    merged, reconciliation = merge_and_reconcile(
        extractions,
        currency_tolerances=currency_tolerances,
        default_tolerance=default_tolerance,
    )
    return ExtractionResponse(
        extraction=merged,
        reconciliation=reconciliation,
        pages_processed=len(pages),
        backend=backend.backend_name,
        latency_ms=total_latency_ms,
    )


def create_backend(
    backend_name: str,
    config: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> InvoiceInferenceBackend:
    """Instantiate a configured inference backend by name."""
    cfg = config or {}
    if backend_name == "mock_demo":
        return MockDemoBackend(**overrides)
    if backend_name == "gemini_free":
        section = dict(cfg.get("gemini_free") or {})
        allowed = {
            "model_name",
            "api_key",
            "max_retries",
            "base_delay_seconds",
            "requests_per_minute",
            "max_output_tokens",
            "client",
            "sleep_fn",
            "clock_fn",
        }
        kwargs = {key: value for key, value in section.items() if key in allowed}
        kwargs.update(overrides)
        return GeminiFreeBackend(**kwargs)
    if backend_name == "hf_qlora":
        section = dict(cfg.get("hf_qlora") or {})
        allowed = {
            "base_model",
            "adapter_path",
            "max_pixels",
            "max_new_tokens",
            "model",
            "processor",
        }
        kwargs = {key: value for key, value in section.items() if key in allowed}
        kwargs.update(overrides)
        return HfQloraBackend(**kwargs)
    raise ValueError(
        f"Unsupported inference backend {backend_name!r}. "
        "Expected one of: 'mock_demo', 'gemini_free', 'hf_qlora'."
    )
