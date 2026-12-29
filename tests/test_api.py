"""Integration tests for the FastAPI invoice extraction service."""

import io
import json
from decimal import Decimal
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.inference import MockDemoBackend, RawPrediction
from src.api.main import create_app
from src.data.preprocess import MAX_PAGES
from src.schemas.invoice import ExtractionResponse, InvoiceExtraction, LineItem


def _make_image_bytes(fmt: str, size: tuple[int, int] = (40, 24)) -> bytes:
    img = Image.new("RGB", size, (240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_pdf_bytes(page_count: int) -> bytes:
    with pymupdf.open() as doc:
        for idx in range(page_count):
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 72), f"Synthetic Invoice Page {idx + 1}")
        return doc.tobytes()


class _SequentialStubBackend:
    """Stub backend returning pre-defined per-page invoice extractions in order."""

    backend_name = "mock_demo"
    model_name = "sequential-stub-v1"

    def __init__(self, pages: list[InvoiceExtraction]) -> None:
        self._pages = pages
        self._index = 0

    def extract_page_raw(self, image: Image.Image) -> RawPrediction:
        extraction = self._pages[self._index]
        self._index += 1
        return RawPrediction(
            raw_text=json.dumps(extraction.model_dump(mode="json")),
            latency_ms=1.0,
            backend=self.backend_name,
            model_name=self.model_name,
            model_version=self.model_name,
        )


class _FailingStubBackend:
    """Stub backend raising an external runtime error."""

    backend_name = "mock_demo"
    model_name = "failing-stub-v1"

    def extract_page_raw(self, image: Image.Image) -> RawPrediction:
        raise RuntimeError("sensitive internal detail should not leak")


def _client_with_mock(**kwargs: object) -> TestClient:
    backend = kwargs.pop("backend", MockDemoBackend())
    return TestClient(create_app(backend=backend, **kwargs))


def test_health_endpoint_reports_backend_metadata_and_limits() -> None:
    client = _client_with_mock()

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["backend"] == "mock_demo"
    assert payload["model_name"] == "mock-demo-v1"
    assert payload["max_pages"] == MAX_PAGES
    assert payload["max_file_size_mb"] > 0


@pytest.mark.parametrize(
    ("filename", "fmt", "mime"),
    [
        ("invoice.png", "PNG", "image/png"),
        ("invoice.jpg", "JPEG", "image/jpeg"),
        ("invoice.jpeg", "JPEG", "image/jpeg"),
        ("invoice.webp", "WEBP", "image/webp"),
    ],
)
def test_extract_single_image_returns_valid_balanced_response(
    filename: str, fmt: str, mime: str
) -> None:
    client = _client_with_mock()
    image_bytes = _make_image_bytes(fmt)

    response = client.post("/extract", files={"file": (filename, image_bytes, mime)})

    assert response.status_code == 200
    parsed = ExtractionResponse.model_validate(response.json())
    assert parsed.pages_processed == 1
    assert parsed.backend == "mock_demo"
    assert parsed.latency_ms >= 0.0
    assert parsed.extraction.invoice_number == "INV-DEMO-0001"
    assert parsed.extraction.total_amount == Decimal("165.00")
    assert len(parsed.extraction.line_items) == 2
    assert parsed.reconciliation.is_valid is True
    assert parsed.reconciliation.needs_review is False


def test_extract_multipage_pdf_with_mock_demo_flags_reconciliation_mismatch() -> None:
    client = _client_with_mock()
    pdf_bytes = _make_pdf_bytes(2)

    response = client.post(
        "/extract",
        files={"file": ("two_page.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200
    parsed = ExtractionResponse.model_validate(response.json())
    assert parsed.pages_processed == 2
    assert len(parsed.extraction.line_items) == 4
    assert parsed.reconciliation.is_valid is False
    assert parsed.reconciliation.needs_review is True
    line_sum = next(c for c in parsed.reconciliation.checks if c.name == "line_sum_check")
    assert line_sum.status == "failed"


def test_extract_multipage_pdf_merges_and_balances_across_pages() -> None:
    page1 = InvoiceExtraction(
        vendor_name="Northwind Corp",
        vendor_tax_id="US-99-0001112",
        invoice_number="INV-MP-42",
        invoice_date="2026-03-01",
        currency="USD",
        line_items=[
            LineItem(
                description="Page 1 Service",
                quantity=Decimal("1"),
                unit_price=Decimal("100.00"),
                amount=Decimal("100.00"),
            )
        ],
    )
    page2 = InvoiceExtraction(
        subtotal=Decimal("150.00"),
        tax_amount=Decimal("15.00"),
        total_amount=Decimal("165.00"),
        line_items=[
            LineItem(
                description="Page 2 Service",
                quantity=Decimal("2"),
                unit_price=Decimal("25.00"),
                amount=Decimal("50.00"),
            )
        ],
    )
    client = _client_with_mock(backend=_SequentialStubBackend([page1, page2]), dpi=72)
    pdf_bytes = _make_pdf_bytes(2)

    response = client.post(
        "/extract",
        files={"file": ("balanced_mp.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200
    parsed = ExtractionResponse.model_validate(response.json())
    assert parsed.pages_processed == 2
    assert parsed.extraction.vendor_name == "Northwind Corp"
    assert parsed.extraction.invoice_number == "INV-MP-42"
    assert parsed.extraction.total_amount == Decimal("165.00")
    assert [item.description for item in parsed.extraction.line_items] == [
        "Page 1 Service",
        "Page 2 Service",
    ]
    assert parsed.reconciliation.is_valid is True
    assert parsed.reconciliation.needs_review is False


def test_extract_pdf_at_exact_max_pages_succeeds() -> None:
    client = _client_with_mock(dpi=72)
    pdf_bytes = _make_pdf_bytes(MAX_PAGES)

    response = client.post(
        "/extract",
        files={"file": ("exact_cap.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200
    parsed = ExtractionResponse.model_validate(response.json())
    assert parsed.pages_processed == MAX_PAGES


def test_extract_pdf_exceeding_max_pages_returns_400() -> None:
    client = _client_with_mock(dpi=72)
    pdf_bytes = _make_pdf_bytes(MAX_PAGES + 1)

    response = client.post(
        "/extract",
        files={"file": ("too_many.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 400
    assert "MAX_PAGES" in response.json()["detail"]
    assert str(MAX_PAGES) in response.json()["detail"]


def test_extract_unsupported_file_type_returns_400() -> None:
    client = _client_with_mock()

    response = client.post(
        "/extract",
        files={"file": ("notes.txt", b"not an invoice", "text/plain")},
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


@pytest.mark.parametrize(
    ("filename", "payload", "mime"),
    [
        ("empty.png", b"", "image/png"),
        ("corrupt.png", b"not-a-valid-png", "image/png"),
        ("corrupt.pdf", b"%PDF-broken", "application/pdf"),
    ],
)
def test_extract_empty_or_corrupted_file_returns_400(
    filename: str, payload: bytes, mime: str
) -> None:
    client = _client_with_mock()

    response = client.post("/extract", files={"file": (filename, payload, mime)})

    assert response.status_code == 400


def test_extract_exceeding_max_file_size_returns_400() -> None:
    client = _client_with_mock(max_file_size_bytes=128)
    oversized = _make_image_bytes("PNG", size=(200, 200))
    assert len(oversized) > 128

    response = client.post("/extract", files={"file": ("big.png", oversized, "image/png")})

    assert response.status_code == 400
    assert "maximum allowed size" in response.json()["detail"]


def test_extract_backend_malformed_json_returns_502() -> None:
    client = _client_with_mock(backend=MockDemoBackend(raw_response_override="not-json"))
    image_bytes = _make_image_bytes("PNG")

    response = client.post("/extract", files={"file": ("invoice.png", image_bytes, "image/png")})

    assert response.status_code == 502
    assert "invalid extraction payload" in response.json()["detail"]


def test_extract_backend_runtime_error_returns_502_without_leaking_details() -> None:
    client = _client_with_mock(backend=_FailingStubBackend())
    image_bytes = _make_image_bytes("PNG")

    response = client.post("/extract", files={"file": ("invoice.png", image_bytes, "image/png")})

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail == "Inference backend request failed."
    assert "sensitive" not in detail


def test_static_web_mount_serves_index_without_shadowing_api(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<html><body>InvoiceVLM UI</body></html>", "utf-8")
    client = _client_with_mock(web_dir=tmp_path)

    root_resp = client.get("/")
    health_resp = client.get("/health")
    extract_resp = client.post(
        "/extract",
        files={"file": ("invoice.png", _make_image_bytes("PNG"), "image/png")},
    )

    assert root_resp.status_code == 200
    assert "InvoiceVLM UI" in root_resp.text
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert extract_resp.status_code == 200


def test_default_web_directory_assets_served_alongside_api() -> None:
    client = _client_with_mock()

    root_resp = client.get("/")
    css_resp = client.get("/styles.css")
    js_resp = client.get("/app.js")
    health_resp = client.get("/health")
    extract_resp = client.post(
        "/extract",
        files={"file": ("invoice.png", _make_image_bytes("PNG"), "image/png")},
    )

    assert root_resp.status_code == 200
    assert "InvoiceVLM-IDP" in root_resp.text
    assert css_resp.status_code == 200
    assert js_resp.status_code == 200
    assert health_resp.status_code == 200
    assert extract_resp.status_code == 200
