"""Unit tests for PyMuPDF document rasterizer and deterministic multi-page merger."""

import io
from decimal import Decimal
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from src.data.preprocess import (
    DEFAULT_DPI,
    MAX_PAGES,
    normalize_image,
    rasterize_document,
    rasterize_image_bytes,
    rasterize_pdf_bytes,
)
from src.schemas.invoice import InvoiceExtraction, LineItem
from src.validation.page_merger import merge_and_reconcile, merge_pages


def _make_pdf_bytes(page_count: int) -> bytes:
    """Create a synthetic A4 PDF in memory with the requested number of pages."""
    with pymupdf.open() as doc:
        for idx in range(page_count):
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 72), f"Synthetic Invoice Page {idx + 1}")
        return doc.tobytes()


def _make_image_bytes(
    fmt: str,
    *,
    mode: str = "RGB",
    size: tuple[int, int] = (20, 10),
    color: tuple[int, ...] = (255, 0, 0),
    exif_orientation: int | None = None,
) -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        save_kwargs["exif"] = exif
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


class TestPreprocessAndRasterizer:
    @pytest.mark.parametrize(
        ("ext", "fmt"),
        [(".png", "PNG"), (".jpg", "JPEG"), (".jpeg", "JPEG"), (".webp", "WEBP")],
    )
    def test_rasterize_document_supports_image_paths_and_bytes(
        self, tmp_path: Path, ext: str, fmt: str
    ) -> None:
        raw = _make_image_bytes(fmt)
        path = tmp_path / f"invoice{ext}"
        path.write_bytes(raw)

        from_path = rasterize_document(path)
        from_bytes = rasterize_document(raw, filename=f"upload{ext}")

        assert len(from_path) == 1
        assert from_path[0].mode == "RGB"
        assert from_path[0].size == (20, 10)
        assert len(from_bytes) == 1
        assert from_bytes[0].mode == "RGB"
        assert from_bytes[0].size == (20, 10)

    def test_exif_orientation_transposes_image_dimensions(self) -> None:
        raw = _make_image_bytes("JPEG", size=(20, 10), exif_orientation=6)

        images = rasterize_image_bytes(raw)

        assert len(images) == 1
        assert images[0].mode == "RGB"
        assert images[0].size == (10, 20)

    def test_rgba_transparency_composites_onto_white_background(self) -> None:
        rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))

        normalized = normalize_image(rgba)

        assert normalized.mode == "RGB"
        assert normalized.getpixel((0, 0)) == (255, 255, 255)

    def test_rasterize_multipage_pdf_scales_with_dpi(self) -> None:
        pdf_bytes = _make_pdf_bytes(3)

        pages_200 = rasterize_pdf_bytes(pdf_bytes, dpi=DEFAULT_DPI)
        pages_72 = rasterize_pdf_bytes(pdf_bytes, dpi=72)

        assert len(pages_200) == 3
        assert all(page.mode == "RGB" for page in pages_200)
        assert pages_200[0].size == (1653, 2339)
        assert pages_72[0].width < pages_200[0].width
        assert pages_72[0].height < pages_200[0].height

    def test_pdf_max_pages_limit_allows_exact_cap_and_rejects_above(self) -> None:
        exact_cap = _make_pdf_bytes(MAX_PAGES)
        above_cap = _make_pdf_bytes(MAX_PAGES + 1)

        assert len(rasterize_pdf_bytes(exact_cap)) == MAX_PAGES
        with pytest.raises(ValueError, match=str(MAX_PAGES)):
            rasterize_pdf_bytes(above_cap)

        three_page_pdf = _make_pdf_bytes(3)
        with pytest.raises(ValueError, match="2"):
            rasterize_pdf_bytes(three_page_pdf, max_pages=2)

    def test_rejects_invalid_inputs_with_explicit_errors(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing.pdf"
        with pytest.raises(FileNotFoundError):
            rasterize_document(missing)

        unsupported = tmp_path / "notes.txt"
        unsupported.write_text("hello", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported"):
            rasterize_document(unsupported)

        with pytest.raises(ValueError, match="filename"):
            rasterize_document(b"%PDF-1.4")

        with pytest.raises(ValueError):
            rasterize_pdf_bytes(b"not a valid pdf")

        with pytest.raises(ValueError):
            rasterize_image_bytes(b"not a valid image")


class TestPageMerger:
    def test_merge_pages_rejects_empty_list(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            merge_pages([])

    def test_single_page_passthrough_returns_independent_copy(self) -> None:
        page = InvoiceExtraction(
            vendor_name="Acme Corp",
            currency="USD",
            total_amount=Decimal("50.00"),
            line_items=[LineItem(description="Item A", amount=Decimal("50.00"))],
        )

        merged = merge_pages([page])

        assert merged == page
        merged.line_items[0].description = "Mutated"
        assert page.line_items[0].description == "Item A"

    def test_multipage_merge_uses_first_header_ordered_items_and_last_totals(self) -> None:
        page_0 = InvoiceExtraction(
            vendor_name="Acme Corp",
            vendor_tax_id="TAX-001",
            invoice_number="INV-99",
            invoice_date="2026-03-01",
            due_date=None,
            currency="USD",
            subtotal=Decimal("100.00"),
            total_amount=Decimal("100.00"),
            line_items=[LineItem(description="Row 1", amount=Decimal("100.00"))],
        )
        page_1 = InvoiceExtraction(
            vendor_name="Conflicting Header",
            due_date="2026-03-31",
            currency="EUR",
            subtotal=Decimal("220.00"),
            discount_amount=Decimal("10.00"),
            line_items=[LineItem(description="Row 2", amount=Decimal("120.00"))],
        )
        page_2 = InvoiceExtraction(
            due_date="2026-04-30",
            subtotal=Decimal("300.00"),
            shipping_amount=Decimal("15.00"),
            tax_amount=Decimal("30.00"),
            total_amount=Decimal("335.00"),
            line_items=[LineItem(description="Row 3", amount=Decimal("80.00"))],
        )

        merged = merge_pages([page_0, page_1, page_2])

        assert merged.vendor_name == "Acme Corp"
        assert merged.vendor_tax_id == "TAX-001"
        assert merged.invoice_number == "INV-99"
        assert merged.invoice_date == "2026-03-01"
        assert merged.due_date == "2026-03-31"
        assert merged.currency == "USD"
        assert [item.description for item in merged.line_items] == ["Row 1", "Row 2", "Row 3"]
        assert merged.subtotal == Decimal("300.00")
        assert merged.discount_amount == Decimal("10.00")
        assert merged.shipping_amount == Decimal("15.00")
        assert merged.tax_amount == Decimal("30.00")
        assert merged.total_amount == Decimal("335.00")

    def test_merge_and_reconcile_passes_for_complete_two_page_invoice(self) -> None:
        page_0 = InvoiceExtraction(
            vendor_name="Acme Corp",
            currency="USD",
            line_items=[
                LineItem(
                    description="Service A",
                    quantity=Decimal("1"),
                    unit_price=Decimal("100.00"),
                    amount=Decimal("100.00"),
                )
            ],
        )
        page_1 = InvoiceExtraction(
            subtotal=Decimal("250.00"),
            tax_amount=Decimal("25.00"),
            total_amount=Decimal("275.00"),
            line_items=[
                LineItem(
                    description="Service B",
                    quantity=Decimal("1"),
                    unit_price=Decimal("50.00"),
                    amount=Decimal("50.00"),
                ),
                LineItem(
                    description="Service C",
                    quantity=Decimal("1"),
                    unit_price=Decimal("100.00"),
                    amount=Decimal("100.00"),
                ),
            ],
        )

        merged, reconciliation = merge_and_reconcile([page_0, page_1])

        assert len(merged.line_items) == 3
        assert reconciliation.is_valid is True
        assert reconciliation.needs_review is False

    def test_merge_and_reconcile_flags_missing_item_across_page_break(self) -> None:
        page_0 = InvoiceExtraction(
            vendor_name="Acme Corp",
            currency="USD",
            line_items=[LineItem(description="Service A", amount=Decimal("100.00"))],
        )
        page_1 = InvoiceExtraction(
            subtotal=Decimal("250.00"),
            tax_amount=Decimal("25.00"),
            total_amount=Decimal("275.00"),
            # Simulated dropped $50 row at the page break
            line_items=[LineItem(description="Service C", amount=Decimal("100.00"))],
        )

        merged, reconciliation = merge_and_reconcile([page_0, page_1])
        line_sum_check = next(
            check for check in reconciliation.checks if check.name == "line_sum_check"
        )

        assert len(merged.line_items) == 2
        assert line_sum_check.status == "failed"
        assert line_sum_check.expected == Decimal("250.00")
        assert line_sum_check.actual == Decimal("200.00")
        assert line_sum_check.delta == Decimal("-50.00")
        assert reconciliation.needs_review is True
        assert reconciliation.is_valid is False
