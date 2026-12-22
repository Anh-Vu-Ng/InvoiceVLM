"""Unit tests for canonical Pydantic v2 invoice extraction and API schemas."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.schemas.invoice import (
    CheckResult,
    ExtractionResponse,
    InvoiceExtraction,
    LineItem,
    ReconciliationResult,
)


class TestLineItem:
    def test_requires_description_and_defaults_optional_fields_to_none(self) -> None:
        item = LineItem(description="Cloud hosting")

        assert item.description == "Cloud hosting"
        assert item.quantity is None
        assert item.unit_price is None
        assert item.tax_rate is None
        assert item.amount is None

    def test_missing_description_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            LineItem()  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        "bad_value", [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")]
    )
    def test_rejects_non_finite_decimals(self, bad_value: Decimal) -> None:
        with pytest.raises(ValidationError):
            LineItem(description="Invalid row", amount=bad_value)

    def test_allows_negative_amount_for_credits_or_adjustments(self) -> None:
        item = LineItem(
            description="Credit memo adjustment",
            quantity=Decimal("1"),
            unit_price=Decimal("-25.50"),
            amount=Decimal("-25.50"),
        )

        assert item.amount == Decimal("-25.50")


class TestInvoiceExtraction:
    def test_empty_invoice_allows_all_optional_fields_none(self) -> None:
        invoice = InvoiceExtraction()

        assert invoice.vendor_name is None
        assert invoice.vendor_tax_id is None
        assert invoice.invoice_number is None
        assert invoice.invoice_date is None
        assert invoice.due_date is None
        assert invoice.currency is None
        assert invoice.subtotal is None
        assert invoice.discount_amount is None
        assert invoice.shipping_amount is None
        assert invoice.tax_amount is None
        assert invoice.total_amount is None
        assert invoice.line_items == []

    def test_full_invoice_preserves_decimal_precision_on_json_roundtrip(self) -> None:
        invoice = InvoiceExtraction(
            vendor_name="Acme Corp",
            vendor_tax_id="US-12-3456789",
            invoice_number="INV-2026-001",
            invoice_date="2026-03-25",
            due_date="2026-04-24",
            currency="USD",
            subtotal=Decimal("199.90"),
            discount_amount=Decimal("10.00"),
            shipping_amount=Decimal("5.50"),
            tax_amount=Decimal("19.99"),
            total_amount=Decimal("215.39"),
            line_items=[
                LineItem(
                    description="Widget Pro",
                    quantity=Decimal("10"),
                    unit_price=Decimal("19.99"),
                    tax_rate=Decimal("10"),
                    amount=Decimal("199.90"),
                )
            ],
        )

        payload = invoice.model_dump_json()
        restored = InvoiceExtraction.model_validate_json(payload)

        assert restored == invoice
        assert restored.subtotal == Decimal("199.90")
        assert restored.total_amount == Decimal("215.39")
        assert restored.line_items[0].unit_price == Decimal("19.99")

    def test_discount_amount_rejects_negative_value(self) -> None:
        with pytest.raises(ValidationError):
            InvoiceExtraction(discount_amount=Decimal("-10.00"))

    def test_discount_amount_accepts_zero_and_positive(self) -> None:
        zero_discount = InvoiceExtraction(discount_amount=Decimal("0"))
        positive_discount = InvoiceExtraction(discount_amount=Decimal("12.34"))

        assert zero_discount.discount_amount == Decimal("0")
        assert positive_discount.discount_amount == Decimal("12.34")

    def test_model_json_schema_generates_object_contract(self) -> None:
        schema = InvoiceExtraction.model_json_schema()

        assert schema["type"] == "object"
        assert "line_items" in schema["properties"]
        assert "total_amount" in schema["properties"]
        assert "$defs" in schema
        assert "LineItem" in schema["$defs"]


class TestReconciliationModels:
    @pytest.mark.parametrize("status", ["passed", "failed", "skipped"])
    def test_check_result_accepts_valid_statuses(self, status: str) -> None:
        check = CheckResult(
            name="total_balance_check",
            status=status,  # type: ignore[arg-type]
            message="Checked balance",
        )

        assert check.status == status
        assert check.expected is None
        assert check.actual is None
        assert check.delta is None

    def test_check_result_rejects_invalid_status(self) -> None:
        with pytest.raises(ValidationError):
            CheckResult(
                name="total_balance_check",
                status="warning",  # type: ignore[arg-type]
                message="Invalid status",
            )

    def test_reconciliation_result_defaults_lists_to_empty(self) -> None:
        result = ReconciliationResult(is_valid=True, needs_review=False)

        assert result.checks == []
        assert result.warnings == []


class TestExtractionResponse:
    def test_extraction_response_validates_bounds_and_roundtrips_json(self) -> None:
        response = ExtractionResponse(
            extraction=InvoiceExtraction(
                vendor_name="Acme Corp",
                currency="USD",
                total_amount=Decimal("100.00"),
            ),
            reconciliation=ReconciliationResult(
                is_valid=True,
                needs_review=False,
                checks=[
                    CheckResult(
                        name="total_balance_check",
                        status="skipped",
                        message="Missing subtotal",
                    )
                ],
                warnings=[],
            ),
            pages_processed=2,
            backend="mock_demo",
            latency_ms=42.5,
        )

        restored = ExtractionResponse.model_validate_json(response.model_dump_json())

        assert restored == response
        assert restored.extraction.total_amount == Decimal("100.00")

    def test_extraction_response_rejects_zero_pages_or_negative_latency(self) -> None:
        reconciliation = ReconciliationResult(is_valid=False, needs_review=True)
        extraction = InvoiceExtraction()

        with pytest.raises(ValidationError):
            ExtractionResponse(
                extraction=extraction,
                reconciliation=reconciliation,
                pages_processed=0,
                backend="mock_demo",
                latency_ms=10.0,
            )

        with pytest.raises(ValidationError):
            ExtractionResponse(
                extraction=extraction,
                reconciliation=reconciliation,
                pages_processed=1,
                backend="mock_demo",
                latency_ms=-0.1,
            )
