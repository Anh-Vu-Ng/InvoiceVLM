"""Canonical Pydantic v2 schemas for invoice extraction and reconciliation."""

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LineItem(BaseModel):
    """Single extracted invoice line item."""

    model_config = ConfigDict(allow_inf_nan=False)

    description: str
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    tax_rate: Decimal | None = None
    amount: Decimal | None = None


class InvoiceExtraction(BaseModel):
    """Canonical structured B2B invoice extraction payload."""

    model_config = ConfigDict(allow_inf_nan=False)

    vendor_name: str | None = None
    vendor_tax_id: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    due_date: str | None = None
    currency: str | None = None
    subtotal: Decimal | None = None
    discount_amount: Decimal | None = Field(default=None, ge=Decimal("0"))
    shipping_amount: Decimal | None = None
    tax_amount: Decimal | None = None
    total_amount: Decimal | None = None
    line_items: list[LineItem] = Field(default_factory=list)


class CheckResult(BaseModel):
    """Outcome of a single deterministic accounting invariant check."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str
    status: Literal["passed", "failed", "skipped"]
    expected: Decimal | None = None
    actual: Decimal | None = None
    delta: Decimal | None = None
    message: str


class ReconciliationResult(BaseModel):
    """Aggregate financial reconciliation outcome for an invoice."""

    is_valid: bool
    needs_review: bool
    checks: list[CheckResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ExtractionResponse(BaseModel):
    """API response envelope returned by the extraction service."""

    model_config = ConfigDict(allow_inf_nan=False)

    extraction: InvoiceExtraction
    reconciliation: ReconciliationResult
    pages_processed: int = Field(ge=1)
    backend: str
    latency_ms: float = Field(ge=0.0)
