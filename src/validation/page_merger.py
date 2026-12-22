"""Deterministic multi-page invoice extraction merger (Approach 2)."""

from decimal import Decimal
from typing import Any

from src.schemas.invoice import InvoiceExtraction, ReconciliationResult
from src.validation.reconciler import DEFAULT_TOLERANCE, reconcile_invoice

HEADER_FIELDS: tuple[str, ...] = (
    "vendor_name",
    "vendor_tax_id",
    "invoice_number",
    "invoice_date",
    "due_date",
    "currency",
)

TOTAL_FIELDS: tuple[str, ...] = (
    "subtotal",
    "discount_amount",
    "shipping_amount",
    "tax_amount",
    "total_amount",
)


def _first_present(pages: list[InvoiceExtraction], field_name: str) -> Any:
    """Return the first non-null (and non-blank string) value scanning pages 0 -> N-1."""
    for page in pages:
        value = getattr(page, field_name)
        if value is None:
            continue
        if isinstance(value, str) and value.strip() == "":
            continue
        return value
    return None


def _last_present(pages: list[InvoiceExtraction], field_name: str) -> Any:
    """Return the last non-null value scanning pages N-1 -> 0."""
    for page in reversed(pages):
        value = getattr(page, field_name)
        if value is not None:
            return value
    return None


def merge_pages(pages: list[InvoiceExtraction]) -> InvoiceExtraction:
    """Merge per-page extractions deterministically into a single invoice.

    - Header fields: first non-null value scanning pages ``0 -> N-1``.
    - ``line_items``: concatenated sequentially in page order ``0 -> N-1``.
    - Summary totals: last non-null value scanning pages ``N-1 -> 0``.
    """
    if not pages:
        raise ValueError("pages must contain at least one InvoiceExtraction.")
    if len(pages) == 1:
        return pages[0].model_copy(deep=True)

    merged: dict[str, Any] = {field: _first_present(pages, field) for field in HEADER_FIELDS}
    merged["line_items"] = [
        item.model_copy(deep=True) for page in pages for item in page.line_items
    ]
    for field in TOTAL_FIELDS:
        merged[field] = _last_present(pages, field)
    return InvoiceExtraction(**merged)


def merge_and_reconcile(
    pages: list[InvoiceExtraction],
    *,
    currency_tolerances: dict[str, Decimal] | None = None,
    default_tolerance: Decimal = DEFAULT_TOLERANCE,
) -> tuple[InvoiceExtraction, ReconciliationResult]:
    """Merge per-page extractions and run deterministic financial reconciliation."""
    merged = merge_pages(pages)
    reconciliation = reconcile_invoice(
        merged,
        currency_tolerances=currency_tolerances,
        default_tolerance=default_tolerance,
    )
    return merged, reconciliation
