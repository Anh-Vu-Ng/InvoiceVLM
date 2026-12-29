"""Currency-aware deterministic financial reconciliation engine."""

from decimal import Decimal

from src.schemas.invoice import CheckResult, InvoiceExtraction, ReconciliationResult

DEFAULT_TOLERANCE = Decimal("0.05")

CURRENCY_TOLERANCE: dict[str, Decimal] = {
    "USD": Decimal("0.05"),
    "EUR": Decimal("0.05"),
    "GBP": Decimal("0.05"),
    "JPY": Decimal("100"),
    "VND": Decimal("100"),
}


def tolerance_for(
    currency: str | None,
    *,
    currency_tolerances: dict[str, Decimal] | None = None,
    default_tolerance: Decimal = DEFAULT_TOLERANCE,
) -> Decimal:
    """Return reconciliation tolerance appropriate for the ISO 4217 currency."""
    if currency is None:
        return default_tolerance
    code = currency.strip().upper()
    if not code:
        return default_tolerance
    table = CURRENCY_TOLERANCE if currency_tolerances is None else currency_tolerances
    return table.get(code, default_tolerance)


def _check_line_sum(invoice: InvoiceExtraction, tol: Decimal) -> tuple[CheckResult, str | None]:
    if not invoice.line_items:
        return (
            CheckResult(
                name="line_sum_check",
                status="skipped",
                message="Skipped: requires line_items and subtotal or total_amount.",
            ),
            None,
        )
    if any(item.amount is None for item in invoice.line_items):
        return (
            CheckResult(
                name="line_sum_check",
                status="skipped",
                message="Skipped: one or more line items are missing amount.",
            ),
            None,
        )

    line_sum = sum(
        (item.amount for item in invoice.line_items if item.amount is not None),
        start=Decimal("0"),
    )

    if invoice.subtotal is None:
        if invoice.total_amount is None:
            return (
                CheckResult(
                    name="line_sum_check",
                    status="skipped",
                    message="Skipped: requires subtotal or total_amount.",
                ),
                None,
            )
        tax = invoice.tax_amount if invoice.tax_amount is not None else Decimal("0")
        shipping = invoice.shipping_amount if invoice.shipping_amount is not None else Decimal("0")
        discount = invoice.discount_amount if invoice.discount_amount is not None else Decimal("0")
        expected_total = line_sum + tax + shipping - discount
        balanced_delta = expected_total - invoice.total_amount
        if abs(balanced_delta) <= tol:
            return (
                CheckResult(
                    name="line_sum_check",
                    status="passed",
                    expected=invoice.total_amount,
                    actual=expected_total,
                    delta=balanced_delta,
                    message=(
                        "Subtotal missing; line sum plus tax/shipping minus discount "
                        "matches total_amount within tolerance."
                    ),
                ),
                "line_sum_checked_against_total",
            )
        total_delta = line_sum - invoice.total_amount
        if abs(total_delta) <= tol:
            warning = (
                "tax_inclusive_lines"
                if invoice.tax_amount is not None
                else "line_sum_checked_against_total"
            )
            return (
                CheckResult(
                    name="line_sum_check",
                    status="passed",
                    expected=invoice.total_amount,
                    actual=line_sum,
                    delta=total_delta,
                    message=(
                        "Subtotal missing; sum of line item amounts matches total_amount "
                        "within tolerance."
                    ),
                ),
                warning,
            )
        return (
            CheckResult(
                name="line_sum_check",
                status="failed",
                expected=invoice.total_amount,
                actual=expected_total,
                delta=balanced_delta,
                message=(
                    f"Subtotal missing; line sum adjusted total {expected_total} does not match "
                    f"total_amount {invoice.total_amount} (tol={tol})."
                ),
            ),
            None,
        )

    subtotal_delta = line_sum - invoice.subtotal
    if abs(subtotal_delta) <= tol:
        return (
            CheckResult(
                name="line_sum_check",
                status="passed",
                expected=invoice.subtotal,
                actual=line_sum,
                delta=subtotal_delta,
                message="Sum of line item amounts matches subtotal within tolerance.",
            ),
            None,
        )

    if invoice.total_amount is not None:
        total_delta = line_sum - invoice.total_amount
        if abs(total_delta) <= tol:
            return (
                CheckResult(
                    name="line_sum_check",
                    status="passed",
                    expected=invoice.total_amount,
                    actual=line_sum,
                    delta=total_delta,
                    message=(
                        "Sum of line item amounts matches total_amount rather than subtotal "
                        "(tax-inclusive line items)."
                    ),
                ),
                "tax_inclusive_lines",
            )

    return (
        CheckResult(
            name="line_sum_check",
            status="failed",
            expected=invoice.subtotal,
            actual=line_sum,
            delta=subtotal_delta,
            message=f"Line sum {line_sum} does not match subtotal {invoice.subtotal} (tol={tol}).",
        ),
        None,
    )


def _check_total_balance(invoice: InvoiceExtraction, tol: Decimal) -> CheckResult:
    if invoice.subtotal is None or invoice.tax_amount is None or invoice.total_amount is None:
        return CheckResult(
            name="total_balance_check",
            status="skipped",
            message="Skipped: requires subtotal, tax_amount, and total_amount.",
        )

    discount = invoice.discount_amount if invoice.discount_amount is not None else Decimal("0")
    shipping = invoice.shipping_amount if invoice.shipping_amount is not None else Decimal("0")
    expected = invoice.subtotal + invoice.tax_amount + shipping - discount
    actual = invoice.total_amount
    delta = actual - expected

    if abs(delta) <= tol:
        return CheckResult(
            name="total_balance_check",
            status="passed",
            expected=expected,
            actual=actual,
            delta=delta,
            message="Invoice totals balance within tolerance.",
        )
    return CheckResult(
        name="total_balance_check",
        status="failed",
        expected=expected,
        actual=actual,
        delta=delta,
        message=f"Computed total {expected} does not match total_amount {actual} (tol={tol}).",
    )


def _check_line_math(invoice: InvoiceExtraction, tol: Decimal) -> CheckResult:
    checkable = [
        (idx, item)
        for idx, item in enumerate(invoice.line_items)
        if item.quantity is not None and item.unit_price is not None and item.amount is not None
    ]
    if not checkable:
        return CheckResult(
            name="line_math_check",
            status="skipped",
            message="Skipped: no line items have quantity, unit_price, and amount.",
        )

    sum_expected = Decimal("0")
    sum_actual = Decimal("0")
    failures: list[tuple[int, Decimal, Decimal, Decimal]] = []

    for idx, item in checkable:
        assert item.quantity is not None and item.unit_price is not None and item.amount is not None
        net_expected = item.quantity * item.unit_price
        net_delta = item.amount - net_expected
        if abs(net_delta) <= tol:
            sum_expected += net_expected
            sum_actual += item.amount
            continue

        if item.tax_rate is not None:
            gross_expected = net_expected * (Decimal("1") + item.tax_rate / Decimal("100"))
            gross_delta = item.amount - gross_expected
            if abs(gross_delta) <= tol:
                sum_expected += gross_expected
                sum_actual += item.amount
                continue
            closest_expected, closest_delta = (
                (gross_expected, gross_delta)
                if abs(gross_delta) < abs(net_delta)
                else (net_expected, net_delta)
            )
            failures.append((idx, closest_expected, item.amount, closest_delta))
            continue

        failures.append((idx, net_expected, item.amount, net_delta))

    if failures:
        worst_idx, worst_expected, worst_actual, worst_delta = max(
            failures, key=lambda entry: abs(entry[3])
        )
        failed_indices = ", ".join(str(entry[0]) for entry in failures)
        return CheckResult(
            name="line_math_check",
            status="failed",
            expected=worst_expected,
            actual=worst_actual,
            delta=worst_delta,
            message=(
                f"Line item math mismatch at row index(es): {failed_indices} "
                f"(worst row {worst_idx}, tol={tol})."
            ),
        )

    return CheckResult(
        name="line_math_check",
        status="passed",
        expected=sum_expected,
        actual=sum_actual,
        delta=sum_actual - sum_expected,
        message=f"All {len(checkable)} checkable line item(s) match within tolerance.",
    )


def reconcile_invoice(
    invoice: InvoiceExtraction,
    *,
    currency_tolerances: dict[str, Decimal] | None = None,
    default_tolerance: Decimal = DEFAULT_TOLERANCE,
) -> ReconciliationResult:
    """Run deterministic accounting invariant checks against an extracted invoice."""
    tol = tolerance_for(
        invoice.currency,
        currency_tolerances=currency_tolerances,
        default_tolerance=default_tolerance,
    )
    line_sum_check, line_sum_warning = _check_line_sum(invoice, tol)
    total_balance_check = _check_total_balance(invoice, tol)
    line_math_check = _check_line_math(invoice, tol)

    checks = [line_sum_check, total_balance_check, line_math_check]
    warnings: list[str] = []
    if line_sum_warning is not None:
        warnings.append(line_sum_warning)
    if invoice.total_amount is None:
        warnings.append("missing_total_amount")

    needs_review = any(check.status == "failed" for check in checks) or invoice.total_amount is None
    return ReconciliationResult(
        is_valid=not needs_review,
        needs_review=needs_review,
        checks=checks,
        warnings=warnings,
    )
