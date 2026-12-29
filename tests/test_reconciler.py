"""Unit tests for the currency-aware Decimal financial reconciliation engine."""

from decimal import Decimal

import pytest

from src.schemas.invoice import InvoiceExtraction, LineItem
from src.validation.reconciler import (
    CURRENCY_TOLERANCE,
    DEFAULT_TOLERANCE,
    reconcile_invoice,
    tolerance_for,
)


def _check_by_name(result, name: str):
    return next(check for check in result.checks if check.name == name)


class TestToleranceFor:
    @pytest.mark.parametrize(
        ("currency", "expected"),
        [
            ("USD", Decimal("0.05")),
            ("usd", Decimal("0.05")),
            (" EUR ", Decimal("0.05")),
            ("GBP", Decimal("0.05")),
            ("JPY", Decimal("100")),
            ("jpy", Decimal("100")),
            ("VND", Decimal("100")),
            ("CHF", DEFAULT_TOLERANCE),
            ("", DEFAULT_TOLERANCE),
            (None, DEFAULT_TOLERANCE),
        ],
    )
    def test_returns_currency_specific_or_default_tolerance(
        self, currency: str | None, expected: Decimal
    ) -> None:
        assert tolerance_for(currency) == expected

    def test_supports_custom_tolerance_overrides(self) -> None:
        custom = {"KRW": Decimal("500"), "USD": Decimal("0.01")}

        assert tolerance_for("krw", currency_tolerances=custom) == Decimal("500")
        assert tolerance_for("USD", currency_tolerances=custom) == Decimal("0.01")
        assert tolerance_for(
            "CAD", currency_tolerances=custom, default_tolerance=Decimal("0.10")
        ) == Decimal("0.10")
        assert CURRENCY_TOLERANCE["JPY"] == Decimal("100")


class TestReconcileInvoice:
    def test_complete_valid_usd_invoice_passes_all_checks(self) -> None:
        invoice = InvoiceExtraction(
            vendor_name="Acme Corp",
            currency="USD",
            subtotal=Decimal("250.00"),
            discount_amount=Decimal("20.00"),
            shipping_amount=Decimal("10.00"),
            tax_amount=Decimal("25.00"),
            total_amount=Decimal("265.00"),
            line_items=[
                LineItem(
                    description="Widget A",
                    quantity=Decimal("2"),
                    unit_price=Decimal("75.00"),
                    amount=Decimal("150.00"),
                ),
                LineItem(
                    description="Widget B",
                    quantity=Decimal("4"),
                    unit_price=Decimal("25.00"),
                    amount=Decimal("100.00"),
                ),
            ],
        )

        result = reconcile_invoice(invoice)

        assert result.is_valid is True
        assert result.needs_review is False
        assert result.warnings == []
        assert [check.name for check in result.checks] == [
            "line_sum_check",
            "total_balance_check",
            "line_math_check",
        ]
        for check in result.checks:
            assert check.status == "passed"
            assert check.delta == Decimal("0.00")

    def test_usd_tolerance_boundary(self) -> None:
        passing = InvoiceExtraction(
            currency="USD",
            subtotal=Decimal("100.00"),
            tax_amount=Decimal("10.00"),
            total_amount=Decimal("110.04"),
        )
        failing = InvoiceExtraction(
            currency="USD",
            subtotal=Decimal("100.00"),
            tax_amount=Decimal("10.00"),
            total_amount=Decimal("110.06"),
        )

        pass_result = reconcile_invoice(passing)
        fail_result = reconcile_invoice(failing)

        assert _check_by_name(pass_result, "total_balance_check").status == "passed"
        assert pass_result.needs_review is False
        assert pass_result.is_valid is True

        fail_check = _check_by_name(fail_result, "total_balance_check")
        assert fail_check.status == "failed"
        assert fail_check.expected == Decimal("110.00")
        assert fail_check.actual == Decimal("110.06")
        assert fail_check.delta == Decimal("0.06")
        assert fail_result.needs_review is True
        assert fail_result.is_valid is False

    @pytest.mark.parametrize("currency", ["JPY", "VND"])
    def test_jpy_and_vnd_apply_100_unit_tolerance(self, currency: str) -> None:
        within_tol = InvoiceExtraction(
            currency=currency,
            subtotal=Decimal("10000"),
            tax_amount=Decimal("1000"),
            total_amount=Decimal("11080"),
        )
        above_tol = InvoiceExtraction(
            currency=currency,
            subtotal=Decimal("10000"),
            tax_amount=Decimal("1000"),
            total_amount=Decimal("11101"),
        )
        usd_same_drift = InvoiceExtraction(
            currency="USD",
            subtotal=Decimal("10000"),
            tax_amount=Decimal("1000"),
            total_amount=Decimal("11080"),
        )

        assert reconcile_invoice(within_tol).needs_review is False
        assert reconcile_invoice(above_tol).needs_review is True
        assert reconcile_invoice(usd_same_drift).needs_review is True

    def test_total_balance_treats_missing_discount_and_shipping_as_zero(self) -> None:
        invoice = InvoiceExtraction(
            currency="EUR",
            subtotal=Decimal("100.00"),
            discount_amount=None,
            shipping_amount=None,
            tax_amount=Decimal("20.00"),
            total_amount=Decimal("120.00"),
        )

        result = reconcile_invoice(invoice)
        balance = _check_by_name(result, "total_balance_check")

        assert balance.status == "passed"
        assert balance.expected == Decimal("120.00")
        assert balance.actual == Decimal("120.00")
        assert balance.delta == Decimal("0.00")

    def test_tax_inclusive_lines_emits_warning_without_failing(self) -> None:
        invoice = InvoiceExtraction(
            currency="EUR",
            subtotal=Decimal("100.00"),
            tax_amount=Decimal("20.00"),
            total_amount=Decimal("120.00"),
            line_items=[
                LineItem(
                    description="Service A",
                    quantity=Decimal("1"),
                    unit_price=Decimal("50.00"),
                    tax_rate=Decimal("20"),
                    amount=Decimal("60.00"),
                ),
                LineItem(
                    description="Service B",
                    quantity=Decimal("1"),
                    unit_price=Decimal("50.00"),
                    tax_rate=Decimal("20"),
                    amount=Decimal("60.00"),
                ),
            ],
        )

        result = reconcile_invoice(invoice)
        line_sum = _check_by_name(result, "line_sum_check")

        assert line_sum.status == "passed"
        assert "tax_inclusive_lines" in result.warnings
        assert result.needs_review is False
        assert result.is_valid is True

    def test_line_sum_mismatch_against_both_subtotal_and_total_fails(self) -> None:
        invoice = InvoiceExtraction(
            currency="USD",
            subtotal=Decimal("100.00"),
            tax_amount=Decimal("20.00"),
            total_amount=Decimal("120.00"),
            line_items=[
                LineItem(description="Item 1", amount=Decimal("65.00")),
                LineItem(description="Item 2", amount=Decimal("50.00")),
            ],
        )

        result = reconcile_invoice(invoice)
        line_sum = _check_by_name(result, "line_sum_check")

        assert line_sum.status == "failed"
        assert line_sum.expected == Decimal("100.00")
        assert line_sum.actual == Decimal("115.00")
        assert line_sum.delta == Decimal("15.00")
        assert "tax_inclusive_lines" not in result.warnings
        assert result.needs_review is True
        assert result.is_valid is False

    def test_line_math_accepts_tax_inclusive_and_net_amounts_when_tax_rate_present(self) -> None:
        invoice = InvoiceExtraction(
            currency="USD",
            subtotal=Decimal("200.00"),
            tax_amount=Decimal("20.00"),
            total_amount=Decimal("220.00"),
            line_items=[
                LineItem(
                    description="Gross priced item",
                    quantity=Decimal("2"),
                    unit_price=Decimal("50.00"),
                    tax_rate=Decimal("10"),
                    amount=Decimal("110.00"),
                ),
                LineItem(
                    description="Net priced item",
                    quantity=Decimal("2"),
                    unit_price=Decimal("50.00"),
                    tax_rate=Decimal("10"),
                    amount=Decimal("100.00"),
                ),
            ],
        )

        result = reconcile_invoice(invoice)
        line_math = _check_by_name(result, "line_math_check")

        assert line_math.status == "passed"
        assert line_math.delta == Decimal("0.00")

    def test_line_math_detects_arithmetic_mismatch_and_skips_incomplete_rows(self) -> None:
        invoice = InvoiceExtraction(
            currency="USD",
            total_amount=Decimal("125.00"),
            line_items=[
                LineItem(description="Note row only"),
                LineItem(
                    description="Bad math row",
                    quantity=Decimal("2"),
                    unit_price=Decimal("50.00"),
                    amount=Decimal("125.00"),
                ),
            ],
        )

        result = reconcile_invoice(invoice)
        line_math = _check_by_name(result, "line_math_check")

        assert line_math.status == "failed"
        assert line_math.expected == Decimal("100.00")
        assert line_math.actual == Decimal("125.00")
        assert line_math.delta == Decimal("25.00")
        assert "1" in line_math.message
        assert result.needs_review is True
        assert result.is_valid is False

    def test_partial_invoice_with_total_skips_checks_without_false_failure(self) -> None:
        invoice = InvoiceExtraction(currency="USD", total_amount=Decimal("50.00"))

        result = reconcile_invoice(invoice)

        assert result.is_valid is True
        assert result.needs_review is False
        assert result.warnings == []
        for check in result.checks:
            assert check.status == "skipped"
            assert check.expected is None
            assert check.actual is None
            assert check.delta is None

    def test_missing_total_amount_flags_needs_review_even_when_checks_skip(self) -> None:
        invoice = InvoiceExtraction(currency="USD")

        result = reconcile_invoice(invoice)

        assert all(check.status == "skipped" for check in result.checks)
        assert result.needs_review is True
        assert result.is_valid is False
        assert "missing_total_amount" in result.warnings

    def test_line_sum_skips_when_any_line_item_amount_is_missing(self) -> None:
        invoice = InvoiceExtraction(
            currency="USD",
            subtotal=Decimal("100.00"),
            total_amount=Decimal("100.00"),
            line_items=[
                LineItem(description="Item 1", amount=Decimal("60.00")),
                LineItem(description="Item 2", amount=None),
            ],
        )

        result = reconcile_invoice(invoice)
        line_sum = _check_by_name(result, "line_sum_check")

        assert line_sum.status == "skipped"
        assert line_sum.expected is None
        assert line_sum.actual is None
        assert line_sum.delta is None

    def test_line_sum_fallback_when_subtotal_is_none_passes_without_tax(self) -> None:
        invoice = InvoiceExtraction(
            currency="USD",
            subtotal=None,
            tax_amount=None,
            total_amount=Decimal("100.00"),
            line_items=[
                LineItem(description="Item 1", amount=Decimal("60.00")),
                LineItem(description="Item 2", amount=Decimal("40.00")),
            ],
        )
        result = reconcile_invoice(invoice)
        line_sum = _check_by_name(result, "line_sum_check")
        assert line_sum.status == "passed"
        assert line_sum.expected == Decimal("100.00")
        assert line_sum.actual == Decimal("100.00")
        assert line_sum.delta == Decimal("0.00")
        assert "line_sum_checked_against_total" in result.warnings
        assert result.needs_review is False

    def test_line_sum_fallback_when_subtotal_is_none_uses_tax_and_warns(self) -> None:
        net_inv = InvoiceExtraction(
            currency="USD",
            subtotal=None,
            tax_amount=Decimal("10.00"),
            total_amount=Decimal("110.00"),
            line_items=[
                LineItem(description="Item 1", amount=Decimal("60.00")),
                LineItem(description="Item 2", amount=Decimal("40.00")),
            ],
        )
        net_res = reconcile_invoice(net_inv)
        assert _check_by_name(net_res, "line_sum_check").status == "passed"
        assert "line_sum_checked_against_total" in net_res.warnings
        assert net_res.needs_review is False

        gross_inv = net_inv.model_copy(update={"total_amount": Decimal("100.00")})
        gross_res = reconcile_invoice(gross_inv)
        assert _check_by_name(gross_res, "line_sum_check").status == "passed"
        assert "tax_inclusive_lines" in gross_res.warnings
        assert gross_res.needs_review is False

    def test_line_sum_fallback_when_subtotal_is_none_flags_mismatch(self) -> None:
        invoice = InvoiceExtraction(
            currency="USD",
            subtotal=None,
            tax_amount=None,
            total_amount=Decimal("120.00"),
            line_items=[
                LineItem(description="Item 1", amount=Decimal("60.00")),
                LineItem(description="Item 2", amount=Decimal("40.00")),
            ],
        )
        result = reconcile_invoice(invoice)
        line_sum = _check_by_name(result, "line_sum_check")
        assert line_sum.status == "failed"
        assert line_sum.expected == Decimal("120.00")
        assert line_sum.actual == Decimal("100.00")
        assert line_sum.delta == Decimal("-20.00")
        assert result.needs_review is True
