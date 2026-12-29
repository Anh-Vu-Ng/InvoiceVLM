"""Unit tests for boundary normalization helpers."""

from decimal import Decimal

import pytest

from src.schemas.invoice import InvoiceExtraction
from src.schemas.normalizer import (
    normalize_currency,
    normalize_date,
    normalize_discount,
    normalize_invoice_dict,
    normalize_line_item_dict,
    parse_decimal,
    parse_invoice_extraction,
    parse_tax_rate,
)


class TestParseDecimal:
    @pytest.mark.parametrize(
        "raw", [None, "", "   ", "-", "NA", "na", "N/A", "n/a", "nil", "null", "None"]
    )
    def test_returns_none_for_empty_and_placeholders(self, raw: str | None) -> None:
        assert parse_decimal(raw) is None

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (Decimal("19.99"), Decimal("19.99")),
            (42, Decimal("42")),
            (-7, Decimal("-7")),
            (19.99, Decimal("19.99")),
            (0.0, Decimal("0.0")),
        ],
    )
    def test_handles_numeric_types(self, raw: Decimal | int | float, expected: Decimal) -> None:
        assert parse_decimal(raw) == expected

    @pytest.mark.parametrize(
        "bad",
        [True, False, float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("inf")],
    )
    def test_rejects_booleans_and_non_finite_numbers(self, bad: object) -> None:
        with pytest.raises(ValueError):
            parse_decimal(bad)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # US / EN localized formats
            ("1,234.56", Decimal("1234.56")),
            ("1,234,567.89", Decimal("1234567.89")),
            ("$1,234.56", Decimal("1234.56")),
            ("-$50.00", Decimal("-50.00")),
            ("$-50.00", Decimal("-50.00")),
            ("USD 1,200.00", Decimal("1200.00")),
            ("1,200.00 EUR", Decimal("1200.00")),
            ("(123.45)", Decimal("-123.45")),
            ("($1,234.56)", Decimal("-1234.56")),
            # EU localized formats
            ("1.234,56", Decimal("1234.56")),
            ("1.234.567,89", Decimal("1234567.89")),
            ("€ 1.234,56", Decimal("1234.56")),
            ("1 234,56", Decimal("1234.56")),
            ("12,50", Decimal("12.50")),
            ("0,125", Decimal("0.125")),
            # Integer / thousands-only formats
            ("1,234", Decimal("1234")),
            ("100,000", Decimal("100000")),
            ("1.234.567", Decimal("1234567")),
            ("500,000 đ", Decimal("500000")),
            # Standard single-dot decimals
            ("1.234", Decimal("1.234")),
            ("0.05", Decimal("0.05")),
            ("+25.00", Decimal("25.00")),
            (".00", Decimal("0.00")),
            (".73", Decimal("0.73")),
            ("$.73", Decimal("0.73")),
            ("-$.73", Decimal("-0.73")),
            ("3800.", Decimal("3800")),
            ("$3100.", Decimal("3100")),
            # Accounting credit suffix
            ("26.10CR", Decimal("-26.10")),
            ("26.10 cr", Decimal("-26.10")),
            ("$26.10 CR", Decimal("-26.10")),
            ("1,234.50CR", Decimal("-1234.50")),
        ],
    )
    def test_parses_localized_monetary_strings(self, raw: str, expected: Decimal) -> None:
        assert parse_decimal(raw) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            "abc",
            "12..34",
            "1,23.45",
            "12,34,56",
            "12 34",
            "10%",
            "--50",
            "1.23.45",
            ".",
            "$26.27.",
            "-26.10CR",
            "(26.10CR)",
            "CR",
            "OCR",
        ],
    )
    def test_raises_value_error_for_invalid_strings(self, bad: str) -> None:
        with pytest.raises(ValueError):
            parse_decimal(bad)


class TestParseTaxRate:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (None, None),
            ("", None),
            ("10%", Decimal("10")),
            ("8.25 %", Decimal("8.25")),
            ("20,5%", Decimal("20.5")),
            (Decimal("7.5"), Decimal("7.5")),
            (10, Decimal("10")),
        ],
    )
    def test_parses_valid_tax_rates(
        self, raw: Decimal | int | str | None, expected: Decimal | None
    ) -> None:
        assert parse_tax_rate(raw) == expected

    @pytest.mark.parametrize("bad", ["abc%", "10%%", "invalid"])
    def test_rejects_invalid_tax_rates(self, bad: str) -> None:
        with pytest.raises(ValueError):
            parse_tax_rate(bad)


class TestNormalizeDiscount:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (None, None),
            ("", None),
            ("-15.00", Decimal("15.00")),
            ("(15.00)", Decimal("15.00")),
            ("-$15.00", Decimal("15.00")),
            ("15.00CR", Decimal("15.00")),
            (Decimal("-15.00"), Decimal("15.00")),
            ("15.00", Decimal("15.00")),
            (Decimal("0"), Decimal("0")),
        ],
    )
    def test_converts_discounts_to_positive_decimal(
        self, raw: Decimal | str | None, expected: Decimal | None
    ) -> None:
        assert normalize_discount(raw) == expected


class TestNormalizeCurrency:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("$", "USD"),
            ("US$", "USD"),
            ("€", "EUR"),
            ("£", "GBP"),
            ("¥", "JPY"),
            ("￥", "JPY"),
            ("đ", "VND"),
            ("₫", "VND"),
            ("VNĐ", "VND"),
            ("usd", "USD"),
            (" eur ", "EUR"),
            ("cad", "CAD"),
            (None, None),
            ("", None),
            ("   ", None),
            ("unknown", None),
            ("123", None),
        ],
    )
    def test_maps_symbols_and_iso_codes(self, raw: str | None, expected: str | None) -> None:
        assert normalize_currency(raw) == expected


class TestNormalizeDate:
    @pytest.mark.parametrize("raw", [None, "", "   ", "-", "N/A", "null", "none"])
    def test_returns_none_for_empty_and_placeholders(self, raw: str | None) -> None:
        assert normalize_date(raw) is None

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("2026-03-25", "2026-03-25"),
            ("2026/03/25", "2026-03-25"),
            ("2026.03.25", "2026-03-25"),
            ("2026-03-25T14:30:00Z", "2026-03-25"),
            ("Mar 25, 2026", "2026-03-25"),
            ("25 March 2026", "2026-03-25"),
            ("25-Mar-2026", "2026-03-25"),
            ("5th Jan 2026", "2026-01-05"),
            ("Sept 5, 2026", "2026-09-05"),
            ("2026 Jan 05", "2026-01-05"),
            ("25/03/2026", "2026-03-25"),
            ("03/25/2026", "2026-03-25"),
            ("05/05/2026", "2026-05-05"),
        ],
    )
    def test_normalizes_unambiguous_dates_to_iso(self, raw: str, expected: str) -> None:
        assert normalize_date(raw) == expected

    @pytest.mark.parametrize("raw", ["04/05/2026", "03-07-2026"])
    def test_ambiguous_numeric_dates_retain_raw_string_by_default(self, raw: str) -> None:
        assert normalize_date(f"  {raw}  ") == raw

    def test_ambiguous_numeric_dates_respect_explicit_dayfirst_flag(self) -> None:
        assert normalize_date("04/05/2026", dayfirst=True) == "2026-05-04"
        assert normalize_date("04/05/2026", dayfirst=False) == "2026-04-05"
        assert normalize_date("03-07-2026", dayfirst=True) == "2026-07-03"
        assert normalize_date("03-07-2026", dayfirst=False) == "2026-03-07"

    @pytest.mark.parametrize("raw", ["2026-02-30", "31/04/2026", "Net 30"])
    def test_invalid_or_unparseable_dates_retain_stripped_raw_string(self, raw: str) -> None:
        assert normalize_date(f" {raw} ") == raw

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("12/17/99", "1999-12-17"),
            ("25/03/02", "2002-03-25"),
            ("05/05/00", "2000-05-05"),
            ("NOV 16 99", "1999-11-16"),
            ("16-Nov-99", "1999-11-16"),
        ],
    )
    def test_normalizes_unambiguous_two_digit_year_dates(self, raw: str, expected: str) -> None:
        assert normalize_date(raw) == expected

    def test_two_digit_year_ambiguous_dates_respect_dayfirst(self) -> None:
        assert normalize_date("1/8/99") == "1/8/99"
        assert normalize_date("1/8/99", dayfirst=False) == "1999-01-08"
        assert normalize_date("1/8/99", dayfirst=True) == "1999-08-01"
        assert normalize_date("10/9/02", dayfirst=False) == "2002-10-09"


class TestNormalizeInvoiceRecords:
    def test_normalize_line_item_dict_parses_numbers_and_tax_rate(self) -> None:
        raw = {
            "description": "Consulting services",
            "quantity": "2",
            "unit_price": "$1,250.50",
            "tax_rate": "10%",
            "amount": "2,501.00",
        }

        normalized = normalize_line_item_dict(raw)

        assert normalized == {
            "description": "Consulting services",
            "quantity": Decimal("2"),
            "unit_price": Decimal("1250.50"),
            "tax_rate": Decimal("10"),
            "amount": Decimal("2501.00"),
        }

    def test_parse_invoice_extraction_end_to_end(self) -> None:
        raw = {
            "vendor_name": "Acme Corp",
            "vendor_tax_id": "US-99-1234567",
            "invoice_number": "INV-1001",
            "invoice_date": "25 March 2026",
            "due_date": "04/05/2026",
            "currency": "$",
            "subtotal": "$1,234.56",
            "discount_amount": "-$10.00",
            "shipping_amount": "15.00",
            "tax_amount": "123.46",
            "total_amount": "$1,363.02",
            "line_items": [
                {
                    "description": "Enterprise Plan",
                    "quantity": "1",
                    "unit_price": "1,234.56",
                    "tax_rate": "10%",
                    "amount": "$1,234.56",
                }
            ],
        }

        normalized = normalize_invoice_dict(raw)
        invoice = parse_invoice_extraction(raw)

        assert isinstance(invoice, InvoiceExtraction)
        assert normalized["currency"] == "USD"
        assert invoice.invoice_date == "2026-03-25"
        assert invoice.due_date == "04/05/2026"
        assert invoice.currency == "USD"
        assert invoice.subtotal == Decimal("1234.56")
        assert invoice.discount_amount == Decimal("10.00")
        assert invoice.shipping_amount == Decimal("15.00")
        assert invoice.tax_amount == Decimal("123.46")
        assert invoice.total_amount == Decimal("1363.02")
        assert invoice.line_items[0].tax_rate == Decimal("10")
        assert invoice.line_items[0].amount == Decimal("1234.56")
