"""Boundary normalization helpers for raw invoice text and dictionaries."""

import math
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from src.schemas.invoice import InvoiceExtraction

_NULL_PLACEHOLDERS: frozenset[str] = frozenset({"", "-", "na", "n/a", "nil", "null", "none"})

CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "￥": "JPY",
    "đ": "VND",
    "₫": "VND",
    "vnđ": "VND",
    "ca$": "CAD",
    "c$": "CAD",
    "a$": "AUD",
    "au$": "AUD",
    "s$": "SGD",
}

_CURRENCY_SYMBOLS_DESC: tuple[str, ...] = tuple(
    sorted(CURRENCY_SYMBOL_MAP.keys(), key=len, reverse=True)
)
_ISO_CODE_RE = re.compile(r"^[A-Za-z]{3}$")
_LEADING_ISO_RE = re.compile(r"^[A-Za-z]{3}\s+")
_TRAILING_ISO_RE = re.compile(r"\s+[A-Za-z]{3}$")
_CREDIT_SUFFIX_RE = re.compile(r"(?<=\d)\s*cr$", re.IGNORECASE)
_SPACE_GROUPED_RE = re.compile(r"^\d{1,3}( \d{3})+([.,]\d+)?$")
_ISO_DATE_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T\s].*)?$")
_NUMERIC_DATE_RE = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2}|\d{4})$")
_ORDINAL_DAY_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)
_SEPT_RE = re.compile(r"\bsept\.?\b", re.IGNORECASE)
_NUMERIC_CHARS_RE = re.compile(r"^[\d., ]+$")
_COMMA_GROUP_RE = re.compile(r"^\d{1,3}(,\d{3})+$")
_DOT_GROUP_RE = re.compile(r"^\d{1,3}(\.\d{3})+$")
_SINGLE_COMMA_THOUSANDS_LEFT_RE = re.compile(r"^[1-9]\d{0,2}$")
_THREE_DIGITS_RE = re.compile(r"^\d{3}$")

_NAMED_DATE_FORMATS: tuple[str, ...] = (
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%d %b %Y",
    "%d %B %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d %b, %Y",
    "%d %B, %Y",
    "%Y %b %d",
    "%Y %B %d",
    "%Y-%b-%d",
    "%Y-%B-%d",
    "%b %d, %y",
    "%B %d, %y",
    "%b %d %y",
    "%B %d %y",
    "%d %b %y",
    "%d %B %y",
    "%d-%b-%y",
    "%d-%B-%y",
    "%d %b, %y",
    "%d %B, %y",
)


def _strip_currency_affix(text: str, *, leading: bool) -> str:
    """Strip a single known currency symbol or whitespace-delimited ISO code."""
    lowered = text.lower()
    for symbol in _CURRENCY_SYMBOLS_DESC:
        if leading and lowered.startswith(symbol):
            return text[len(symbol) :].strip()
        if not leading and lowered.endswith(symbol):
            return text[: -len(symbol)].strip()
    if leading:
        return _LEADING_ISO_RE.sub("", text).strip()
    return _TRAILING_ISO_RE.sub("", text).strip()


def _normalize_numeric_token(token: str, raw: str) -> str:
    """Disambiguate localized space, comma, and dot separators into Decimal text."""
    if not token or not _NUMERIC_CHARS_RE.fullmatch(token):
        raise ValueError(f"Invalid monetary value: {raw!r}")

    if " " in token:
        if not _SPACE_GROUPED_RE.fullmatch(token):
            raise ValueError(f"Invalid space-grouped monetary value: {raw!r}")
        token = token.replace(" ", "")

    has_dot = "." in token
    has_comma = "," in token

    if has_dot and has_comma:
        last_sep = "." if token.rfind(".") > token.rfind(",") else ","
        thousands_sep = "," if last_sep == "." else "."
        parts = token.split(last_sep)
        if len(parts) != 2:
            raise ValueError(f"Invalid decimal separator usage in {raw!r}")
        int_part, frac_part = parts
        group_re = _COMMA_GROUP_RE if thousands_sep == "," else _DOT_GROUP_RE
        if not frac_part.isdigit() or not group_re.fullmatch(int_part):
            raise ValueError(f"Invalid localized grouping in {raw!r}")
        return f"{int_part.replace(thousands_sep, '')}.{frac_part}"

    if has_comma:
        if token.count(",") > 1:
            if not _COMMA_GROUP_RE.fullmatch(token):
                raise ValueError(f"Invalid comma grouping in {raw!r}")
            return token.replace(",", "")
        left, right = token.split(",")
        if not left.isdigit() or not right.isdigit():
            raise ValueError(f"Invalid comma decimal in {raw!r}")
        if _SINGLE_COMMA_THOUSANDS_LEFT_RE.fullmatch(left) and _THREE_DIGITS_RE.fullmatch(right):
            return f"{left}{right}"
        return f"{left}.{right}"

    if has_dot:
        if token.count(".") > 1:
            if not _DOT_GROUP_RE.fullmatch(token):
                raise ValueError(f"Invalid dot grouping in {raw!r}")
            return token.replace(".", "")
        left, right = token.split(".")
        if left == "" and right.isdigit():
            return f"0.{right}"
        if left.isdigit() and right == "":
            return left
        if not left.isdigit() or not right.isdigit():
            raise ValueError(f"Invalid decimal number in {raw!r}")
        return token

    if not token.isdigit():
        raise ValueError(f"Invalid monetary value: {raw!r}")
    return token


def parse_decimal(value: Decimal | int | float | str | None) -> Decimal | None:
    """Parse localized monetary or numeric input into a finite Decimal.

    Returns ``None`` for ``None``, blank strings, and common placeholders.
    Raises ``ValueError`` for booleans, non-finite values, or invalid strings.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Boolean is not a valid numeric value: {value!r}")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal is not allowed: {value!r}")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not allowed: {value!r}")
        return Decimal(str(value))

    text = value.strip()
    if text.lower() in _NULL_PLACEHOLDERS:
        return None

    paren_negative = text.startswith("(") and text.endswith(")")
    if paren_negative:
        text = text[1:-1].strip()

    sign: str | None = None
    if text and text[0] in {"+", "-"}:
        if paren_negative:
            raise ValueError(f"Conflicting sign and parentheses in {value!r}")
        sign = text[0]
        text = text[1:].strip()

    text = _strip_currency_affix(text, leading=True)
    if text and text[0] in {"+", "-"}:
        if sign is not None or paren_negative:
            raise ValueError(f"Duplicate sign in monetary value: {value!r}")
        sign = text[0]
        text = text[1:].strip()

    text = _strip_currency_affix(text, leading=False)
    credit_negative = False
    credit_match = _CREDIT_SUFFIX_RE.search(text)
    if credit_match is not None:
        if sign is not None or paren_negative:
            raise ValueError(f"Conflicting sign and CR suffix in {value!r}")
        text = text[: credit_match.start()].strip()
        credit_negative = True
    normalized = _normalize_numeric_token(text, value)

    try:
        result = Decimal(normalized)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid monetary value: {value!r}") from exc

    if sign == "-" or paren_negative or credit_negative:
        result = -result
    if not result.is_finite():
        raise ValueError(f"Non-finite Decimal is not allowed: {value!r}")
    return result


def parse_tax_rate(value: Decimal | int | float | str | None) -> Decimal | None:
    """Parse a tax rate value, stripping a single trailing percent sign if present."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.endswith("%"):
            stripped = stripped[:-1].strip()
            if stripped.endswith("%"):
                raise ValueError(f"Invalid tax rate with multiple '%': {value!r}")
        return parse_decimal(stripped)
    return parse_decimal(value)


def normalize_discount(value: Decimal | int | float | str | None) -> Decimal | None:
    """Parse a discount amount and normalize negative printed values to positive Decimal."""
    parsed = parse_decimal(value)
    if parsed is None:
        return None
    return abs(parsed)


def normalize_currency(value: str | None) -> str | None:
    """Normalize a currency symbol or code to an uppercase ISO 4217 code."""
    if value is None:
        return None
    stripped = value.strip()
    if stripped.lower() in _NULL_PLACEHOLDERS:
        return None
    mapped = CURRENCY_SYMBOL_MAP.get(stripped.lower())
    if mapped is not None:
        return mapped
    if _ISO_CODE_RE.fullmatch(stripped):
        return stripped.upper()
    return None


def _try_build_iso_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def normalize_date(value: str | None, *, dayfirst: bool | None = None) -> str | None:
    """Normalize unambiguous date strings to ISO ``YYYY-MM-DD``.

    Ambiguous numeric dates (e.g. ``04/05/2026``) retain the stripped raw text
    unless ``dayfirst`` is explicitly provided. Invalid calendar dates and
    unparseable strings also retain the stripped raw text.
    """
    if value is None:
        return None
    stripped = value.strip()
    if stripped.lower() in _NULL_PLACEHOLDERS:
        return None

    iso_match = _ISO_DATE_RE.fullmatch(stripped)
    if iso_match is not None:
        year, month, day = (int(part) for part in iso_match.groups())
        return _try_build_iso_date(year, month, day) or stripped

    num_match = _NUMERIC_DATE_RE.fullmatch(stripped)
    if num_match is not None:
        first_raw, second_raw, year_raw = num_match.groups()
        first, second, year = int(first_raw), int(second_raw), int(year_raw)
        if len(year_raw) == 2:
            year = 2000 + year if year <= 68 else 1900 + year
        if first > 12 and second <= 12:
            day, month = first, second
        elif second > 12 and first <= 12:
            month, day = first, second
        elif first == second:
            month, day = first, second
        elif dayfirst is True:
            day, month = first, second
        elif dayfirst is False:
            month, day = first, second
        else:
            return stripped
        return _try_build_iso_date(year, month, day) or stripped

    cleaned = _ORDINAL_DAY_RE.sub(r"\1", stripped)
    cleaned = _SEPT_RE.sub("Sep", cleaned)
    for fmt in _NAMED_DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return stripped


def normalize_line_item_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize monetary and numeric fields of a raw line-item dictionary."""
    return {
        "description": str(raw["description"]).strip(),
        "quantity": parse_decimal(raw.get("quantity")),
        "unit_price": parse_decimal(raw.get("unit_price")),
        "tax_rate": parse_tax_rate(raw.get("tax_rate")),
        "amount": parse_decimal(raw.get("amount")),
    }


def normalize_invoice_dict(raw: dict[str, Any], *, dayfirst: bool | None = None) -> dict[str, Any]:
    """Normalize a raw extracted invoice dictionary to canonical schema field types."""
    raw_items = raw.get("line_items") or []
    return {
        "vendor_name": raw.get("vendor_name"),
        "vendor_tax_id": raw.get("vendor_tax_id"),
        "invoice_number": raw.get("invoice_number"),
        "invoice_date": normalize_date(raw.get("invoice_date"), dayfirst=dayfirst),
        "due_date": normalize_date(raw.get("due_date"), dayfirst=dayfirst),
        "currency": normalize_currency(raw.get("currency")),
        "subtotal": parse_decimal(raw.get("subtotal")),
        "discount_amount": normalize_discount(raw.get("discount_amount")),
        "shipping_amount": parse_decimal(raw.get("shipping_amount")),
        "tax_amount": parse_decimal(raw.get("tax_amount")),
        "total_amount": parse_decimal(raw.get("total_amount")),
        "line_items": [normalize_line_item_dict(item) for item in raw_items],
    }


def parse_invoice_extraction(
    raw: dict[str, Any], *, dayfirst: bool | None = None
) -> InvoiceExtraction:
    """Normalize a raw invoice dictionary and validate it into ``InvoiceExtraction``."""
    return InvoiceExtraction.model_validate(normalize_invoice_dict(raw, dayfirst=dayfirst))
