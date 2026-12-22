"""Convert raw FATURA2 JSON annotations into canonical InvoiceExtraction JSONL."""

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.data.dedup_and_split import write_jsonl
from src.data.preprocess import SUPPORTED_IMAGE_EXTENSIONS
from src.schemas.invoice import InvoiceExtraction
from src.schemas.normalizer import (
    CURRENCY_SYMBOL_MAP,
    normalize_currency,
    parse_decimal,
    parse_invoice_extraction,
)

DEFAULT_INPUT_DIR = Path("data/raw/fatura2")
DEFAULT_OUTPUT_PATH = Path("data/processed/fatura2_canonical.jsonl")

_ISO_CURRENCY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "USD",
        "EUR",
        "GBP",
        "JPY",
        "CAD",
        "AUD",
        "CHF",
        "SGD",
        "INR",
        "VND",
        "CNY",
        "NZD",
        "SEK",
        "NOK",
        "DKK",
        "PLN",
        "CZK",
        "BRL",
        "MXN",
    }
)
_CURRENCY_SYMBOLS_DESC: tuple[str, ...] = tuple(
    sorted(CURRENCY_SYMBOL_MAP.keys(), key=len, reverse=True)
)
_ISO_TOKEN_RE = re.compile(r"\b([A-Za-z]{3})\b")
_TEMPLATE_NUM_RE = re.compile(r"(?i)template[_-]?(\d+)")
_TPL_NUM_RE = re.compile(r"(?i)tpl[_-]?(\d+)")
_INSTANCE_SPLIT_RE = re.compile(r"(?i)_instance")

_SELLER_LABEL_RE = re.compile(r"(?i)^\s*(?:seller|vendor|from)(?:\s+name)?\s*[:\-]?\s*")
_TAX_ID_LABEL_RE = re.compile(
    r"(?i)^[\s(\[]*(?:gstin(?:/uin)?|gst(?:\s*no\.?)?|vat(?:\s*(?:id|no\.?|number))?|tax\s*id)"
    r"\s*[:#\-]?\s*"
)
_GST_KEY_RE = re.compile(r"^GST\(\d+(?:\.\d+)?%?\)$", re.IGNORECASE)
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_CURRENCY_PREFIX_RE = re.compile(r"^(?:[$€£¥￥₫]|US\$|CA\$|C\$|A\$|AU\$|S\$|VNĐ|vnđ)")
_PIPE_CLEAN_RE = re.compile(r"\s*\|\s*")
_LEADING_ROW_INDEX_RE = re.compile(r"^\d+\s+")
_LEADING_ITEM_ID_RE = re.compile(r"^\d{4,}\s+")
_CLEAN_TOLERANCE = Decimal("0.05")
_INV_NUM_LABEL_RE = re.compile(
    r"(?i)^\s*(?:invoice\s*(?:id|no\.?|number|#)|inv\s*(?:id|no\.?|#)|number|po\s*number)\s*[:#\-]?\s*"
)
_DATE_LABEL_RE = re.compile(r"(?i)^\s*(?:invoice\s*)?date\s*[:\-]?\s*")
_DUE_DATE_LABEL_RE = re.compile(r"(?i)^\s*(?:due\s*date|payment\s*due)\s*[:\-]?\s*")
_PAREN_NEG_RE = re.compile(r"\(\s*-\s*\)")
_NUMERIC_VALUE_RE = re.compile(r"[-+]?\s*\d[\d.,]*(?:\s+\d{3})*(?:[.,]\d+)?")
_PERCENT_TOKEN_RE = re.compile(r"^\d+(?:[.,]\d+)?%$")
_TABLE_NUMERIC_TOKEN_RE = re.compile(
    r"^(?:[$€£¥￥₫]|US\$|CA\$|C\$|A\$|AU\$|S\$|VNĐ|vnđ)?[-+]?\d[\d.,]*(?:%)?$"
)
_SEPARATOR_LINE_RE = re.compile(r"^[\s\-_=*|]+$")
_TABLE_FOOTER_MARKERS: tuple[str, ...] = (
    "sub_total",
    "subtotal",
    "total in words",
    "total :",
    "total:",
    "discount(",
    "discount:",
    "tax:vat",
    "gst(",
    "note:",
    "terms and conditions",
    "bank name",
    "thank you for",
    "amount due",
)
_HEADERLESS_SKIP_MARKERS: tuple[str, ...] = (
    *_TABLE_FOOTER_MARKERS,
    "sub total",
    "total ",
    "discount",
    "tax",
    "vat",
    "gst",
    "date:",
    "invoice date",
    "due date",
    "tel:",
    "invoice",
    "po number",
    "address:",
    "bill to",
    "bill_to",
    "buyer",
    "email:",
    "site:",
    "http",
    "www.",
    "branch name",
    "swift code",
    "account number",
)

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "vendor_name": ("SELLER_NAME", "VENDOR_NAME", "SELLER"),
    "vendor_tax_id": ("GSTIN_SELLER", "GSTIN", "VENDOR_TAX_ID", "TAX_ID", "VAT_ID"),
    "invoice_number": ("NUMBER", "INVOICE_NUMBER", "INVOICE_ID", "PO_NUMBER"),
    "invoice_date": ("DATE", "INVOICE_DATE"),
    "due_date": ("DUE_DATE",),
    "currency": ("CURRENCY",),
    "subtotal": ("SUB_TOTAL", "SUBTOTAL"),
    "discount_amount": ("DISCOUNT", "DISCOUNT_AMOUNT"),
    "shipping_amount": ("SHIPPING", "SHIPPING_AMOUNT", "FREIGHT"),
    "tax_amount": ("TAX", "VAT", "TAX_AMOUNT"),
    "total_amount": ("TOTAL", "GRAND_TOTAL", "TOTAL_AMOUNT", "AMOUNT_DUE"),
}


def extract_template_id(annotation_path: Path, raw_annotation: Mapping[str, Any]) -> str:
    """Derive a canonical ``template_id`` from annotation metadata or filename."""
    for key in ("template_id", "template_name"):
        value = raw_annotation.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    stem = annotation_path.stem
    match = _TEMPLATE_NUM_RE.search(stem)
    if match is not None:
        return f"template_{int(match.group(1)):02d}"

    match = _TPL_NUM_RE.search(stem)
    if match is not None:
        return f"tpl_{int(match.group(1)):02d}"

    if _INSTANCE_SPLIT_RE.search(stem):
        prefix = _INSTANCE_SPLIT_RE.split(stem, maxsplit=1)[0].strip("_-")
        if prefix:
            return prefix

    if "_" in stem:
        first = stem.split("_", maxsplit=1)[0].strip()
        if first:
            return first

    return stem


def _detect_table_layout(header_line: str) -> dict[str, Any] | None:
    cleaned = _PIPE_CLEAN_RE.sub(" ", header_line).strip()
    lowered = cleaned.lower()
    has_desc = any(tok in lowered for tok in ("desc", "item", "product", "service"))
    has_amount_word = any(tok in lowered for tok in ("amount", "total"))
    has_price_word = "price" in lowered or "rate" in lowered
    has_qty_word = "qty" in lowered or "quantity" in lowered
    if not (has_desc and (has_amount_word or has_price_word)):
        return None

    desc_pos = min(
        (lowered.find(tok) for tok in ("desc", "item", "product", "service") if tok in lowered),
        default=0,
    )
    qty_pos = min(
        (lowered.find(tok) for tok in ("qty", "quantity") if tok in lowered),
        default=-1,
    )
    price_pos = min(
        (lowered.find(tok) for tok in ("unit price", "unit", "price", "rate") if tok in lowered),
        default=-1,
    )
    has_tax = "tax" in lowered or "vat" in lowered
    has_id_prefix = "#" in cleaned or bool(re.search(r"\bid\b", lowered))
    qty_first = qty_pos != -1 and qty_pos < desc_pos

    # 3-column layouts without an explicit AMOUNT/TOTAL column (e.g. T02/T04/T17/T28/T40).
    is_three_col_no_amount = has_qty_word and has_price_word and not has_amount_word
    price_before_qty = price_pos != -1 and qty_pos != -1 and price_pos < qty_pos
    has_unit_price = (
        ("unit" in lowered or "rate" in lowered)
        or is_three_col_no_amount
        or (has_qty_word and has_price_word and has_amount_word)
    )

    return {
        "qty_first": qty_first,
        "has_amount": has_amount_word or not is_three_col_no_amount,
        "has_unit_price": has_unit_price,
        "has_tax": has_tax,
        "price_before_qty": price_before_qty,
        "has_id_prefix": has_id_prefix,
    }


def _is_table_numeric_token(token: str) -> bool:
    if not _TABLE_NUMERIC_TOKEN_RE.fullmatch(token):
        return False
    return _try_decimal(token.rstrip("%")) is not None


def _is_table_footer_line(line: str) -> bool:
    lowered = line.lower().strip()
    return any(lowered.startswith(marker) or marker in lowered for marker in _TABLE_FOOTER_MARKERS)


def _strip_row_prefix(description: str, *, has_id_prefix: bool) -> str:
    cleaned = _PIPE_CLEAN_RE.sub(" ", description).strip()
    if has_id_prefix:
        cleaned = _LEADING_ROW_INDEX_RE.sub("", cleaned).strip()
        cleaned = _LEADING_ITEM_ID_RE.sub("", cleaned).strip()
    return cleaned.strip("|- ").strip()


def _parse_table_lines(
    data_lines: Sequence[str], layout: dict[str, Any] | None
) -> list[dict[str, Any]]:
    qty_first = bool(layout["qty_first"]) if layout is not None else False
    has_amount = bool(layout["has_amount"]) if layout is not None else True
    has_unit_price = bool(layout["has_unit_price"]) if layout is not None else True
    has_tax = bool(layout["has_tax"]) if layout is not None else False
    price_before_qty = bool(layout["price_before_qty"]) if layout is not None else False
    has_id_prefix = bool(layout["has_id_prefix"]) if layout is not None else False

    items: list[dict[str, Any]] = []
    for raw_line in data_lines:
        line = _PIPE_CLEAN_RE.sub(" ", raw_line).strip()
        if not line or _SEPARATOR_LINE_RE.fullmatch(line):
            continue
        if items and _is_table_footer_line(line):
            break
        if _detect_table_layout(line) is not None:
            continue

        tokens = line.split()
        if len(tokens) < 2:
            continue

        quantity: str | None = None
        unit_price: str | None = None
        tax_rate: str | None = None
        amount: str | None = None

        if qty_first:
            if not _is_table_numeric_token(tokens[0]):
                continue
            quantity = tokens[0]
            remaining = tokens[1:]
            trailing_needed = int(has_amount) + int(has_unit_price) + int(has_tax)
            if len(remaining) < trailing_needed + 1:
                continue
            trailing = remaining[-trailing_needed:]
            if not all(_is_table_numeric_token(tok) for tok in trailing):
                continue
            desc_tokens = remaining[:-trailing_needed]
            idx = 0
            if has_unit_price:
                unit_price = trailing[idx]
                idx += 1
            if has_tax:
                raw_tax = trailing[idx]
                tax_rate = raw_tax if _PERCENT_TOKEN_RE.fullmatch(raw_tax) else None
                idx += 1
            if has_amount:
                amount = trailing[idx]
        elif not has_amount:
            # 3-column layout without AMOUNT column (e.g. Description QTY PRICE or Item PRICE QTY).
            if len(tokens) < 3 or not all(_is_table_numeric_token(tok) for tok in tokens[-2:]):
                continue
            desc_tokens = tokens[:-2]
            first_num, second_num = tokens[-2], tokens[-1]
            if price_before_qty:
                unit_price, quantity = first_num, second_num
            else:
                quantity, unit_price = first_num, second_num
        else:
            trailing_needed = 2 + int(has_unit_price) + int(has_tax)
            if len(tokens) < trailing_needed + 1:
                trailing_needed = 2
                if len(tokens) < 3:
                    continue
                use_tax = False
                use_unit = False
            else:
                use_tax = has_tax
                use_unit = has_unit_price

            trailing = tokens[-trailing_needed:]
            if not all(_is_table_numeric_token(tok) for tok in trailing):
                if len(tokens) >= 3 and all(_is_table_numeric_token(tok) for tok in tokens[-2:]):
                    trailing = tokens[-2:]
                    trailing_needed = 2
                    use_tax = False
                    use_unit = False
                else:
                    continue
            desc_tokens = tokens[:-trailing_needed]
            idx = 0
            if use_unit and price_before_qty:
                unit_price = trailing[idx]
                idx += 1
                quantity = trailing[idx]
                idx += 1
            else:
                quantity = trailing[idx]
                idx += 1
                if use_unit:
                    unit_price = trailing[idx]
                    idx += 1
            if use_tax:
                raw_tax = trailing[idx]
                tax_rate = raw_tax if _PERCENT_TOKEN_RE.fullmatch(raw_tax) else None
                idx += 1
            amount = trailing[idx]

        description = _strip_row_prefix(" ".join(desc_tokens), has_id_prefix=has_id_prefix)
        if not description:
            continue

        items.append(
            {
                "description": description,
                "quantity": quantity,
                "unit_price": unit_price,
                "tax_rate": tax_rate,
                "amount": amount,
            }
        )

    return items


def parse_fatura_table_text(table_text: str) -> list[dict[str, Any]]:
    """Parse multi-line FATURA2 ``TABLE`` text into raw line-item dicts."""
    lines = [line.strip() for line in table_text.splitlines() if line.strip()]
    if not lines:
        return []

    layout = _detect_table_layout(lines[0])
    data_lines = lines[1:] if layout is not None else lines
    return _parse_table_lines(data_lines, layout)


def _try_decimal(token: str) -> Decimal | None:
    try:
        return parse_decimal(token)
    except ValueError:
        return None


def _parse_headerless_other_lines(lines: Sequence[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for raw_line in lines:
        line = _PIPE_CLEAN_RE.sub(" ", raw_line).strip()
        if not line:
            continue
        lowered = line.lower()
        if any(marker in lowered for marker in _HEADERLESS_SKIP_MARKERS):
            continue

        tokens = line.split()
        if len(tokens) < 4:
            continue
        trailing = tokens[-3:]
        if not all(_is_table_numeric_token(tok) for tok in trailing):
            continue

        desc = _strip_row_prefix(" ".join(tokens[:-3]), has_id_prefix=False)
        if not _ALPHA_WORD_RE.search(desc):
            continue

        tok_a, tok_b, tok_c = trailing
        dec_a = _try_decimal(tok_a)
        dec_b = _try_decimal(tok_b)
        dec_c = _try_decimal(tok_c)
        if dec_a is None or dec_b is None or dec_c is None:
            continue
        if abs((dec_a * dec_b) - dec_c) > _CLEAN_TOLERANCE:
            continue

        a_has_curr = bool(_CURRENCY_PREFIX_RE.match(tok_a))
        b_has_curr = bool(_CURRENCY_PREFIX_RE.match(tok_b))
        if a_has_curr and not b_has_curr:
            unit_price, quantity = tok_a, tok_b
        else:
            quantity, unit_price = tok_a, tok_b

        items.append(
            {
                "description": desc,
                "quantity": quantity,
                "unit_price": unit_price,
                "tax_rate": None,
                "amount": tok_c,
            }
        )
    return items


def parse_fatura_other_table_text(other_text: str) -> list[dict[str, Any]]:
    """Extract line items from FATURA2 ``OTHER.text`` when ``TABLE`` is bbox-only."""
    lines = [line.strip() for line in other_text.splitlines() if line.strip()]
    if not lines:
        return []

    has_detached_amount_col = any(line.lower() == "amount" for line in lines)
    for idx, line in enumerate(lines):
        layout = _detect_table_layout(line)
        if layout is not None:
            if not layout["has_amount"] and has_detached_amount_col:
                return []
            parsed = _parse_table_lines(lines[idx + 1 :], layout)
            if parsed:
                return parsed

    return _parse_headerless_other_lines(lines)


def is_clean_fatura_extraction(extraction: InvoiceExtraction) -> bool:
    """Return True when a FATURA2 extraction passes the Option 1 quality gate."""
    if extraction.total_amount is None or not extraction.line_items:
        return False

    for item in extraction.line_items:
        if not _ALPHA_WORD_RE.search(item.description):
            return False

    all_have_amount = all(item.amount is not None for item in extraction.line_items)
    all_have_qty_price = all(
        item.quantity is not None and item.unit_price is not None for item in extraction.line_items
    )

    if all_have_amount:
        for item in extraction.line_items:
            if (
                item.quantity is not None
                and item.unit_price is not None
                and item.amount is not None
                and abs((item.quantity * item.unit_price) - item.amount) > _CLEAN_TOLERANCE
            ):
                return False
        eff_sum = sum(
            (item.amount for item in extraction.line_items if item.amount is not None),
            start=Decimal("0"),
        )
    elif all_have_qty_price:
        eff_sum = sum(
            (
                item.quantity * item.unit_price
                for item in extraction.line_items
                if item.quantity is not None and item.unit_price is not None
            ),
            start=Decimal("0"),
        )
    else:
        return False

    if extraction.subtotal is not None:
        return abs(eff_sum - extraction.subtotal) <= _CLEAN_TOLERANCE

    return len(extraction.line_items) >= 2 and all_have_amount and all_have_qty_price


def _extract_field_text(entry: Any) -> str | None:
    if entry is None:
        return None
    if isinstance(entry, str):
        return entry.strip() or None
    if isinstance(entry, Mapping):
        text = entry.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
        return None
    if isinstance(entry, list):
        parts = [_extract_field_text(item) for item in entry]
        joined = "\n".join(part for part in parts if part)
        return joined or None
    return None


def _normalize_annotation_mapping(raw_annotation: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize both dict-keyed Original_Format and list-based ``annotations`` payloads."""
    ann_list = raw_annotation.get("annotations")
    if isinstance(ann_list, list):
        grouped: dict[str, Any] = {}
        for item in ann_list:
            if not isinstance(item, Mapping):
                continue
            category = item.get("category") or item.get("label") or item.get("key")
            if not isinstance(category, str) or not category.strip():
                continue
            key = category.strip().upper()
            text = item.get("text")
            if key == "TABLE":
                grouped.setdefault("TABLE", []).append(
                    item if "description" in item else {"text": text}
                )
            elif key not in grouped and isinstance(text, str) and text.strip():
                grouped[key] = {"text": text.strip()}
        return grouped

    return {str(key).upper(): value for key, value in raw_annotation.items()}


def _lookup_text(fields: Mapping[str, Any], canonical_name: str) -> str | None:
    for alias in _FIELD_ALIASES[canonical_name]:
        text = _extract_field_text(fields.get(alias))
        if text is not None:
            return text
    return None


def _strip_label(value: str | None, pattern: re.Pattern[str]) -> str | None:
    if value is None:
        return None
    cleaned = pattern.sub("", value).strip()
    return cleaned or None


def _extract_monetary_string(raw_text: str | None) -> str | None:
    """Extract the amount segment after the last colon, avoiding percent rates in labels."""
    if raw_text is None:
        return None
    segment = raw_text.rsplit(":", maxsplit=1)[-1].strip()
    segment = _PAREN_NEG_RE.sub("-", segment)
    match = _NUMERIC_VALUE_RE.search(segment)
    if match is None:
        return None
    return match.group(0).replace(" ", "")


def _detect_currency_from_texts(texts: Sequence[str]) -> str | None:
    for text in texts:
        lowered = text.lower()
        for symbol in _CURRENCY_SYMBOLS_DESC:
            if symbol in lowered:
                return CURRENCY_SYMBOL_MAP[symbol]
        for iso_match in _ISO_TOKEN_RE.finditer(text):
            code = iso_match.group(1).upper()
            if code in _ISO_CURRENCY_ALLOWLIST:
                return code
    return None


def _parse_invoice_info(info_text: str | None) -> dict[str, str]:
    extracted: dict[str, str] = {}
    if not info_text:
        return extracted
    for raw_line in info_text.splitlines():
        line = raw_line.strip()
        lowered = line.lower()
        if "invoice_number" not in extracted and any(
            marker in lowered for marker in ("invoice #", "invoice no", "invoice id", "inv #")
        ):
            val = _strip_label(line, _INV_NUM_LABEL_RE)
            if val:
                extracted["invoice_number"] = val
        elif "due_date" not in extracted and "due date" in lowered:
            val = _strip_label(line, _DUE_DATE_LABEL_RE)
            if val:
                extracted["due_date"] = val
        elif "invoice_date" not in extracted and "date" in lowered:
            val = _strip_label(line, _DATE_LABEL_RE)
            if val:
                extracted["invoice_date"] = val
    return extracted


def _parse_table_entry(entry: Any) -> tuple[list[dict[str, Any]], list[str]]:
    if entry is None:
        return [], []
    if isinstance(entry, str):
        return parse_fatura_table_text(entry), [entry]
    if isinstance(entry, Mapping):
        if "description" in entry:
            texts = [str(v) for v in entry.values() if isinstance(v, str)]
            return [dict(entry)], texts
        text = entry.get("text")
        if isinstance(text, str):
            return parse_fatura_table_text(text), [text]
        return [], []
    if isinstance(entry, list):
        items: list[dict[str, Any]] = []
        texts: list[str] = []
        for elem in entry:
            sub_items, sub_texts = _parse_table_entry(elem)
            items.extend(sub_items)
            texts.extend(sub_texts)
        return items, texts
    return [], []


def _lookup_gst_tax_text(fields: Mapping[str, Any]) -> str | None:
    for key in sorted(fields.keys()):
        if _GST_KEY_RE.fullmatch(key):
            text = _extract_field_text(fields[key])
            if text is not None:
                return text
    return None


def parse_fatura_annotation(raw_annotation: Mapping[str, Any]) -> InvoiceExtraction:
    """Transform a raw FATURA2 annotation mapping into a validated ``InvoiceExtraction``."""
    fields = _normalize_annotation_mapping(raw_annotation)
    info_fallback = _parse_invoice_info(_extract_field_text(fields.get("INVOICE_INFO")))

    vendor_name = _strip_label(_lookup_text(fields, "vendor_name"), _SELLER_LABEL_RE)
    vendor_tax_id = _strip_label(_lookup_text(fields, "vendor_tax_id"), _TAX_ID_LABEL_RE)
    invoice_number = _strip_label(
        _lookup_text(fields, "invoice_number"), _INV_NUM_LABEL_RE
    ) or info_fallback.get("invoice_number")
    invoice_date = _strip_label(
        _lookup_text(fields, "invoice_date"), _DATE_LABEL_RE
    ) or info_fallback.get("invoice_date")
    due_date = _strip_label(
        _lookup_text(fields, "due_date"), _DUE_DATE_LABEL_RE
    ) or info_fallback.get("due_date")

    subtotal_raw = _lookup_text(fields, "subtotal")
    discount_raw = _lookup_text(fields, "discount_amount")
    shipping_raw = _lookup_text(fields, "shipping_amount")
    tax_raw = _lookup_text(fields, "tax_amount") or _lookup_gst_tax_text(fields)
    total_raw = _lookup_text(fields, "total_amount")

    line_items, table_texts = _parse_table_entry(fields.get("TABLE"))
    if not line_items:
        other_text = _extract_field_text(fields.get("OTHER"))
        if other_text:
            line_items = parse_fatura_other_table_text(other_text)
            if line_items:
                table_texts = [
                    " ".join(str(val) for val in item.values() if isinstance(val, str))
                    for item in line_items
                ]

    explicit_currency = normalize_currency(_lookup_text(fields, "currency"))
    if explicit_currency is not None and explicit_currency not in _ISO_CURRENCY_ALLOWLIST:
        explicit_currency = None

    currency = explicit_currency or _detect_currency_from_texts(
        [
            t
            for t in (total_raw, subtotal_raw, tax_raw, discount_raw, shipping_raw, *table_texts)
            if t is not None
        ]
    )

    payload: dict[str, Any] = {
        "vendor_name": vendor_name,
        "vendor_tax_id": vendor_tax_id,
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "due_date": due_date,
        "currency": currency,
        "subtotal": _extract_monetary_string(subtotal_raw),
        "discount_amount": _extract_monetary_string(discount_raw),
        "shipping_amount": _extract_monetary_string(shipping_raw),
        "tax_amount": _extract_monetary_string(tax_raw),
        "total_amount": _extract_monetary_string(total_raw),
        "line_items": line_items,
    }
    return parse_invoice_extraction(payload)


def _is_coco_aggregate_file(json_path: Path) -> bool:
    if "coco" in json_path.stem.lower():
        return True
    try:
        with json_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and "images" in data and "categories" in data


def _find_matching_image(ann_path: Path, input_dir: Path) -> Path:
    stem = ann_path.stem
    candidate_dirs = [
        ann_path.parent,
        input_dir / "images",
        input_dir / "Images",
        input_dir / "JPEGImages",
    ]
    for parent in ann_path.parents:
        if parent.name.lower() == "annotations":
            candidate_dirs.extend(
                [
                    parent.parent / "images",
                    parent.parent / "Images",
                    parent.parent / "JPEGImages",
                ]
            )
            break

    seen: set[Path] = set()
    for directory in candidate_dirs:
        if directory in seen or not directory.is_dir():
            continue
        seen.add(directory)
        for ext in sorted(SUPPORTED_IMAGE_EXTENSIONS):
            candidate = directory / f"{stem}{ext}"
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"No matching invoice image found for annotation {ann_path} under {input_dir}."
    )


def find_fatura_pairs(input_dir: Path) -> list[tuple[Path, Path]]:
    """Discover sorted ``(annotation_json, image_path)`` pairs under ``input_dir``."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"FATURA2 input directory not found: {input_dir}")

    original_dirs = [
        path for path in input_dir.rglob("*") if path.is_dir() and path.name == "Original_Format"
    ]
    if original_dirs:
        json_files = sorted(
            json_path for folder in original_dirs for json_path in folder.glob("*.json")
        )
    else:
        ann_dirs = [
            path
            for path in input_dir.rglob("*")
            if path.is_dir() and path.name.lower() == "annotations"
        ]
        if ann_dirs:
            json_files = sorted(
                json_path for folder in ann_dirs for json_path in folder.rglob("*.json")
            )
        else:
            json_files = sorted(input_dir.rglob("*.json"))

    pairs: list[tuple[Path, Path]] = []
    for json_path in json_files:
        if _is_coco_aggregate_file(json_path):
            continue
        image_path = _find_matching_image(json_path, input_dir)
        pairs.append((json_path, image_path))
    return pairs


def convert_fatura_dataset(
    input_dir: Path,
    output_path: Path,
    *,
    limit: int | None = None,
    filter_clean: bool = False,
    min_template_samples: int = 0,
) -> list[dict[str, Any]]:
    """Convert raw FATURA2 annotations under ``input_dir`` into a canonical JSONL file."""
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1 when provided, got {limit}.")
    if min_template_samples < 0:
        raise ValueError(f"min_template_samples must be >= 0, got {min_template_samples}.")

    pairs = find_fatura_pairs(input_dir)
    if limit is not None and not filter_clean:
        pairs = pairs[:limit]

    records: list[dict[str, Any]] = []
    for ann_path, image_path in pairs:
        with ann_path.open("r", encoding="utf-8") as handle:
            raw_annotation = json.load(handle)
        if not isinstance(raw_annotation, Mapping):
            raise ValueError(f"Expected JSON object in FATURA2 annotation {ann_path}.")
        extraction = parse_fatura_annotation(raw_annotation)
        if filter_clean and not is_clean_fatura_extraction(extraction):
            continue
        records.append(
            {
                "id": f"fatura2_{ann_path.stem}",
                "source": "fatura2",
                "template_id": extract_template_id(ann_path, raw_annotation),
                "split": "unassigned",
                "image_path": image_path.as_posix(),
                "target_json": extraction.model_dump(mode="json"),
            }
        )

    if min_template_samples > 0:
        tpl_counts = Counter(str(rec["template_id"]) for rec in records)
        kept_tpls = {tpl for tpl, count in tpl_counts.items() if count >= min_template_samples}
        records = [rec for rec in records if rec["template_id"] in kept_tpls]

    if limit is not None and filter_clean:
        records = records[:limit]

    write_jsonl(output_path, records)
    return records


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert raw FATURA2 annotations to canonical InvoiceExtraction JSONL."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Root directory of extracted FATURA2 dataset.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination canonical JSONL path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of invoices to convert.",
    )
    parser.add_argument(
        "--filter-clean",
        action="store_true",
        help="Keep only math-verified clean extractions with alphabetic line descriptions.",
    )
    parser.add_argument(
        "--min-template-samples",
        type=int,
        default=0,
        help="Keep only templates with at least this many converted records.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """CLI entrypoint for FATURA2 conversion."""
    args = _build_parser().parse_args(argv)
    records = convert_fatura_dataset(
        args.input_dir,
        args.output_path,
        limit=args.limit,
        filter_clean=args.filter_clean,
        min_template_samples=args.min_template_samples,
    )
    n_tpls = len({str(rec["template_id"]) for rec in records})
    print(f"Converted {len(records)} FATURA2 records ({n_tpls} templates) to {args.output_path}")
    return records


if __name__ == "__main__":
    main()
