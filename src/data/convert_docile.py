"""Convert single-page DocILE B2B invoices into canonical InvoiceExtraction JSONL."""

import argparse
import json
import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from src.data.dedup_and_split import write_jsonl
from src.data.preprocess import DEFAULT_DPI, rasterize_document
from src.schemas.invoice import InvoiceExtraction
from src.schemas.normalizer import (
    CURRENCY_SYMBOL_MAP,
    normalize_currency,
    parse_decimal,
    parse_invoice_extraction,
)

DEFAULT_INPUT_DIR = Path("data/raw/docile")
DEFAULT_OUTPUT_PATH = Path("data/processed/docile_canonical.jsonl")
DEFAULT_IMAGES_DIR = Path("data/processed/docile_images")
DEFAULT_SEED = 42
DEFAULT_MAX_TEST_SAMPLES = 300
DEFAULT_VAL_SAMPLES = 250
DEFAULT_INVOICE_DOC_TYPES: frozenset[str] = frozenset(
    {
        "tax_invoice",
        "receipt",
        "proforma",
        "credit_note",
        "debit_note",
        "utility_bill",
    }
)

_CURRENCY_SYMBOLS_DESC: tuple[str, ...] = tuple(
    sorted(CURRENCY_SYMBOL_MAP.keys(), key=len, reverse=True)
)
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
_ISO_TOKEN_RE = re.compile(r"\b([A-Za-z]{3})\b")
_TRAILING_NOISE_RE = re.compile(r"[*†‡#]+$")
_LEADING_CURRENCY_PREFIX_RE = re.compile(r"^[A-Za-z]{3}\s+")


def _bbox_coords(entry: Mapping[str, Any]) -> tuple[float, float]:
    bbox = entry.get("bbox")
    if isinstance(bbox, Sequence) and len(bbox) >= 2:
        try:
            return float(bbox[1]), float(bbox[0])
        except (TypeError, ValueError):
            pass
    return 0.0, 0.0


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    return normalized or None


def _try_parse_docile_decimal(text: str | None) -> Decimal | None:
    """Parse noisy real-world DocILE numeric strings at the dataset boundary."""
    cleaned = _clean_text(text)
    if cleaned is None:
        return None
    cleaned = _TRAILING_NOISE_RE.sub("", cleaned).strip()
    if cleaned.endswith("-") and len(cleaned) > 1:
        cleaned = f"-{cleaned[:-1].strip()}"
    if not cleaned:
        return None
    try:
        return parse_decimal(cleaned)
    except ValueError:
        stripped_iso = _LEADING_CURRENCY_PREFIX_RE.sub("", cleaned).strip()
        if stripped_iso != cleaned:
            try:
                return parse_decimal(stripped_iso)
            except ValueError:
                return None
        return None


def _detect_currency_from_texts(texts: Sequence[str]) -> str | None:
    for text in texts:
        lowered = text.lower()
        for symbol in _CURRENCY_SYMBOLS_DESC:
            if symbol in lowered:
                return CURRENCY_SYMBOL_MAP[symbol]
        for match in _ISO_TOKEN_RE.finditer(text):
            code = match.group(1).upper()
            if code in _ISO_CURRENCY_ALLOWLIST:
                return code
    return None


def _select_topmost_text(entries: Sequence[Mapping[str, Any]]) -> str | None:
    candidates = [
        (_bbox_coords(entry), text)
        for entry in entries
        if (text := _clean_text(entry.get("text"))) is not None
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0][0], item[0][1]))
    return candidates[0][1]


def _select_monetary_total(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Decimal | None, list[str]]:
    """Deduplicate identical normalized amounts and break distinct ties by bottom-most y0."""
    parsed: list[tuple[tuple[float, float], Decimal, str]] = []
    raw_texts: list[str] = []
    for entry in entries:
        text = _clean_text(entry.get("text"))
        if text is None:
            continue
        raw_texts.append(text)
        value = _try_parse_docile_decimal(text)
        if value is not None:
            parsed.append((_bbox_coords(entry), value, text))

    if not parsed:
        return None, raw_texts

    unique_values = {value for _, value, _ in parsed}
    if len(unique_values) == 1:
        return parsed[0][1], raw_texts

    # Multiple distinct totals: prefer the bottom-most value on the page (final summary row).
    parsed.sort(key=lambda item: (item[0][0], item[0][1]), reverse=True)
    return parsed[0][1], raw_texts


def _resolve_currency(
    fields_by_type: Mapping[str, list[Mapping[str, Any]]],
    metadata: Mapping[str, Any],
    fallback_texts: Sequence[str],
) -> str | None:
    explicit = _select_topmost_text(fields_by_type.get("currency_code_amount_due", ()))
    explicit_norm = normalize_currency(explicit)
    if explicit_norm in _ISO_CURRENCY_ALLOWLIST:
        return explicit_norm

    meta_curr_raw = metadata.get("currency")
    if isinstance(meta_curr_raw, str) and meta_curr_raw.strip().lower() != "other":
        meta_norm = normalize_currency(meta_curr_raw)
        if meta_norm in _ISO_CURRENCY_ALLOWLIST:
            return meta_norm

    return _detect_currency_from_texts(fallback_texts)


def _extract_tax_amount(
    fields_by_type: Mapping[str, list[Mapping[str, Any]]],
) -> tuple[Decimal | None, list[str]]:
    total_tax, raw_texts = _select_monetary_total(fields_by_type.get("amount_total_tax", ()))
    if total_tax is not None:
        return total_tax, raw_texts

    detail_entries = fields_by_type.get("tax_detail_tax", ())
    detail_values: list[Decimal] = []
    detail_texts: list[str] = []
    for entry in detail_entries:
        text = _clean_text(entry.get("text"))
        if text is None:
            continue
        detail_texts.append(text)
        value = _try_parse_docile_decimal(text)
        if value is not None:
            detail_values.append(value)

    if detail_values:
        return sum(detail_values, start=Decimal("0")), detail_texts
    return None, [*raw_texts, *detail_texts]


def _parse_line_items(
    raw_items: Sequence[Mapping[str, Any]],
    *,
    prefer_net: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    grouped: dict[Any, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for item in raw_items:
        fieldtype = item.get("fieldtype")
        if not isinstance(fieldtype, str):
            continue
        grouped[item.get("line_item_id")][fieldtype].append(item)

    ordered_rows: list[tuple[tuple[float, str], dict[str, list[Mapping[str, Any]]]]] = []
    for li_id, row_fields in grouped.items():
        all_entries = [entry for entries in row_fields.values() for entry in entries]
        min_y = min((_bbox_coords(entry)[0] for entry in all_entries), default=0.0)
        ordered_rows.append(((min_y, str(li_id)), row_fields))
    ordered_rows.sort(key=lambda item: item[0])

    line_items: list[dict[str, Any]] = []
    currency_texts: list[str] = []

    amt_keys = (
        ("line_item_amount_net", "line_item_amount_gross")
        if prefer_net
        else ("line_item_amount_gross", "line_item_amount_net")
    )
    price_keys = (
        ("line_item_unit_price_net", "line_item_unit_price_gross")
        if prefer_net
        else ("line_item_unit_price_gross", "line_item_unit_price_net")
    )

    for _, row_fields in ordered_rows:
        desc_entries = sorted(
            row_fields.get("line_item_description", ()),
            key=_bbox_coords,
        )
        desc_parts = [
            part for entry in desc_entries if (part := _clean_text(entry.get("text"))) is not None
        ]
        description = " ".join(desc_parts).strip()
        if not description:
            continue

        amount: Decimal | None = None
        for key in amt_keys:
            amount_val, amt_texts = _select_monetary_total(row_fields.get(key, ()))
            currency_texts.extend(amt_texts)
            if amount_val is not None:
                amount = amount_val
                break
        if amount is None:
            continue

        unit_price: Decimal | None = None
        for key in price_keys:
            price_val, price_texts = _select_monetary_total(row_fields.get(key, ()))
            currency_texts.extend(price_texts)
            if price_val is not None:
                unit_price = price_val
                break

        qty_text = _select_topmost_text(row_fields.get("line_item_quantity", ()))
        quantity = _try_parse_docile_decimal(qty_text)

        tax_rate_text = _select_topmost_text(row_fields.get("line_item_tax_rate", ()))
        tax_rate: Decimal | None = None
        if tax_rate_text is not None:
            cleaned_rate = tax_rate_text.rstrip("%").strip()
            tax_rate = _try_parse_docile_decimal(cleaned_rate)

        row_curr = _select_topmost_text(row_fields.get("line_item_currency", ()))
        if row_curr is not None:
            currency_texts.append(row_curr)

        line_items.append(
            {
                "description": description,
                "quantity": quantity,
                "unit_price": unit_price,
                "tax_rate": tax_rate,
                "amount": amount,
            }
        )

    return line_items, currency_texts


def parse_docile_annotation(raw_annotation: Mapping[str, Any]) -> InvoiceExtraction:
    """Transform a raw DocILE annotation JSON into a validated ``InvoiceExtraction``."""
    metadata = raw_annotation.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise ValueError("DocILE annotation metadata must be a JSON object.")

    fields_by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for entry in raw_annotation.get("field_extractions") or ():
        if not isinstance(entry, Mapping):
            continue
        fieldtype = entry.get("fieldtype")
        if isinstance(fieldtype, str):
            fields_by_type[fieldtype].append(entry)

    vendor_name = _select_topmost_text(fields_by_type.get("vendor_name", ()))
    vendor_tax_id = _select_topmost_text(fields_by_type.get("vendor_tax_id", ()))
    invoice_number = _select_topmost_text(fields_by_type.get("document_id", ()))
    invoice_date = _select_topmost_text(fields_by_type.get("date_issue", ()))
    due_date = _select_topmost_text(fields_by_type.get("date_due", ()))

    subtotal, subtotal_texts = _select_monetary_total(fields_by_type.get("amount_total_net", ()))
    tax_amount, tax_texts = _extract_tax_amount(fields_by_type)

    total_amount, gross_texts = _select_monetary_total(fields_by_type.get("amount_total_gross", ()))
    due_texts: list[str] = []
    if total_amount is None:
        total_amount, due_texts = _select_monetary_total(fields_by_type.get("amount_due", ()))

    prefer_net = subtotal is not None and tax_amount is not None
    raw_items = [
        item
        for item in (raw_annotation.get("line_item_extractions") or ())
        if isinstance(item, Mapping)
    ]
    line_items, item_texts = _parse_line_items(raw_items, prefer_net=prefer_net)

    currency = _resolve_currency(
        fields_by_type,
        metadata,
        [*gross_texts, *due_texts, *subtotal_texts, *tax_texts, *item_texts],
    )

    payload: dict[str, Any] = {
        "vendor_name": vendor_name,
        "vendor_tax_id": vendor_tax_id,
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "due_date": due_date,
        "currency": currency,
        "subtotal": subtotal,
        "discount_amount": None,
        "shipping_amount": None,
        "tax_amount": tax_amount,
        "total_amount": total_amount,
        "line_items": line_items,
    }
    return parse_invoice_extraction(payload, dayfirst=False)


def is_eligible_docile_document(
    raw_annotation: Mapping[str, Any],
    extraction: InvoiceExtraction,
    *,
    allowed_doc_types: frozenset[str] = DEFAULT_INVOICE_DOC_TYPES,
) -> bool:
    """Return True if a DocILE document meets single-page invoice quality criteria."""
    metadata = raw_annotation.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        return False
    if metadata.get("page_count") != 1:
        return False
    doc_type = metadata.get("document_type")
    if doc_type not in allowed_doc_types:
        return False
    if extraction.total_amount is None:
        return False
    return len(extraction.line_items) >= 1


def assign_docile_cluster_splits(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    max_test_samples: int = DEFAULT_MAX_TEST_SAMPLES,
    val_samples: int = DEFAULT_VAL_SAMPLES,
    mode: Literal["cluster_resplit", "test_only"] = "cluster_resplit",
) -> list[dict[str, Any]]:
    """Assign cluster-disjoint ``train`` / ``val`` / ``test_unseen_real`` splits to DocILE."""
    if max_test_samples < 1:
        raise ValueError(f"max_test_samples must be >= 1, got {max_test_samples}.")
    if val_samples < 0:
        raise ValueError(f"val_samples must be >= 0, got {val_samples}.")
    if mode not in {"cluster_resplit", "test_only"}:
        raise ValueError(f"Unsupported mode {mode!r}. Expected 'cluster_resplit' or 'test_only'.")
    if not records:
        return []

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        cid = rec.get("cluster_id")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"DocILE record {rec.get('id')!r} is missing string 'cluster_id'.")
        grouped[cid].append(rec)

    clusters = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(clusters)

    if mode == "test_only":
        selected: list[dict[str, Any]] = []
        for cid in clusters:
            docs = sorted(grouped[cid], key=lambda rec: str(rec["id"]))
            if not selected:
                remaining = max_test_samples
            else:
                remaining = max_test_samples - len(selected)
                if remaining <= 0:
                    break
            for rec in docs[:remaining]:
                selected.append({**rec, "split": "test_unseen_real"})
        return selected

    test_docs: list[dict[str, Any]] = []
    val_docs: list[dict[str, Any]] = []
    train_docs: list[dict[str, Any]] = []

    for cid in clusters:
        docs = sorted(grouped[cid], key=lambda rec: str(rec["id"]))
        if not test_docs or len(test_docs) + len(docs) <= max_test_samples:
            test_docs.extend({**rec, "split": "test_unseen_real"} for rec in docs)
        elif val_samples > 0 and (not val_docs or len(val_docs) + len(docs) <= val_samples):
            val_docs.extend({**rec, "split": "val"} for rec in docs)
        else:
            train_docs.extend({**rec, "split": "train"} for rec in docs)

    assigned_clusters: dict[str, set[str]] = {
        "train": {str(rec["cluster_id"]) for rec in train_docs},
        "val": {str(rec["cluster_id"]) for rec in val_docs},
        "test_unseen_real": {str(rec["cluster_id"]) for rec in test_docs},
    }
    if not assigned_clusters["train"].isdisjoint(assigned_clusters["val"]):
        raise AssertionError("DocILE cluster overlap between train and val.")
    if not assigned_clusters["train"].isdisjoint(assigned_clusters["test_unseen_real"]):
        raise AssertionError("DocILE cluster overlap between train and test_unseen_real.")
    if not assigned_clusters["val"].isdisjoint(assigned_clusters["test_unseen_real"]):
        raise AssertionError("DocILE cluster overlap between val and test_unseen_real.")

    return [*train_docs, *val_docs, *test_docs]


def rasterize_docile_page(
    pdf_path: Path,
    image_path: Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Rasterize a single-page DocILE PDF to PNG, reusing existing files."""
    if image_path.is_file():
        return image_path
    pages = rasterize_document(pdf_path, dpi=dpi, max_pages=1)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(image_path, format="PNG")
    return image_path


def _load_doc_ids(input_dir: Path, source_split: str) -> list[str]:
    split_file = input_dir / f"{source_split}.json"
    if split_file.is_file():
        raw = json.loads(split_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"Expected JSON list of doc IDs in {split_file}.")
        return sorted(str(doc_id) for doc_id in raw)

    ann_dir = input_dir / "annotations"
    if ann_dir.is_dir():
        return sorted(path.stem for path in ann_dir.glob("*.json"))

    raise FileNotFoundError(f"Could not find {split_file} or annotations/ in {input_dir}.")


def convert_docile_dataset(
    input_dir: Path,
    output_path: Path,
    *,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    source_split: str = "trainval",
    mode: Literal["cluster_resplit", "test_only"] = "cluster_resplit",
    max_test_samples: int = DEFAULT_MAX_TEST_SAMPLES,
    val_samples: int = DEFAULT_VAL_SAMPLES,
    seed: int = DEFAULT_SEED,
    dpi: int = DEFAULT_DPI,
    allowed_doc_types: frozenset[str] = DEFAULT_INVOICE_DOC_TYPES,
) -> list[dict[str, Any]]:
    """Convert eligible single-page DocILE invoices to canonical JSONL and rasterized PNGs."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"DocILE input directory not found: {input_dir}")

    ann_dir = input_dir / "annotations"
    pdf_dir = input_dir / "pdfs"
    doc_ids = _load_doc_ids(input_dir, source_split)

    eligible: list[tuple[Path, dict[str, Any]]] = []
    for doc_id in doc_ids:
        ann_path = ann_dir / f"{doc_id}.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Missing DocILE annotation: {ann_path}")
        raw_annotation = json.loads(ann_path.read_text(encoding="utf-8"))
        if not isinstance(raw_annotation, Mapping):
            raise ValueError(f"Expected JSON object in DocILE annotation {ann_path}.")

        metadata = raw_annotation.get("metadata") or {}
        if metadata.get("page_count") != 1:
            continue
        if metadata.get("document_type") not in allowed_doc_types:
            continue

        extraction = parse_docile_annotation(raw_annotation)
        if not is_eligible_docile_document(
            raw_annotation, extraction, allowed_doc_types=allowed_doc_types
        ):
            continue

        raw_cluster = metadata.get("cluster_id")
        if raw_cluster is None:
            raise ValueError(f"DocILE document {doc_id!r} is missing metadata.cluster_id.")
        cluster_key = f"docile_c{raw_cluster}"

        pdf_path = pdf_dir / f"{doc_id}.pdf"
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Missing DocILE PDF: {pdf_path}")

        image_path = images_dir / f"{doc_id}.png"
        eligible.append(
            (
                pdf_path,
                {
                    "id": f"docile_{doc_id}",
                    "source": "docile",
                    "template_id": cluster_key,
                    "cluster_id": cluster_key,
                    "split": "unassigned",
                    "image_path": image_path.as_posix(),
                    "target_json": extraction.model_dump(mode="json"),
                },
            )
        )

    pdf_by_id = {rec["id"]: pdf_path for pdf_path, rec in eligible}
    assigned = assign_docile_cluster_splits(
        [rec for _, rec in eligible],
        seed=seed,
        max_test_samples=max_test_samples,
        val_samples=val_samples,
        mode=mode,
    )

    for rec in assigned:
        rasterize_docile_page(pdf_by_id[rec["id"]], Path(rec["image_path"]), dpi=dpi)

    write_jsonl(output_path, assigned)
    return assigned


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert single-page DocILE B2B invoices to canonical JSONL."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Root directory of extracted DocILE annotated-trainval dataset.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination canonical JSONL path.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Directory to write rasterized single-page DocILE PNG images.",
    )
    parser.add_argument(
        "--source-split",
        type=str,
        default="trainval",
        help="DocILE split JSON stem to load (default: trainval).",
    )
    parser.add_argument(
        "--mode",
        choices=("cluster_resplit", "test_only"),
        default="cluster_resplit",
        help="Cluster splitting mode (default: cluster_resplit).",
    )
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=DEFAULT_MAX_TEST_SAMPLES,
        help="Target sample count for test_unseen_real (default: 300).",
    )
    parser.add_argument(
        "--val-samples",
        type=int,
        default=DEFAULT_VAL_SAMPLES,
        help="Target sample count for DocILE val split in cluster_resplit mode (default: 250).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="PDF rasterization DPI.")
    return parser


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """CLI entrypoint for DocILE conversion."""
    args = _build_parser().parse_args(argv)
    records = convert_docile_dataset(
        args.input_dir,
        args.output_path,
        images_dir=args.images_dir,
        source_split=args.source_split,
        mode=args.mode,
        max_test_samples=args.max_test_samples,
        val_samples=args.val_samples,
        seed=args.seed,
        dpi=args.dpi,
    )
    counts: dict[str, int] = defaultdict(int)
    for rec in records:
        counts[str(rec["split"])] += 1
    summary = ", ".join(f"{name}={counts[name]}" for name in sorted(counts))
    print(f"Converted {len(records)} DocILE records ({summary}) to {args.output_path}")
    return records


if __name__ == "__main__":
    main()
