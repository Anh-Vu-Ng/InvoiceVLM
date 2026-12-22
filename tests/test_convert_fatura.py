"""Unit tests for the FATURA2 canonical JSONL converter."""

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.convert_fatura import (
    convert_fatura_dataset,
    extract_template_id,
    find_fatura_pairs,
    is_clean_fatura_extraction,
    main,
    parse_fatura_annotation,
    parse_fatura_other_table_text,
    parse_fatura_table_text,
)
from src.data.dedup_and_split import dedup_and_split_records, read_jsonl
from src.schemas.invoice import InvoiceExtraction
from src.validation.reconciler import reconcile_invoice


def _make_pattern_image(seed: int, size: int = 128) -> Image.Image:
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    arr = np.repeat(np.repeat(grid, size // 8, axis=0), size // 8, axis=1)
    return Image.fromarray(arr, mode="RGB")


def _sample_original_format() -> dict[str, object]:
    return {
        "SELLER_NAME": {"text": "Seller: Northwind Hardware Ltd."},
        "GSTIN": {"text": "GSTIN: 29AABCU9603R1ZM"},
        "NUMBER": {"text": "INVOICE ID INV/27-35/746"},
        "DATE": {"text": "Date: 15-Oct-2022"},
        "DUE_DATE": {"text": "Due Date : 30-Oct-2022"},
        "SUB_TOTAL": {"text": "SUB_TOTAL : 450.00 EUR"},
        "DISCOUNT": {"text": "DISCOUNT(4.5%): (-) 20.25"},
        "TAX": {"text": "TAX:VAT (6.00%): 25.79 EUR"},
        "TOTAL": {"text": "TOTAL : 455.54 EUR"},
        "TABLE": [
            {
                "text": (
                    "QTY DESCRIPTION UNIT PRICE AMOUNT\n"
                    "2 Server 3000 Pro 150.00 300.00\n"
                    "1 Rack Mount Kit 150.00 150.00"
                )
            }
        ],
    }


class TestExtractTemplateId:
    @pytest.mark.parametrize(
        ("filename", "payload", "expected"),
        [
            ("template1_Instance0.json", {}, "template_01"),
            ("template12_Instance45.json", {}, "template_12"),
            ("tpl_03_001.json", {}, "tpl_03"),
            ("custom_doc.json", {"template_id": "my_layout_07"}, "my_layout_07"),
            ("custom_doc.json", {"template_name": "layout_alpha"}, "layout_alpha"),
            ("vendorX_Instance9.json", {}, "vendorX"),
        ],
    )
    def test_extracts_canonical_template_id(
        self, filename: str, payload: dict[str, object], expected: str
    ) -> None:
        assert extract_template_id(Path(filename), payload) == expected


class TestParseFaturaTableText:
    def test_qty_first_table_keeps_numbers_inside_description(self) -> None:
        text = (
            "QTY DESCRIPTION UNIT PRICE AMOUNT\n"
            "2 Server 3000 Pro 150.00 300.00\n"
            "---------------------------------\n"
            "1 Rack Mount Kit 150.00 150.00\n"
        )
        items = parse_fatura_table_text(text)

        assert items == [
            {
                "description": "Server 3000 Pro",
                "quantity": "2",
                "unit_price": "150.00",
                "tax_rate": None,
                "amount": "300.00",
            },
            {
                "description": "Rack Mount Kit",
                "quantity": "1",
                "unit_price": "150.00",
                "tax_rate": None,
                "amount": "150.00",
            },
        ]

    def test_description_first_table_with_tax_percent_column(self) -> None:
        text = (
            "DESCRIPTION QTY UNIT PRICE TAX AMOUNT\n"
            "Cloud Hosting Plan 3 $100.00 10% $300.00\n"
            "Support Tier 2 1 $50.00 10% $50.00\n"
        )
        items = parse_fatura_table_text(text)

        assert items == [
            {
                "description": "Cloud Hosting Plan",
                "quantity": "3",
                "unit_price": "$100.00",
                "tax_rate": "10%",
                "amount": "$300.00",
            },
            {
                "description": "Support Tier 2",
                "quantity": "1",
                "unit_price": "$50.00",
                "tax_rate": "10%",
                "amount": "$50.00",
            },
        ]

    def test_three_column_table_without_unit_price(self) -> None:
        text = "DESCRIPTION QTY AMOUNT\nConsulting Services 4 800.00\n"
        items = parse_fatura_table_text(text)

        assert items == [
            {
                "description": "Consulting Services",
                "quantity": "4",
                "unit_price": None,
                "tax_rate": None,
                "amount": "800.00",
            }
        ]


class TestParseFaturaAnnotation:
    def test_original_format_parses_cleanly_and_reconciles(self) -> None:
        extraction = parse_fatura_annotation(_sample_original_format())

        assert extraction.vendor_name == "Northwind Hardware Ltd."
        assert extraction.vendor_tax_id == "29AABCU9603R1ZM"
        assert extraction.invoice_number == "INV/27-35/746"
        assert extraction.invoice_date == "2022-10-15"
        assert extraction.due_date == "2022-10-30"
        assert extraction.currency == "EUR"
        assert extraction.subtotal == Decimal("450.00")
        assert extraction.discount_amount == Decimal("20.25")
        assert extraction.shipping_amount is None
        assert extraction.tax_amount == Decimal("25.79")
        assert extraction.total_amount == Decimal("455.54")
        assert len(extraction.line_items) == 2
        assert extraction.line_items[0].description == "Server 3000 Pro"
        assert extraction.line_items[0].quantity == Decimal("2")
        assert extraction.line_items[0].unit_price == Decimal("150.00")
        assert extraction.line_items[0].amount == Decimal("300.00")

        rec = reconcile_invoice(extraction)
        assert rec.is_valid is True
        assert rec.needs_review is False

    def test_invoice_info_fallback_and_structured_table_rows(self) -> None:
        raw = {
            "SELLER_NAME": {"text": "Acme Corp"},
            "INVOICE_INFO": {
                "text": ("Invoice #: INV-9001\nInvoice Date: 05-Nov-2023\nDue Date: 20-Nov-2023")
            },
            "TABLE": [
                {
                    "description": "Widget A",
                    "quantity": "2",
                    "unit_price": "$25.00",
                    "amount": "$50.00",
                }
            ],
            "SUB_TOTAL": {"text": "SUB_TOTAL: $50.00"},
            "TAX": {"text": "TAX: $5.00"},
            "TOTAL": {"text": "TOTAL: $55.00"},
        }
        extraction = parse_fatura_annotation(raw)

        assert extraction.vendor_name == "Acme Corp"
        assert extraction.invoice_number == "INV-9001"
        assert extraction.invoice_date == "2023-11-05"
        assert extraction.due_date == "2023-11-20"
        assert extraction.currency == "USD"
        assert extraction.subtotal == Decimal("50.00")
        assert extraction.tax_amount == Decimal("5.00")
        assert extraction.total_amount == Decimal("55.00")
        assert len(extraction.line_items) == 1
        assert extraction.line_items[0].description == "Widget A"

    def test_annotations_list_format(self) -> None:
        raw = {
            "template_name": "template_4",
            "annotations": [
                {"category": "SELLER_NAME", "text": "Beta Supplies"},
                {"category": "NUMBER", "text": "Invoice # B-100"},
                {"category": "DATE", "text": "2024-01-10"},
                {"category": "TOTAL", "text": "TOTAL: £120.00"},
                {"category": "TABLE", "text": "DESCRIPTION QTY AMOUNT\nPaper Box 6 £20.00"},
            ],
        }
        extraction = parse_fatura_annotation(raw)

        assert extraction.vendor_name == "Beta Supplies"
        assert extraction.invoice_number == "B-100"
        assert extraction.invoice_date == "2024-01-10"
        assert extraction.currency == "GBP"
        assert extraction.total_amount == Decimal("120.00")
        assert len(extraction.line_items) == 1
        assert extraction.line_items[0].description == "Paper Box"

    def test_currency_ignores_tax_vat_due_words(self) -> None:
        raw = {
            "SUB_TOTAL": {"text": "SUB_TOTAL: 100.00"},
            "TAX": {"text": "TAX: VAT DUE 10.00"},
            "TOTAL": {"text": "TOTAL: 110.00"},
            "TABLE": {"text": "QTY DESCRIPTION AMOUNT\n1 Item 100.00"},
        }
        extraction = parse_fatura_annotation(raw)

        assert extraction.currency is None
        assert extraction.tax_amount == Decimal("10.00")
        assert extraction.total_amount == Decimal("110.00")

    def test_gstin_seller_maps_and_gstin_buyer_ignored(self) -> None:
        raw_seller = {
            "GSTIN_SELLER": {"text": "(GSTIN: 12345670 00070007"},
            "GSTIN_BUYER": {"text": "GSTIN: OG@AAMFCO376K124"},
            "TOTAL": {"text": "TOTAL : 100.00 USD"},
        }
        ext_seller = parse_fatura_annotation(raw_seller)
        assert ext_seller.vendor_tax_id == "12345670 00070007"

        raw_buyer_only = {
            "GSTIN_BUYER": {"text": "GSTIN: OG@AAMFCO376K124"},
            "TOTAL": {"text": "TOTAL : 100.00 USD"},
        }
        ext_buyer_only = parse_fatura_annotation(raw_buyer_only)
        assert ext_buyer_only.vendor_tax_id is None

    @pytest.mark.parametrize(
        ("gst_key", "gst_text", "expected"),
        [
            ("GST(7%)", "GST(7%) : 45.21", Decimal("45.21")),
            ("GST(18%)", "GST(18%) : 18.00", Decimal("18.00")),
            ("GST(2.5%)", "GST(2.5%) : 5.50", Decimal("5.50")),
        ],
    )
    def test_gst_rate_key_maps_to_tax_amount(
        self, gst_key: str, gst_text: str, expected: Decimal
    ) -> None:
        raw = {
            gst_key: {"text": gst_text},
            "TOTAL": {"text": "TOTAL : 100.00 USD"},
        }
        extraction = parse_fatura_annotation(raw)
        assert extraction.tax_amount == expected

    def test_other_text_fallback_when_table_is_bbox_only(self) -> None:
        raw_t09 = {
            "SELLER_NAME": {"text": "Navarro, Ford and Bryan"},
            "TOTAL": {"text": "TOTAL : 778.46 USD"},
            "TABLE": [[{"bbox": [[10, 20], [500, 300]]}]],
            "OTHER": {
                "text": (
                    "INVOICE\n"
                    "Qty Description Unit Price Amount\n"
                    "4.00 Worry fire. 56.65 226.60\n"
                    "6.00 Age letter wall. 58.89 353.34\n"
                    "3.00 Around into. 54.82 164.46\n"
                    "TOTAL : 778.46 USD\n"
                )
            },
        }
        ext = parse_fatura_annotation(raw_t09)
        assert len(ext.line_items) == 3
        assert ext.line_items[0].description == "Worry fire."
        assert ext.line_items[0].quantity == Decimal("4.00")
        assert ext.line_items[0].unit_price == Decimal("56.65")
        assert ext.line_items[0].amount == Decimal("226.60")

    def test_monetary_tax_column_sets_tax_rate_none(self) -> None:
        other_text = (
            "ITEMS QUANTITY PRICE TAX AMOUNT\n"
            "Prove amount sell. 1.00 $64.54 $0.00 $64.54\n"
            "Assume against. 6.00 $62.36 $0.00 $374.16\n"
            "DISCOUNT(2.14%): (-) 9.39\n"
            "TOTAL : 441.14 EUR\n"
        )
        items = parse_fatura_other_table_text(other_text)
        assert len(items) == 2
        assert items[0] == {
            "description": "Prove amount sell.",
            "quantity": "1.00",
            "unit_price": "$64.54",
            "tax_rate": None,
            "amount": "$64.54",
        }
        assert items[1]["amount"] == "$374.16"

    def test_id_prefixed_pipe_table_strips_index_id_and_pipes(self) -> None:
        other_text = (
            "# ID Item name Quantity Unit price Amount\n"
            "1 500269 | Community region. 3.00 $93.42 $280.26\n"
            "2 | 529444 Your radio. 4.00 $32.13 $128.52\n"
            "TOTAL : 408.78 $\n"
        )
        items = parse_fatura_other_table_text(other_text)
        assert len(items) == 2
        assert items[0]["description"] == "Community region."
        assert items[0]["quantity"] == "3.00"
        assert items[0]["unit_price"] == "$93.42"
        assert items[0]["amount"] == "$280.26"
        assert items[1]["description"] == "Your radio."
        assert items[1]["amount"] == "$128.52"

    def test_table_ignores_malformed_trailing_dot_ocr_numeric_token(self) -> None:
        other_text = (
            "# ID Item name Quantity Unit price Amount\n"
            "1 500269 | Community region. 3.00 $26.27. $78.81\n"
            "2 529444 | Your radio. 4.00 $32.13 $128.52\n"
            "TOTAL : 207.33 $\n"
        )
        items = parse_fatura_other_table_text(other_text)
        assert len(items) == 1
        assert items[0]["description"] == "Your radio."

    def test_three_column_desc_qty_price_keeps_amount_none(self) -> None:
        other_text = (
            "Description QUANTITY PRICE\n"
            "Resource above real. 5.00 $87.40\n"
            "Manage. 3.00 $66.60\n"
            "SUB_TOTAL : 636.80 $\n"
        )
        items = parse_fatura_other_table_text(other_text)
        assert len(items) == 2
        assert items[0] == {
            "description": "Resource above real.",
            "quantity": "5.00",
            "unit_price": "$87.40",
            "tax_rate": None,
            "amount": None,
        }

    def test_three_column_item_price_qty_swaps_columns_and_keeps_amount_none(self) -> None:
        other_text = (
            "Item Price Quantity\n"
            "Probably level beautiful. 59.41 5.00\n"
            "Walk amount suffer. 75.23 4.00\n"
            "SUB_TOTAL : 597.97 USD\n"
        )
        items = parse_fatura_other_table_text(other_text)
        assert len(items) == 2
        assert items[0] == {
            "description": "Probably level beautiful.",
            "quantity": "5.00",
            "unit_price": "59.41",
            "tax_rate": None,
            "amount": None,
        }

    def test_four_column_item_price_qty_amount_swaps_price_and_qty(self) -> None:
        other_text = (
            "Item Price Quantity Amount\n"
            "Director pay relationship. 84.27 1.00 84.27\n"
            "Sense man animal. 83.16 3.00 249.48\n"
            "TOTAL : 333.75 EUR\n"
        )
        items = parse_fatura_other_table_text(other_text)
        assert len(items) == 2
        assert items[1] == {
            "description": "Sense man animal.",
            "quantity": "3.00",
            "unit_price": "83.16",
            "tax_rate": None,
            "amount": "249.48",
        }

    def test_detached_amount_column_in_other_text_is_rejected(self) -> None:
        other_text = (
            "Item Price Quantity\n"
            "Probably level beautiful. 59.41 5.00\n"
            "Walk amount suffer. 75.23 4.00\n"
            "SUB_TOTAL : 597.97 $\n"
            "Amount\n"
            "297.05\n"
            "300.92\n"
        )
        assert parse_fatura_other_table_text(other_text) == []

    def test_headerless_other_text_uses_currency_symbol_and_math_check(self) -> None:
        other_t11 = (
            "TAX INVOICE\n"
            "Invoice number INV/72-06/714\n"
            "Property range. $17.53 5.00 $87.65\n"
            "Accept drug. $45.24 2.00 $90.48\n"
            "SUB_TOTAL : 178.13 $\n"
        )
        items_t11 = parse_fatura_other_table_text(other_t11)
        assert len(items_t11) == 2
        assert items_t11[0]["unit_price"] == "$17.53"
        assert items_t11[0]["quantity"] == "5.00"
        assert items_t11[0]["amount"] == "$87.65"

        other_t16 = (
            "COMMERCIAL INVOICE\n"
            "Evidence generation charge. 6.00 $12.19 $73.14\n"
            "Other item. 2.00 $10.00 $20.00\n"
            "SUB_TOTAL : 93.14 $\n"
        )
        items_t16 = parse_fatura_other_table_text(other_t16)
        assert len(items_t16) == 2
        assert items_t16[0]["quantity"] == "6.00"
        assert items_t16[0]["unit_price"] == "$12.19"
        assert items_t16[0]["amount"] == "$73.14"

    def test_is_clean_fatura_extraction_quality_gate(self) -> None:
        clean_4col = parse_fatura_annotation(_sample_original_format())
        assert is_clean_fatura_extraction(clean_4col) is True

        clean_3col = parse_fatura_annotation(
            {
                "SUB_TOTAL": {"text": "SUB_TOTAL : 636.80 $"},
                "TOTAL": {"text": "TOTAL : 650.00 $"},
                "TABLE": [[{"bbox": [[0, 0], [100, 100]]}]],
                "OTHER": {
                    "text": (
                        "Description QUANTITY PRICE\n"
                        "Resource above real. 5.00 $87.40\n"
                        "Manage. 3.00 $66.60\n"
                        "SUB_TOTAL : 636.80 $\n"
                    )
                },
            }
        )
        assert is_clean_fatura_extraction(clean_3col) is True

        clean_no_sub = parse_fatura_annotation(
            {
                "TOTAL": {"text": "TOTAL : 408.78 $"},
                "OTHER": {
                    "text": (
                        "Qty Description Unit Price Amount\n"
                        "3.00 Community region. $93.42 $280.26\n"
                        "4.00 Your radio. $32.13 $128.52\n"
                        "TOTAL : 408.78 $\n"
                    )
                },
            }
        )
        assert is_clean_fatura_extraction(clean_no_sub) is True

        missing_total = parse_fatura_annotation(
            {
                "SUB_TOTAL": {"text": "SUB_TOTAL : 100.00 USD"},
                "TABLE": {"text": "QTY DESCRIPTION UNIT PRICE AMOUNT\n2 Item A 50.00 100.00"},
            }
        )
        assert is_clean_fatura_extraction(missing_total) is False

        bad_sum = parse_fatura_annotation(
            {
                "SUB_TOTAL": {"text": "SUB_TOTAL : 500.00 USD"},
                "TOTAL": {"text": "TOTAL : 500.00 USD"},
                "TABLE": {"text": "QTY DESCRIPTION UNIT PRICE AMOUNT\n2 Item A 50.00 100.00"},
            }
        )
        assert is_clean_fatura_extraction(bad_sum) is False

        non_alpha_desc = parse_fatura_annotation(
            {
                "SUB_TOTAL": {"text": "SUB_TOTAL : 100.00 USD"},
                "TOTAL": {"text": "TOTAL : 100.00 USD"},
                "TABLE": {"text": "QTY DESCRIPTION UNIT PRICE AMOUNT\n2 12345 50.00 100.00"},
            }
        )
        assert is_clean_fatura_extraction(non_alpha_desc) is False

        empty_items = parse_fatura_annotation({"TOTAL": {"text": "TOTAL : 100.00 USD"}})
        assert is_clean_fatura_extraction(empty_items) is False


class TestConvertFaturaDatasetAndCLI:
    def _build_zenodo_fixture(self, root: Path, names: list[str]) -> tuple[Path, Path]:
        ann_dir = root / "Annotations" / "Original_Format"
        img_dir = root / "images"
        ann_dir.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)

        # Aggregate COCO file must be ignored by pair discovery.
        coco_path = root / "Annotations" / "coco_annotations.json"
        coco_path.write_text(
            json.dumps({"images": [], "categories": [], "annotations": []}), encoding="utf-8"
        )

        for idx, stem in enumerate(names):
            payload = _sample_original_format()
            payload["NUMBER"] = {"text": f"Invoice # INV-{idx:03d}"}
            (ann_dir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")
            _make_pattern_image(100 + idx * 53).save(img_dir / f"{stem}.png", format="PNG")

        return root, root / "fatura2_canonical.jsonl"

    def test_convert_with_limit_and_schema_validation(self, tmp_path: Path) -> None:
        names = ["template1_Instance0", "template2_Instance0", "template3_Instance0"]
        input_dir, output_path = self._build_zenodo_fixture(tmp_path / "fatura2", names)

        pairs = find_fatura_pairs(input_dir)
        assert len(pairs) == 3

        records = main(
            [
                "--input-dir",
                str(input_dir),
                "--output-path",
                str(output_path),
                "--limit",
                "2",
            ]
        )

        assert len(records) == 2
        loaded = read_jsonl(output_path)
        assert len(loaded) == 2
        expected_keys = {"id", "source", "template_id", "split", "image_path", "target_json"}
        for rec in loaded:
            assert set(rec.keys()) == expected_keys
            assert rec["source"] == "fatura2"
            assert rec["split"] == "unassigned"
            assert Path(rec["image_path"]).is_file()
            InvoiceExtraction.model_validate(rec["target_json"])

    def test_converted_records_integrate_with_dedup_and_split(self, tmp_path: Path) -> None:
        names = ["template1_Instance0", "template2_Instance0", "template3_Instance0"]
        input_dir, output_path = self._build_zenodo_fixture(tmp_path / "fatura2", names)

        records = convert_fatura_dataset(input_dir, output_path)
        splits = dedup_and_split_records(records, seed=42)

        assert len(splits["train"]) == 1
        assert len(splits["val"]) == 1
        assert len(splits["test_unseen"]) == 1

    def test_error_handling_for_missing_dir_missing_image_and_bad_limit(
        self, tmp_path: Path
    ) -> None:
        missing_dir = tmp_path / "nonexistent"
        with pytest.raises(FileNotFoundError):
            find_fatura_pairs(missing_dir)

        input_dir, output_path = self._build_zenodo_fixture(
            tmp_path / "broken", ["template1_Instance0"]
        )
        (input_dir / "images" / "template1_Instance0.png").unlink()
        with pytest.raises(FileNotFoundError, match="template1_Instance0"):
            find_fatura_pairs(input_dir)

        with pytest.raises(ValueError, match="limit"):
            convert_fatura_dataset(input_dir, output_path, limit=0)

    def test_filter_clean_and_min_template_samples(self, tmp_path: Path) -> None:
        root = tmp_path / "fatura2_filter"
        ann_dir = root / "Annotations" / "Original_Format"
        img_dir = root / "images"
        ann_dir.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)

        clean_payload = _sample_original_format()
        broken_payload = {
            "TOTAL": {"text": "TOTAL : 100.00 USD"},
            "TABLE": [[{"bbox": [[0, 0], [10, 10]]}]],
            "OTHER": {"text": "Garbage OCR text without rows"},
        }
        items = [
            ("Template1_Instance0", clean_payload),
            ("Template1_Instance1", clean_payload),
            ("Template1_Instance2", broken_payload),
            ("Template2_Instance0", clean_payload),
            ("Template3_Instance0", broken_payload),
        ]
        for idx, (stem, payload) in enumerate(items):
            (ann_dir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")
            _make_pattern_image(300 + idx * 41).save(img_dir / f"{stem}.png", format="PNG")

        out_path = tmp_path / "clean.jsonl"
        records = convert_fatura_dataset(
            root,
            out_path,
            filter_clean=True,
            min_template_samples=2,
        )
        assert [rec["id"] for rec in records] == [
            "fatura2_Template1_Instance0",
            "fatura2_Template1_Instance1",
        ]
        assert len(read_jsonl(out_path)) == 2
