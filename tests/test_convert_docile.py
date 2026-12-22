"""Unit tests for the DocILE single-page B2B invoice converter."""

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from src.data.convert_docile import (
    assign_docile_cluster_splits,
    convert_docile_dataset,
    is_eligible_docile_document,
    main,
    parse_docile_annotation,
)
from src.data.dedup_and_split import dedup_and_split_records, read_jsonl
from src.schemas.invoice import InvoiceExtraction


def _create_pdf(path: Path, *, page_count: int = 1, text_prefix: str = "Invoice") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for page_idx in range(page_count):
        page = doc.new_page(width=400, height=500)
        page.insert_text((36, 60), f"{text_prefix} page {page_idx + 1}", fontsize=14)
        # Draw a deterministic unique rectangle pattern so phash values differ across docs.
        rng = np.random.default_rng(abs(hash((text_prefix, page_idx))) % (2**31))
        for _r_idx in range(6):
            x0 = int(rng.integers(20, 200))
            y0 = int(rng.integers(100, 380))
            x1 = x0 + int(rng.integers(40, 160))
            y1 = y0 + int(rng.integers(12, 50))
            color = tuple(float(c) for c in rng.random(3))
            page.draw_rect(pymupdf.Rect(x0, y0, x1, y1), fill=color, color=color)
    doc.save(path)
    doc.close()
    return path


def _sample_docile_annotation(
    *,
    doc_type: str = "tax_invoice",
    page_count: int = 1,
    cluster_id: int = 101,
    currency: str = "usd",
    with_net_and_tax: bool = False,
) -> dict[str, object]:
    fields: list[dict[str, object]] = [
        {
            "fieldtype": "vendor_name",
            "text": "Footer Co Short",
            "bbox": [10, 820, 200, 850],
            "page": 0,
        },
        {
            "fieldtype": "vendor_name",
            "text": "Acme Industrial Supply Inc.",
            "bbox": [10, 40, 300, 70],
            "page": 0,
        },
        {"fieldtype": "vendor_tax_id", "text": "12-3456789", "bbox": [10, 80, 150, 100], "page": 0},
        {"fieldtype": "document_id", "text": "INV-2024-001", "bbox": [300, 50, 450, 70], "page": 0},
        {"fieldtype": "document_id", "text": "REF-OLD", "bbox": [300, 750, 450, 770], "page": 0},
        {"fieldtype": "date_issue", "text": "03/15/2024", "bbox": [300, 90, 420, 110], "page": 0},
        {"fieldtype": "date_due", "text": "04/15/2024", "bbox": [300, 115, 420, 135], "page": 0},
        {
            "fieldtype": "amount_total_gross",
            "text": "$ 250.00",
            "bbox": [400, 620, 500, 640],
            "page": 0,
        },
        {
            "fieldtype": "amount_total_gross",
            "text": "250.00",
            "bbox": [400, 700, 500, 720],
            "page": 0,
        },
    ]
    if with_net_and_tax:
        fields.extend(
            [
                {
                    "fieldtype": "amount_total_net",
                    "text": "200.00",
                    "bbox": [400, 560, 500, 580],
                    "page": 0,
                },
                {
                    "fieldtype": "amount_total_tax",
                    "text": "50.00",
                    "bbox": [400, 590, 500, 610],
                    "page": 0,
                },
            ]
        )

    line_items: list[dict[str, object]] = [
        {
            "line_item_id": 2,
            "fieldtype": "line_item_description",
            "text": "Widget B",
            "bbox": [20, 300, 200, 320],
            "page": 0,
        },
        {
            "line_item_id": 2,
            "fieldtype": "line_item_quantity",
            "text": "1",
            "bbox": [250, 300, 280, 320],
            "page": 0,
        },
        {
            "line_item_id": 2,
            "fieldtype": "line_item_unit_price_gross",
            "text": "INCLUDED",
            "bbox": [300, 300, 360, 320],
            "page": 0,
        },
        {
            "line_item_id": 2,
            "fieldtype": "line_item_amount_gross",
            "text": "$50.00",
            "bbox": [400, 300, 480, 320],
            "page": 0,
        },
        {
            "line_item_id": 1,
            "fieldtype": "line_item_description",
            "text": "Heavy Duty",
            "bbox": [20, 220, 120, 240],
            "page": 0,
        },
        {
            "line_item_id": 1,
            "fieldtype": "line_item_description",
            "text": "Widget A",
            "bbox": [130, 220, 200, 240],
            "page": 0,
        },
        {
            "line_item_id": 1,
            "fieldtype": "line_item_quantity",
            "text": "2",
            "bbox": [250, 220, 280, 240],
            "page": 0,
        },
        {
            "line_item_id": 1,
            "fieldtype": "line_item_unit_price_gross",
            "text": "100.00",
            "bbox": [300, 220, 360, 240],
            "page": 0,
        },
        {
            "line_item_id": 1,
            "fieldtype": "line_item_amount_gross",
            "text": "200.00",
            "bbox": [400, 220, 480, 240],
            "page": 0,
        },
        # Row missing description -> must be dropped.
        {
            "line_item_id": 3,
            "fieldtype": "line_item_amount_gross",
            "text": "10.00",
            "bbox": [400, 350, 480, 370],
            "page": 0,
        },
        # Row missing amount -> must be dropped.
        {
            "line_item_id": 4,
            "fieldtype": "line_item_description",
            "text": "Note row",
            "bbox": [20, 380, 200, 400],
            "page": 0,
        },
    ]
    if with_net_and_tax:
        line_items.extend(
            [
                {
                    "line_item_id": 1,
                    "fieldtype": "line_item_unit_price_net",
                    "text": "80.00",
                    "bbox": [300, 220, 360, 240],
                    "page": 0,
                },
                {
                    "line_item_id": 1,
                    "fieldtype": "line_item_amount_net",
                    "text": "160.00",
                    "bbox": [400, 220, 480, 240],
                    "page": 0,
                },
                {
                    "line_item_id": 2,
                    "fieldtype": "line_item_unit_price_net",
                    "text": "40.00",
                    "bbox": [300, 300, 360, 320],
                    "page": 0,
                },
                {
                    "line_item_id": 2,
                    "fieldtype": "line_item_amount_net",
                    "text": "40.00",
                    "bbox": [400, 300, 480, 320],
                    "page": 0,
                },
            ]
        )

    return {
        "metadata": {
            "cluster_id": cluster_id,
            "currency": currency,
            "document_type": doc_type,
            "language": "eng",
            "page_count": page_count,
            "source": "ucsf",
        },
        "field_extractions": fields,
        "line_item_extractions": line_items,
    }


class TestParseDocileAnnotation:
    def test_maps_fields_multi_occurrence_and_orders_line_items(self) -> None:
        raw = _sample_docile_annotation()
        ext = parse_docile_annotation(raw)

        # Header fields pick topmost occurrence (min y0).
        assert ext.vendor_name == "Acme Industrial Supply Inc."
        assert ext.vendor_tax_id == "12-3456789"
        assert ext.invoice_number == "INV-2024-001"
        assert ext.invoice_date == "2024-03-15"
        assert ext.due_date == "2024-04-15"
        assert ext.currency == "USD"
        assert ext.total_amount == Decimal("250.00")

        # Valid rows sorted by (min_y0, line_item_id); incomplete rows dropped.
        assert len(ext.line_items) == 2
        assert ext.line_items[0].description == "Heavy Duty Widget A"
        assert ext.line_items[0].quantity == Decimal("2")
        assert ext.line_items[0].unit_price == Decimal("100.00")
        assert ext.line_items[0].amount == Decimal("200.00")
        assert ext.line_items[1].description == "Widget B"
        assert ext.line_items[1].unit_price is None  # "INCLUDED" tolerated as None
        assert ext.line_items[1].amount == Decimal("50.00")

    def test_prefers_net_amounts_when_net_and_tax_present(self) -> None:
        ext = parse_docile_annotation(_sample_docile_annotation(with_net_and_tax=True))
        assert ext.subtotal == Decimal("200.00")
        assert ext.tax_amount == Decimal("50.00")
        assert ext.total_amount == Decimal("250.00")
        assert ext.line_items[0].unit_price == Decimal("80.00")
        assert ext.line_items[0].amount == Decimal("160.00")
        assert ext.line_items[1].amount == Decimal("40.00")

    def test_total_distinct_values_pick_bottom_most_and_tax_detail_fallback(self) -> None:
        raw = {
            "metadata": {
                "cluster_id": 1,
                "currency": "other",
                "document_type": "tax_invoice",
                "page_count": 1,
            },
            "field_extractions": [
                {
                    "fieldtype": "currency_code_amount_due",
                    "text": "EUR",
                    "bbox": [10, 10, 50, 20],
                    "page": 0,
                },
                {
                    "fieldtype": "amount_total_gross",
                    "text": "100.00",
                    "bbox": [300, 500, 400, 520],
                    "page": 0,
                },
                {
                    "fieldtype": "amount_total_gross",
                    "text": "120.00",
                    "bbox": [300, 750, 400, 770],
                    "page": 0,
                },
                {
                    "fieldtype": "tax_detail_tax",
                    "text": "12.00",
                    "bbox": [300, 620, 400, 640],
                    "page": 0,
                },
                {
                    "fieldtype": "tax_detail_tax",
                    "text": "8.00",
                    "bbox": [300, 650, 400, 670],
                    "page": 0,
                },
            ],
            "line_item_extractions": [],
        }
        ext = parse_docile_annotation(raw)
        assert ext.currency == "EUR"
        assert ext.total_amount == Decimal("120.00")
        assert ext.tax_amount == Decimal("20.00")

    def test_currency_symbol_fallback_when_metadata_is_other(self) -> None:
        raw = {
            "metadata": {
                "cluster_id": 2,
                "currency": "other",
                "document_type": "tax_invoice",
                "page_count": 1,
            },
            "field_extractions": [
                {
                    "fieldtype": "amount_due",
                    "text": "£99.50",
                    "bbox": [300, 700, 400, 720],
                    "page": 0,
                },
            ],
            "line_item_extractions": [],
        }
        ext = parse_docile_annotation(raw)
        assert ext.currency == "GBP"
        assert ext.total_amount == Decimal("99.50")

        raw_unknown = {
            "metadata": {
                "cluster_id": 3,
                "currency": "other",
                "document_type": "tax_invoice",
                "page_count": 1,
            },
            "field_extractions": [
                {
                    "fieldtype": "amount_due",
                    "text": "99.50",
                    "bbox": [300, 700, 400, 720],
                    "page": 0,
                },
            ],
            "line_item_extractions": [],
        }
        assert parse_docile_annotation(raw_unknown).currency is None


class TestEligibilityAndSplitting:
    def test_is_eligible_docile_document_filters_scope(self) -> None:
        ok_raw = _sample_docile_annotation(doc_type="tax_invoice", page_count=1)
        assert is_eligible_docile_document(ok_raw, parse_docile_annotation(ok_raw)) is True

        receipt_raw = _sample_docile_annotation(doc_type="receipt", page_count=1)
        assert (
            is_eligible_docile_document(receipt_raw, parse_docile_annotation(receipt_raw)) is True
        )

        multi_raw = _sample_docile_annotation(doc_type="tax_invoice", page_count=2)
        assert is_eligible_docile_document(multi_raw, parse_docile_annotation(multi_raw)) is False

        order_raw = _sample_docile_annotation(doc_type="order", page_count=1)
        assert is_eligible_docile_document(order_raw, parse_docile_annotation(order_raw)) is False

        no_total_raw = _sample_docile_annotation(doc_type="tax_invoice", page_count=1)
        no_total_raw["field_extractions"] = []
        assert (
            is_eligible_docile_document(no_total_raw, parse_docile_annotation(no_total_raw))
            is False
        )

        no_li_raw = _sample_docile_annotation(doc_type="tax_invoice", page_count=1)
        no_li_raw["line_item_extractions"] = []
        assert is_eligible_docile_document(no_li_raw, parse_docile_annotation(no_li_raw)) is False

    def test_assign_docile_cluster_splits_is_deterministic_and_cluster_disjoint(self) -> None:
        records = [
            {
                "id": f"doc_{c}_{i}",
                "cluster_id": f"docile_c{c}",
                "template_id": f"docile_c{c}",
                "split": "unassigned",
            }
            for c in range(12)
            for i in range(2)
        ]
        s1 = assign_docile_cluster_splits(
            records, seed=42, max_test_samples=4, val_samples=4, mode="cluster_resplit"
        )
        s2 = assign_docile_cluster_splits(
            list(reversed(records)),
            seed=42,
            max_test_samples=4,
            val_samples=4,
            mode="cluster_resplit",
        )
        s3 = assign_docile_cluster_splits(
            records, seed=99, max_test_samples=4, val_samples=4, mode="cluster_resplit"
        )

        assert {r["id"]: r["split"] for r in s1} == {r["id"]: r["split"] for r in s2}
        assert {r["cluster_id"] for r in s1 if r["split"] == "test_unseen_real"} != {
            r["cluster_id"] for r in s3 if r["split"] == "test_unseen_real"
        }

        by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test_unseen_real": set()}
        for rec in s1:
            by_split[rec["split"]].add(rec["cluster_id"])

        assert len(by_split["test_unseen_real"]) == 2
        assert len(by_split["val"]) == 2
        assert len(by_split["train"]) == 8
        assert by_split["train"].isdisjoint(by_split["val"])
        assert by_split["train"].isdisjoint(by_split["test_unseen_real"])
        assert by_split["val"].isdisjoint(by_split["test_unseen_real"])

        test_only = assign_docile_cluster_splits(
            records, seed=42, max_test_samples=4, mode="test_only"
        )
        assert len(test_only) == 4
        assert all(r["split"] == "test_unseen_real" for r in test_only)


class TestConvertDocileDatasetAndCLI:
    def _build_fixture(self, root: Path) -> Path:
        ann_dir = root / "annotations"
        pdf_dir = root / "pdfs"
        ann_dir.mkdir(parents=True, exist_ok=True)
        pdf_dir.mkdir(parents=True, exist_ok=True)

        docs = [
            ("doc_01", 10, "tax_invoice", 1),
            ("doc_02", 10, "tax_invoice", 1),
            ("doc_03", 20, "tax_invoice", 1),
            ("doc_04", 30, "tax_invoice", 1),
            ("doc_05", 40, "order", 1),  # filtered out
            ("doc_06", 50, "tax_invoice", 2),  # filtered out (multi-page)
        ]
        all_ids: list[str] = []
        val_ids: list[str] = []
        for did, cid, dtype, pages in docs:
            all_ids.append(did)
            if cid >= 30:
                val_ids.append(did)
            payload = _sample_docile_annotation(doc_type=dtype, page_count=pages, cluster_id=cid)
            (ann_dir / f"{did}.json").write_text(json.dumps(payload), encoding="utf-8")
            _create_pdf(pdf_dir / f"{did}.pdf", page_count=pages, text_prefix=f"DOC-{did}")

        (root / "trainval.json").write_text(json.dumps(all_ids), encoding="utf-8")
        (root / "val.json").write_text(json.dumps(val_ids), encoding="utf-8")
        return root

    def test_convert_cli_rasterizes_and_integrates_with_leakage_guard(self, tmp_path: Path) -> None:
        raw_dir = self._build_fixture(tmp_path / "docile")
        out_jsonl = tmp_path / "processed" / "docile_canonical.jsonl"
        images_dir = tmp_path / "processed" / "docile_images"

        records = main(
            [
                "--input-dir",
                str(raw_dir),
                "--output-path",
                str(out_jsonl),
                "--images-dir",
                str(images_dir),
                "--source-split",
                "trainval",
                "--mode",
                "cluster_resplit",
                "--max-test-samples",
                "1",
                "--val-samples",
                "1",
                "--seed",
                "42",
            ]
        )

        # doc_05 (order) and doc_06 (2 pages) excluded; 4 docs across 3 clusters remain.
        assert len(records) == 4
        loaded = read_jsonl(out_jsonl)
        assert len(loaded) == 4
        expected_keys = {
            "id",
            "source",
            "template_id",
            "cluster_id",
            "split",
            "image_path",
            "target_json",
        }
        for rec in loaded:
            assert set(rec.keys()) == expected_keys
            assert rec["source"] == "docile"
            assert rec["cluster_id"].startswith("docile_c")
            assert rec["template_id"] == rec["cluster_id"]
            assert Path(rec["image_path"]).is_file()
            InvoiceExtraction.model_validate(rec["target_json"])

        # Re-running skips re-rasterizing existing PNGs.
        first_mtime = Path(loaded[0]["image_path"]).stat().st_mtime_ns
        convert_docile_dataset(
            raw_dir,
            out_jsonl,
            images_dir=images_dir,
            source_split="trainval",
            mode="cluster_resplit",
            max_test_samples=1,
            val_samples=1,
            seed=42,
        )
        assert Path(loaded[0]["image_path"]).stat().st_mtime_ns == first_mtime

        # Leakage guard passes with minimal synthetic FATURA2 records.
        fatura_records = []
        for idx in range(3):
            p = _create_pdf(tmp_path / "f" / f"f{idx}.pdf", page_count=1, text_prefix=f"FAT-{idx}")
            from src.data.preprocess import rasterize_document

            img_path = tmp_path / "f" / f"f{idx}.png"
            rasterize_document(p, dpi=100, max_pages=1)[0].save(img_path, format="PNG")
            fatura_records.append(
                {
                    "id": f"fatura2_tpl_{idx:02d}_0",
                    "source": "fatura2",
                    "template_id": f"template_{idx:02d}",
                    "split": "unassigned",
                    "image_path": str(img_path),
                    "target_json": {},
                }
            )
        splits = dedup_and_split_records(fatura_records, docile_records=loaded, seed=42)
        assert len(splits["test_unseen_real"]) >= 1

    def test_missing_input_dir_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            convert_docile_dataset(
                tmp_path / "missing",
                tmp_path / "out.jsonl",
                images_dir=tmp_path / "imgs",
            )
