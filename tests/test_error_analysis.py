"""Unit tests for automated error taxonomy, paired audit, and multi-page stress helper."""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.data.preprocess import rasterize_document
from src.eval.error_analysis import (
    ERROR_BUCKETS,
    analyze_run_split,
    anonymize_extraction,
    classify_sample_errors,
    compare_paired_runs,
    extract_case_study_candidates,
)
from src.eval.metrics import evaluate_predictions
from src.schemas.invoice import InvoiceExtraction, LineItem
from src.validation.page_merger import merge_and_reconcile


def _base_gt() -> InvoiceExtraction:
    return InvoiceExtraction(
        vendor_name="Acme Supplies Ltd",
        vendor_tax_id="US-12-3456789",
        invoice_number="INV-100",
        invoice_date="2026-01-15",
        due_date="2026-02-15",
        currency="USD",
        subtotal=Decimal("100.00"),
        discount_amount=None,
        shipping_amount=None,
        tax_amount=Decimal("10.00"),
        total_amount=Decimal("110.00"),
        line_items=[
            LineItem(
                description="Widget Alpha",
                quantity=Decimal("2"),
                unit_price=Decimal("50.00"),
                tax_rate=None,
                amount=Decimal("100.00"),
            )
        ],
    )


def _to_json(extraction: InvoiceExtraction) -> str:
    return json.dumps(extraction.model_dump(mode="json"))


class TestSixAutomatedBuckets:
    def test_clean_prediction_triggers_zero_buckets_and_is_tn(self) -> None:
        gt = _base_gt()
        rec = classify_sample_errors("clean_1", _to_json(gt), gt, source="docile")

        assert rec.buckets == ()
        assert not rec.has_gt_error
        assert rec.confusion_outcome == "TN"
        assert rec.fp_fn_root_cause is None
        assert rec.header_f1 == pytest.approx(1.0)
        assert rec.line_item_f1 == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "raw_bad",
        [
            "{not valid json",
            '{"vendor_name":"X","total_amount":"NOT_A_NUM","line_items":[]}',
        ],
    )
    def test_json_malformed_bucket_catches_syntax_and_schema_errors(self, raw_bad: str) -> None:
        gt = _base_gt()
        rec = classify_sample_errors("bad_1", raw_bad, gt, source="docile")

        assert rec.buckets == ("json_malformed",)
        assert rec.has_gt_error
        assert rec.confusion_outcome == "TP"
        assert not rec.repaired_valid

    def test_date_or_currency_format_drift_bucket(self) -> None:
        gt = _base_gt()
        pred = gt.model_copy(update={"invoice_date": "2026-01-16", "currency": "EUR"})
        rec = classify_sample_errors("dt_1", _to_json(pred), gt, source="docile")

        assert "date_or_currency_format_drift" in rec.buckets
        assert "header_field_drift" not in rec.buckets
        assert rec.confusion_outcome == "FN"
        assert rec.fp_fn_root_cause == "semantic_header_only_error"

    def test_header_field_drift_bucket(self) -> None:
        gt = _base_gt()
        pred = gt.model_copy(update={"vendor_name": "Wrong Vendor Co", "vendor_tax_id": None})
        rec = classify_sample_errors("hdr_1", _to_json(pred), gt, source="docile")

        assert "header_field_drift" in rec.buckets
        assert "date_or_currency_format_drift" not in rec.buckets
        assert rec.confusion_outcome == "FN"
        assert rec.fp_fn_root_cause == "semantic_header_only_error"

    def test_line_item_omission_or_hallucination_bucket(self) -> None:
        gt = _base_gt()
        pred = gt.model_copy(
            update={
                "line_items": [
                    *gt.line_items,
                    LineItem(
                        description="Hallucinated Fee",
                        quantity=Decimal("1"),
                        unit_price=Decimal("25.00"),
                        amount=Decimal("25.00"),
                    ),
                ]
            }
        )
        rec = classify_sample_errors("li_extra", _to_json(pred), gt, source="docile")

        assert "line_item_omission_or_hallucination" in rec.buckets
        assert rec.has_gt_error
        assert rec.confusion_outcome == "TP"

    def test_line_item_math_or_column_shift_bucket(self) -> None:
        gt = _base_gt()
        pred = gt.model_copy(
            update={
                "line_items": [
                    LineItem(
                        description="Widget Alpha",
                        quantity=Decimal("5"),
                        unit_price=Decimal("50.00"),
                        tax_rate=None,
                        amount=Decimal("100.00"),
                    )
                ]
            }
        )
        rec = classify_sample_errors("li_math", _to_json(pred), gt, source="docile")

        assert "line_item_math_or_column_shift" in rec.buckets
        assert rec.confusion_outcome == "TP"

    def test_tax_inclusive_or_discount_ambiguity_bucket(self) -> None:
        gt = _base_gt()
        pred = gt.model_copy(
            update={
                "subtotal": Decimal("110.00"),
                "tax_amount": Decimal("0.00"),
                "line_items": [
                    LineItem(
                        description="Widget Alpha",
                        quantity=Decimal("2"),
                        unit_price=Decimal("55.00"),
                        tax_rate=None,
                        amount=Decimal("110.00"),
                    )
                ],
            }
        )
        rec = classify_sample_errors("tax_inc", _to_json(pred), gt, source="docile")

        assert "tax_inclusive_or_discount_ambiguity" in rec.buckets


class TestSplitAggregationAndConfusionRootCauses:
    def test_per_field_f1_matches_metrics_evaluate_predictions(self) -> None:
        gt1 = _base_gt()
        gt2 = _base_gt().model_copy(
            update={
                "vendor_name": "Beta Corp",
                "invoice_number": "INV-200",
                "subtotal": None,
                "tax_amount": None,
                "total_amount": Decimal("100.00"),
            }
        )
        pred1 = _to_json(gt1)
        pred2 = _to_json(gt2.model_copy(update={"vendor_name": "Wrong Beta"}))

        records = [
            {
                "id": "r1",
                "source": "docile",
                "template_id": "c1",
                "target_json": gt1.model_dump(mode="json"),
            },
            {
                "id": "r2",
                "source": "docile",
                "template_id": "c2",
                "target_json": gt2.model_dump(mode="json"),
            },
        ]
        cache = {"r1": {"id": "r1", "raw_text": pred1}, "r2": {"id": "r2", "raw_text": pred2}}

        analysis = analyze_run_split(records, cache, split="test_unseen_real")
        ref = evaluate_predictions([pred1, pred2], [gt1, gt2])

        assert analysis.n == 2
        assert analysis.header_f1 == pytest.approx(ref.header.f1)
        assert analysis.line_item_f1 == pytest.approx(ref.line_items.f1)
        for field_name, score in ref.header.per_field.items():
            assert analysis.per_field_f1[field_name] == pytest.approx(score.f1)
        assert analysis.confusion == {"tp": 0, "fp": 0, "fn": 1, "tn": 1}

    def test_fp_and_fn_root_cause_classification(self) -> None:
        gt_fatura = _base_gt().model_copy(update={"total_amount": Decimal("115.00")})
        fp_rec = classify_sample_errors("f1", _to_json(gt_fatura), gt_fatura, source="fatura2")
        assert fp_rec.confusion_outcome == "FP"
        assert fp_rec.fp_fn_root_cause == "fatura2_upstream_total_bug"

        gt_null_sub = _base_gt().model_copy(
            update={
                "subtotal": None,
                "tax_amount": None,
                "total_amount": Decimal("100.00"),
                "line_items": [LineItem(description="Item A", amount=None)],
            }
        )
        pred_wrong_total = gt_null_sub.model_copy(update={"total_amount": Decimal("99.00")})
        fn_skip = classify_sample_errors(
            "d1", _to_json(pred_wrong_total), gt_null_sub, source="docile"
        )
        assert fn_skip.confusion_outcome == "FN"
        assert fn_skip.fp_fn_root_cause == "skipped_null_subtotal_or_line_fields"

        gt_offset_check = _base_gt().model_copy(
            update={"line_items": [LineItem(description="Widget Alpha", amount=Decimal("90.00"))]}
        )
        pred_offset = _base_gt().model_copy(
            update={
                "subtotal": Decimal("90.00"),
                "tax_amount": Decimal("20.00"),
                "line_items": [LineItem(description="Widget Alpha", amount=Decimal("90.00"))],
            }
        )
        fn_offset = classify_sample_errors(
            "d2", _to_json(pred_offset), gt_offset_check, source="docile"
        )
        assert fn_offset.confusion_outcome == "FN"
        assert fn_offset.fp_fn_root_cause == "offsetting_math_error"


class TestPairedAuditAnonymizationAndMultipage:
    def test_compare_paired_runs_counts_fixes_and_regressions(self) -> None:
        gt = _base_gt()
        records = [
            {
                "id": rid,
                "source": "docile",
                "template_id": "c1",
                "target_json": gt.model_dump(mode="json"),
            }
            for rid in ("s_fix", "s_reg", "s_clean", "s_same_err")
        ]
        bad_vendor = _to_json(gt.model_copy(update={"vendor_name": "Wrong Co"}))
        clean = _to_json(gt)
        zs_cache: dict[str, dict[str, Any]] = {
            "s_fix": {"id": "s_fix", "raw_text": bad_vendor},
            "s_reg": {"id": "s_reg", "raw_text": clean},
            "s_clean": {"id": "s_clean", "raw_text": clean},
            "s_same_err": {"id": "s_same_err", "raw_text": bad_vendor},
        }
        ft_cache: dict[str, dict[str, Any]] = {
            "s_fix": {"id": "s_fix", "raw_text": clean},
            "s_reg": {"id": "s_reg", "raw_text": bad_vendor},
            "s_clean": {"id": "s_clean", "raw_text": clean},
            "s_same_err": {"id": "s_same_err", "raw_text": bad_vendor},
        }

        zs = analyze_run_split(records, zs_cache, split="test_unseen_real")
        ft = analyze_run_split(records, ft_cache, split="test_unseen_real")
        paired = compare_paired_runs(zs, ft)

        assert paired.total_paired == 4
        assert paired.fixed_full == 1
        assert paired.regressed == 1
        assert paired.unchanged_clean == 1
        assert paired.unchanged_error == 1
        assert paired.per_field_delta["vendor_name"] == {"fixed": 1, "regressed": 1}
        assert "s_fix" in paired.top_fixed_ids
        assert "s_reg" in paired.top_regressed_ids

        anon = anonymize_extraction(gt, label="GT")
        assert anon is not None
        assert anon["vendor_name"] == "[VENDOR_GT]"
        assert anon["vendor_tax_id"] == "[TAX_ID_REDACTED]"
        assert anon["invoice_number"] == "[INV_REDACTED]"

        candidates = extract_case_study_candidates(
            {"s_fix": gt, "s_reg": gt, "s_clean": gt, "s_same_err": gt},
            zs,
            ft,
            max_per_bucket=2,
            anonymize=True,
        )
        assert candidates
        serialized = str(candidates)
        assert "Acme Supplies Ltd" not in serialized
        assert "US-12-3456789" not in serialized
        assert "INV-100" not in serialized
        assert len(ERROR_BUCKETS) == 6

    def test_synthetic_two_page_pdf_boundary_drop_triggers_needs_review(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "two_page.pdf"
        doc = pymupdf.open()
        for page_num in (1, 2):
            page = doc.new_page(width=200, height=200)
            page.insert_text((20, 40), f"Invoice Page {page_num}")
        doc.save(pdf_path)
        doc.close()

        pages = rasterize_document(pdf_path)
        assert len(pages) == 2

        p1 = InvoiceExtraction(
            vendor_name="Synthetic Vendor",
            invoice_number="INV-MP-1",
            currency="USD",
            line_items=[
                LineItem(
                    description="Row Page 1",
                    quantity=Decimal("1"),
                    unit_price=Decimal("40.00"),
                    amount=Decimal("40.00"),
                )
            ],
        )
        p2 = InvoiceExtraction(
            subtotal=Decimal("100.00"),
            tax_amount=Decimal("10.00"),
            total_amount=Decimal("110.00"),
            line_items=[
                LineItem(
                    description="Row Page 2",
                    quantity=Decimal("2"),
                    unit_price=Decimal("30.00"),
                    amount=Decimal("60.00"),
                )
            ],
        )

        _, clean_recon = merge_and_reconcile([p1, p2])
        assert clean_recon.is_valid
        assert not clean_recon.needs_review

        p2_dropped = p2.model_copy(update={"line_items": []})
        _, drop_recon = merge_and_reconcile([p1, p2_dropped])
        assert drop_recon.needs_review
