"""Unit tests for the InvoiceVLM-IDP evaluation metrics suite (TDD)."""

import json
from decimal import Decimal

import pytest

from src.eval.metrics import (
    HEADER_FIELDS,
    compute_anls,
    compute_header_metrics,
    compute_latency_summary,
    compute_line_item_metrics,
    error_catch_metrics,
    evaluate_predictions,
    has_ground_truth_error,
    parse_and_repair_json,
)
from src.schemas.invoice import InvoiceExtraction, LineItem


def _sample_invoice(**overrides: object) -> InvoiceExtraction:
    payload: dict[str, object] = {
        "vendor_name": "Acme Corp",
        "vendor_tax_id": "TAX-12345",
        "invoice_number": "INV-2026-001",
        "invoice_date": "2026-01-15",
        "due_date": "2026-02-15",
        "currency": "USD",
        "subtotal": Decimal("100.00"),
        "discount_amount": Decimal("10.00"),
        "shipping_amount": Decimal("5.00"),
        "tax_amount": Decimal("9.50"),
        "total_amount": Decimal("104.50"),
        "line_items": [
            LineItem(
                description="Widget A",
                quantity=Decimal("2"),
                unit_price=Decimal("25.00"),
                amount=Decimal("50.00"),
            ),
            LineItem(
                description="Service B",
                quantity=Decimal("1"),
                unit_price=Decimal("50.00"),
                amount=Decimal("50.00"),
            ),
        ],
    }
    payload.update(overrides)
    return InvoiceExtraction(**payload)


class TestParseAndRepairJson:
    def test_valid_raw_json_passes_without_repair(self) -> None:
        raw = json.dumps(_sample_invoice().model_dump(mode="json"))
        result = parse_and_repair_json(raw)

        assert result.raw_valid is True
        assert result.repaired_valid is True
        assert result.was_repaired is False
        assert result.extraction is not None
        assert result.extraction.total_amount == Decimal("104.50")
        assert result.error is None

    def test_markdown_fenced_json_with_prose_is_repaired(self) -> None:
        payload = json.dumps(_sample_invoice().model_dump(mode="json"))
        raw = f"Here is the extracted invoice:\n```json\n{payload}\n```\nHope this helps."
        result = parse_and_repair_json(raw)

        assert result.raw_valid is False
        assert result.repaired_valid is True
        assert result.was_repaired is True
        assert result.extraction is not None
        assert result.extraction.invoice_number == "INV-2026-001"
        assert result.error is None

    def test_trailing_commas_are_repaired(self) -> None:
        raw = (
            '{"vendor_name": "Acme Corp", "total_amount": "100.00", '
            '"line_items": [{"description": "Item 1", "amount": "100.00",},],}'
        )
        result = parse_and_repair_json(raw)

        assert result.raw_valid is False
        assert result.repaired_valid is True
        assert result.was_repaired is True
        assert result.extraction is not None
        assert result.extraction.vendor_name == "Acme Corp"
        assert len(result.extraction.line_items) == 1

    def test_embedded_json_object_with_braces_in_strings_is_repaired(self) -> None:
        raw = (
            'Result: {"vendor_name": "A {B} Corp", "total_amount": "50.00", "line_items": []} done.'
        )
        result = parse_and_repair_json(raw)

        assert result.raw_valid is False
        assert result.repaired_valid is True
        assert result.was_repaired is True
        assert result.extraction is not None
        assert result.extraction.vendor_name == "A {B} Corp"

    @pytest.mark.parametrize(
        "raw",
        [
            "[]",
            '{"discount_amount": "abc"}',
            "not json at all",
            "",
        ],
    )
    def test_invalid_payloads_fail_both_raw_and_repair(self, raw: str) -> None:
        result = parse_and_repair_json(raw)

        assert result.raw_valid is False
        assert result.repaired_valid is False
        assert result.was_repaired is False
        assert result.extraction is None
        assert result.error is not None
        assert len(result.error) > 0


class TestComputeAnls:
    def test_exact_and_whitespace_case_insensitive_match(self) -> None:
        assert compute_anls("Acme Corp", "Acme Corp") == pytest.approx(1.0)
        assert compute_anls("  acme   CORP  ", "Acme Corp") == pytest.approx(1.0)

    def test_small_typo_returns_similarity_score(self) -> None:
        assert compute_anls("Acme Corp", "Acme Coorp") == pytest.approx(0.9)

    def test_below_threshold_returns_zero(self) -> None:
        assert compute_anls("Alpha", "Zebra") == pytest.approx(0.0)

    def test_none_and_blank_handling(self) -> None:
        assert compute_anls(None, None) == pytest.approx(1.0)
        assert compute_anls("   ", None) == pytest.approx(1.0)
        assert compute_anls(None, "Acme") == pytest.approx(0.0)
        assert compute_anls("Acme", None) == pytest.approx(0.0)


class TestComputeHeaderMetrics:
    def test_exact_match_including_decimal_scale(self) -> None:
        gt = _sample_invoice(subtotal=Decimal("100.00"), total_amount=Decimal("104.50"))
        pred = _sample_invoice(
            vendor_name="  acme corp ",
            currency="usd",
            subtotal=Decimal("100.0"),
            total_amount=Decimal("104.5"),
        )
        metrics = compute_header_metrics(pred, gt)

        assert metrics.tp == 11
        assert metrics.fp == 0
        assert metrics.fn == 0
        assert metrics.precision == pytest.approx(1.0)
        assert metrics.recall == pytest.approx(1.0)
        assert metrics.f1 == pytest.approx(1.0)
        assert metrics.mean_anls == pytest.approx(1.0)
        assert set(metrics.per_field.keys()) == set(HEADER_FIELDS)

    def test_wrong_missing_hallucinated_and_both_none_counts(self) -> None:
        gt = _sample_invoice(
            vendor_name="Acme Corp",
            due_date="2026-02-15",
            shipping_amount=None,
            discount_amount=None,
            tax_amount=None,
        )
        pred = _sample_invoice(
            vendor_name="Beta LLC",  # wrong -> 1 FP + 1 FN
            due_date=None,  # missing -> 1 FN
            shipping_amount=Decimal("5.00"),  # hallucinated -> 1 FP
            discount_amount=None,  # both None -> TN
            tax_amount=None,  # both None -> TN
        )
        # Active GT fields: 11 - 3 = 8; matched = 6 (vendor_name wrong, due_date missing)
        metrics = compute_header_metrics(pred, gt)

        assert metrics.tp == 6
        assert metrics.fp == 2
        assert metrics.fn == 2
        assert metrics.per_field["vendor_name"].fp == 1
        assert metrics.per_field["vendor_name"].fn == 1
        assert metrics.per_field["due_date"].fp == 0
        assert metrics.per_field["due_date"].fn == 1
        assert metrics.per_field["shipping_amount"].fp == 1
        assert metrics.per_field["shipping_amount"].fn == 0
        assert metrics.per_field["discount_amount"].tp == 0
        assert metrics.per_field["discount_amount"].fp == 0
        assert metrics.per_field["discount_amount"].fn == 0

    def test_none_prediction_penalizes_all_non_null_gt_fields(self) -> None:
        gt = _sample_invoice(discount_amount=None, shipping_amount=None)
        metrics = compute_header_metrics(None, gt)

        assert metrics.tp == 0
        assert metrics.fp == 0
        assert metrics.fn == 9
        assert metrics.f1 == pytest.approx(0.0)
        assert metrics.mean_anls == pytest.approx(0.0)


class TestComputeLineItemMetrics:
    def test_exact_match(self) -> None:
        items = _sample_invoice().line_items
        metrics = compute_line_item_metrics(items, items)

        assert metrics.tp == 2
        assert metrics.fp == 0
        assert metrics.fn == 0
        assert metrics.f1 == pytest.approx(1.0)

    def test_row_order_invariance_via_hungarian_matching(self) -> None:
        gt_items = [
            LineItem(
                description="Alpha Plan",
                quantity=Decimal("1"),
                unit_price=Decimal("10.00"),
                amount=Decimal("10.00"),
            ),
            LineItem(
                description="Beta Support",
                quantity=Decimal("2"),
                unit_price=Decimal("20.00"),
                amount=Decimal("40.00"),
            ),
            LineItem(
                description="Gamma Hosting",
                quantity=Decimal("3"),
                unit_price=Decimal("15.00"),
                amount=Decimal("45.00"),
            ),
        ]
        pred_items = [gt_items[2], gt_items[0], gt_items[1]]

        metrics = compute_line_item_metrics(pred_items, gt_items)
        assert metrics.tp == 3
        assert metrics.fp == 0
        assert metrics.fn == 0
        assert metrics.f1 == pytest.approx(1.0)

    def test_fatura_three_column_none_amount_matches(self) -> None:
        items = [
            LineItem(
                description="Consulting Hours",
                quantity=Decimal("4"),
                unit_price=Decimal("125.00"),
                amount=None,
            )
        ]
        metrics = compute_line_item_metrics(items, items)

        assert metrics.tp == 1
        assert metrics.fp == 0
        assert metrics.fn == 0
        assert metrics.f1 == pytest.approx(1.0)

    def test_docile_two_field_rows_match_and_reject_wrong_amount(self) -> None:
        gt_items = [
            LineItem(
                description="Monthly Cloud Fee",
                quantity=None,
                unit_price=None,
                amount=Decimal("99.00"),
            )
        ]
        exact_pred = [
            LineItem(
                description="Monthly Cloud Fee",
                quantity=None,
                unit_price=None,
                amount=Decimal("99.00"),
            )
        ]
        wrong_amt_pred = [
            LineItem(
                description="Monthly Cloud Fee",
                quantity=None,
                unit_price=None,
                amount=Decimal("89.00"),
            )
        ]

        assert compute_line_item_metrics(exact_pred, gt_items).f1 == pytest.approx(1.0)
        wrong_metrics = compute_line_item_metrics(wrong_amt_pred, gt_items)
        assert wrong_metrics.tp == 0
        assert wrong_metrics.fp == 1
        assert wrong_metrics.fn == 1

    def test_four_field_row_wrong_amount_rejected_below_threshold(self) -> None:
        gt = [
            LineItem(
                description="Widget A",
                quantity=Decimal("2"),
                unit_price=Decimal("25.00"),
                amount=Decimal("50.00"),
            )
        ]
        pred = [
            LineItem(
                description="Widget A",
                quantity=Decimal("2"),
                unit_price=Decimal("25.00"),
                amount=Decimal("60.00"),
            )
        ]
        # 3/4 = 0.75 < 0.8 match threshold
        metrics = compute_line_item_metrics(pred, gt)
        assert metrics.tp == 0
        assert metrics.fp == 1
        assert metrics.fn == 1

    def test_minor_ocr_typo_in_description_passes_threshold(self) -> None:
        gt = [
            LineItem(
                description="Annual Software License",
                quantity=Decimal("1"),
                unit_price=Decimal("500.00"),
                amount=Decimal("500.00"),
            )
        ]
        pred = [
            LineItem(
                description="Annual Softwar License",
                quantity=Decimal("1"),
                unit_price=Decimal("500.00"),
                amount=Decimal("500.00"),
            )
        ]
        metrics = compute_line_item_metrics(pred, gt)
        assert metrics.tp == 1
        assert metrics.f1 == pytest.approx(1.0)

    def test_extra_omitted_and_empty_cases(self) -> None:
        gt_items = _sample_invoice().line_items
        extra = [
            *gt_items,
            LineItem(description="Ghost Item", amount=Decimal("9.99")),
        ]
        extra_metrics = compute_line_item_metrics(extra, gt_items)
        assert extra_metrics.tp == 2
        assert extra_metrics.fp == 1
        assert extra_metrics.fn == 0
        assert extra_metrics.precision == pytest.approx(2 / 3)
        assert extra_metrics.recall == pytest.approx(1.0)

        omitted_metrics = compute_line_item_metrics([gt_items[0]], gt_items)
        assert omitted_metrics.tp == 1
        assert omitted_metrics.fp == 0
        assert omitted_metrics.fn == 1
        assert omitted_metrics.precision == pytest.approx(1.0)
        assert omitted_metrics.recall == pytest.approx(0.5)

        empty_both = compute_line_item_metrics([], [])
        assert empty_both.f1 == pytest.approx(1.0)

        empty_pred = compute_line_item_metrics([], gt_items)
        assert empty_pred.f1 == pytest.approx(0.0)
        assert empty_pred.fn == 2


class TestErrorCatchMetrics:
    def test_exact_confusion_matrix_and_rates(self) -> None:
        needs_review = [True, True, False, False, True]
        has_error = [True, False, True, False, True]
        metrics = error_catch_metrics(needs_review, has_error)

        assert metrics.tp == 2
        assert metrics.fp == 1
        assert metrics.fn == 1
        assert metrics.tn == 1
        assert metrics.total == 5
        assert metrics.precision == pytest.approx(2 / 3)
        assert metrics.recall == pytest.approx(2 / 3)
        assert metrics.f1 == pytest.approx(2 / 3)
        assert metrics.flagged_rate == pytest.approx(3 / 5)

    def test_zero_division_safety(self) -> None:
        metrics = error_catch_metrics([False, False], [False, False])
        assert metrics.tp == 0
        assert metrics.fp == 0
        assert metrics.fn == 0
        assert metrics.tn == 2
        assert metrics.precision == pytest.approx(0.0)
        assert metrics.recall == pytest.approx(0.0)
        assert metrics.f1 == pytest.approx(0.0)
        assert metrics.flagged_rate == pytest.approx(0.0)

    def test_mismatched_lengths_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="length"):
            error_catch_metrics([True], [True, False])


class TestEvaluatePredictions:
    def test_mixed_batch_report_and_json_serialization(self) -> None:
        gt_clean = _sample_invoice()
        gt_fenced = _sample_invoice(invoice_number="INV-2026-002")
        gt_arith = _sample_invoice(invoice_number="INV-2026-003")
        gt_silent = _sample_invoice(invoice_number="INV-2026-004")
        gt_bad_json = _sample_invoice(invoice_number="INV-2026-005")

        # 1. Clean raw valid -> TN
        pred_clean = json.dumps(gt_clean.model_dump(mode="json"))
        # 2. Markdown-fenced exact -> TN
        pred_fenced = f"```json\n{json.dumps(gt_fenced.model_dump(mode='json'))}\n```"
        # 3. Arithmetic error caught by reconciler -> TP
        pred_arith_obj = _sample_invoice(invoice_number="INV-2026-003", total_amount=Decimal("999"))
        pred_arith = json.dumps(pred_arith_obj.model_dump(mode="json"))
        # 4. Silent header drift that still balances mathematically -> FN
        pred_silent_obj = _sample_invoice(invoice_number="WRONG-999")
        pred_silent = json.dumps(pred_silent_obj.model_dump(mode="json"))
        # 5. Unparseable garbage -> has_error=True, needs_review=True (TP)
        pred_bad_json = "sorry I cannot read this"

        assert has_ground_truth_error(pred_silent_obj, gt_silent) is True
        assert has_ground_truth_error(gt_clean, gt_clean) is False

        report = evaluate_predictions(
            [pred_clean, pred_fenced, pred_arith, pred_silent, pred_bad_json],
            [gt_clean, gt_fenced, gt_arith, gt_silent, gt_bad_json],
            latencies_ms=[100.0, 200.0, 300.0, 400.0, 500.0],
        )

        assert report.num_samples == 5
        assert report.raw_json_valid_rate == pytest.approx(3 / 5)
        assert report.repaired_json_valid_rate == pytest.approx(4 / 5)
        assert report.raw_json_valid_rate < report.repaired_json_valid_rate
        # Valid parsed: clean (pass), fenced (pass), arith (fail), silent (pass); bad_json (fail)
        assert report.reconciliation_pass_rate == pytest.approx(3 / 5)
        assert report.check_counts["total_balance_check"]["passed"] == 3
        assert report.check_counts["total_balance_check"]["failed"] == 1
        assert report.error_catch.tp == 2
        assert report.error_catch.fp == 0
        assert report.error_catch.fn == 1
        assert report.error_catch.tn == 2
        assert report.latency_median_ms == pytest.approx(300.0)
        assert report.latency_p95_ms == pytest.approx(480.0)

        serialized = json.dumps(report.to_dict())
        assert isinstance(serialized, str)
        parsed_back = json.loads(serialized)
        assert parsed_back["num_samples"] == 5

    def test_latency_summary_and_length_mismatch(self) -> None:
        summary = compute_latency_summary([10.0, 20.0, 30.0, 40.0])
        assert summary["median_ms"] == pytest.approx(25.0)
        assert summary["p95_ms"] == pytest.approx(38.5)
        assert compute_latency_summary([]) == {"median_ms": 0.0, "p95_ms": 0.0}

        with pytest.raises(ValueError, match="length"):
            evaluate_predictions(["{}"], [_sample_invoice(), _sample_invoice()])
