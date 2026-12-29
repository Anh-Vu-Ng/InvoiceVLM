"""Automated error taxonomy, paired regression audit, and multi-page stress analysis."""

import argparse
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.data.convert_docile import DEFAULT_INVOICE_DOC_TYPES, parse_docile_annotation
from src.data.dedup_and_split import read_jsonl
from src.data.preprocess import rasterize_document
from src.eval.metrics import (
    HEADER_FIELDS,
    compute_anls,
    compute_header_metrics,
    compute_line_item_metrics,
    evaluate_predictions,
    has_ground_truth_error,
    parse_and_repair_json,
)
from src.eval.run_benchmark import (
    DEFAULT_CONFIG_PATH,
    _parse_reconciliation_tolerances,
    load_eval_config,
    load_prediction_cache,
    stratified_limit_records,
)
from src.schemas.invoice import InvoiceExtraction
from src.validation.page_merger import merge_and_reconcile
from src.validation.reconciler import DEFAULT_TOLERANCE, reconcile_invoice

ERROR_BUCKETS: tuple[str, ...] = (
    "json_malformed",
    "header_field_drift",
    "date_or_currency_format_drift",
    "line_item_omission_or_hallucination",
    "line_item_math_or_column_shift",
    "tax_inclusive_or_discount_ambiguity",
)

_DATE_CURRENCY_FIELDS: frozenset[str] = frozenset({"invoice_date", "due_date", "currency"})
_OTHER_HEADER_FIELDS: frozenset[str] = frozenset(HEADER_FIELDS) - _DATE_CURRENCY_FIELDS
_SEMANTIC_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "vendor_name",
        "vendor_tax_id",
        "invoice_number",
        "invoice_date",
        "due_date",
        "currency",
    }
)
_TAX_SUBTOTAL_FIELDS: tuple[str, ...] = ("subtotal", "tax_amount", "discount_amount")


@dataclass(frozen=True, slots=True)
class SampleErrorRecord:
    """Per-sample automated error buckets, scores, and reconciler outcome."""

    record_id: str
    source: str
    template_id: str
    repaired_valid: bool
    parse_error: str | None
    has_gt_error: bool
    header_f1: float
    line_item_f1: float
    composite_score: float
    buckets: tuple[str, ...]
    field_ok: dict[str, bool]
    needs_review: bool
    check_statuses: dict[str, str]
    confusion_outcome: str  # "TP" | "FP" | "FN" | "TN"
    fp_fn_root_cause: str | None
    extraction: InvoiceExtraction | None


@dataclass(frozen=True, slots=True)
class SplitErrorAnalysis:
    """Aggregate error taxonomy, per-field F1, and reconciler confusion stats for one split."""

    split: str
    n: int
    error_samples: int
    bucket_counts: dict[str, int]
    header_f1: float
    header_anls: float
    line_item_f1: float
    per_field_f1: dict[str, float]
    confusion: dict[str, int]
    error_catch_precision: float
    error_catch_recall: float
    fp_root_causes: dict[str, int]
    fn_root_causes: dict[str, int]
    samples: dict[str, SampleErrorRecord]


@dataclass(frozen=True, slots=True)
class PairedComparisonReport:
    """Paired sample-level delta comparing baseline (zero-shot) vs. candidate (fine-tuned)."""

    split: str
    total_paired: int
    fixed_full: int
    improved_partial: int
    unchanged_clean: int
    unchanged_error: int
    regressed: int
    per_field_delta: dict[str, dict[str, int]]
    top_fixed_ids: list[str]
    top_regressed_ids: list[str]


def _has_line_item_math_or_column_shift(
    pred: InvoiceExtraction,
    gt: InvoiceExtraction,
    check_statuses: Mapping[str, str],
) -> bool:
    if check_statuses.get("line_math_check") == "failed":
        return True
    for pred_item in pred.line_items:
        for gt_item in gt.line_items:
            if compute_anls(pred_item.description, gt_item.description) < 0.7:
                continue
            qty_mismatch = (
                pred_item.quantity is not None
                and gt_item.quantity is not None
                and pred_item.quantity != gt_item.quantity
            )
            price_mismatch = (
                pred_item.unit_price is not None
                and gt_item.unit_price is not None
                and pred_item.unit_price != gt_item.unit_price
            )
            amount_mismatch = (
                pred_item.amount is not None
                and gt_item.amount is not None
                and pred_item.amount != gt_item.amount
            )
            if qty_mismatch or price_mismatch or amount_mismatch:
                return True
    return False


def classify_sample_errors(
    record_id: str,
    raw_text: str,
    gt: InvoiceExtraction,
    *,
    source: str = "",
    template_id: str = "",
    currency_tolerances: dict[str, Decimal] | None = None,
    default_tolerance: Decimal = DEFAULT_TOLERANCE,
) -> SampleErrorRecord:
    """Classify one prediction into the 6 automated buckets and reconciler root causes."""
    parsed = parse_and_repair_json(raw_text)
    if not parsed.repaired_valid or parsed.extraction is None:
        return SampleErrorRecord(
            record_id=record_id,
            source=source,
            template_id=template_id,
            repaired_valid=False,
            parse_error=parsed.error,
            has_gt_error=True,
            header_f1=0.0,
            line_item_f1=0.0,
            composite_score=0.0,
            buckets=("json_malformed",),
            field_ok={field: False for field in HEADER_FIELDS},
            needs_review=True,
            check_statuses={},
            confusion_outcome="TP",
            fp_fn_root_cause=None,
            extraction=None,
        )

    pred = parsed.extraction
    header_metrics = compute_header_metrics(pred, gt)
    line_metrics = compute_line_item_metrics(pred.line_items, gt.line_items)
    recon = reconcile_invoice(
        pred,
        currency_tolerances=currency_tolerances,
        default_tolerance=default_tolerance,
    )
    gt_error = has_ground_truth_error(pred, gt)
    check_statuses = {check.name: check.status for check in recon.checks}
    field_ok = {
        field: (header_metrics.per_field[field].fp == 0 and header_metrics.per_field[field].fn == 0)
        for field in HEADER_FIELDS
    }

    buckets: list[str] = []
    if any(not field_ok[field] for field in _OTHER_HEADER_FIELDS):
        buckets.append("header_field_drift")
    if any(not field_ok[field] for field in _DATE_CURRENCY_FIELDS):
        buckets.append("date_or_currency_format_drift")

    math_shift = _has_line_item_math_or_column_shift(pred, gt, check_statuses)
    if math_shift:
        buckets.append("line_item_math_or_column_shift")

    row_count_diff = len(pred.line_items) != len(gt.line_items)
    has_unmatched_rows = line_metrics.fp > 0 or line_metrics.fn > 0
    if row_count_diff or (has_unmatched_rows and not math_shift):
        buckets.append("line_item_omission_or_hallucination")

    if "tax_inclusive_lines" in recon.warnings or (
        field_ok["total_amount"] and any(not field_ok[field] for field in _TAX_SUBTOTAL_FIELDS)
    ):
        buckets.append("tax_inclusive_or_discount_ambiguity")

    flagged = recon.needs_review
    root_cause: str | None = None
    if flagged and gt_error:
        outcome = "TP"
    elif flagged and not gt_error:
        outcome = "FP"
        if (
            source == "fatura2"
            and check_statuses.get("total_balance_check") == "failed"
            and check_statuses.get("line_sum_check") != "failed"
            and check_statuses.get("line_math_check") != "failed"
        ):
            root_cause = "fatura2_upstream_total_bug"
        elif "tax_inclusive_lines" in recon.warnings:
            root_cause = "tax_inclusive_or_rounding"
        else:
            root_cause = "other_fp"
    elif not flagged and gt_error:
        outcome = "FN"
        bad_fields = {field for field, ok in field_ok.items() if not ok}
        if bad_fields and bad_fields.issubset(_SEMANTIC_ONLY_FIELDS) and not has_unmatched_rows:
            root_cause = "semantic_header_only_error"
        elif (
            check_statuses.get("line_sum_check") == "skipped"
            and check_statuses.get("total_balance_check") == "skipped"
        ):
            root_cause = "skipped_null_subtotal_or_line_fields"
        elif has_unmatched_rows:
            root_cause = "line_item_drift_unverified"
        else:
            root_cause = "offsetting_math_error"
    else:
        outcome = "TN"

    return SampleErrorRecord(
        record_id=record_id,
        source=source,
        template_id=template_id,
        repaired_valid=True,
        parse_error=None,
        has_gt_error=gt_error,
        header_f1=header_metrics.f1,
        line_item_f1=line_metrics.f1,
        composite_score=(header_metrics.f1 + line_metrics.f1) / 2.0,
        buckets=tuple(buckets),
        field_ok=field_ok,
        needs_review=flagged,
        check_statuses=check_statuses,
        confusion_outcome=outcome,
        fp_fn_root_cause=root_cause,
        extraction=pred,
    )


def analyze_run_split(
    records: Sequence[Mapping[str, Any]],
    pred_cache: Mapping[str, Mapping[str, Any]],
    *,
    split: str,
    currency_tolerances: dict[str, Decimal] | None = None,
    default_tolerance: Decimal = DEFAULT_TOLERANCE,
) -> SplitErrorAnalysis:
    """Aggregate automated error taxonomy and reconciler confusion matrix for one split."""
    raw_texts: list[str] = []
    ground_truths: list[InvoiceExtraction] = []
    samples: dict[str, SampleErrorRecord] = {}
    bucket_counts: dict[str, int] = {bucket: 0 for bucket in ERROR_BUCKETS}
    confusion = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    fp_causes: Counter[str] = Counter()
    fn_causes: Counter[str] = Counter()

    for rec in records:
        rec_id = str(rec["id"])
        if rec_id not in pred_cache:
            raise KeyError(f"Missing cached prediction for record {rec_id!r} in split {split!r}.")
        raw_text = str(pred_cache[rec_id]["raw_text"])
        gt = InvoiceExtraction.model_validate(rec["target_json"])
        raw_texts.append(raw_text)
        ground_truths.append(gt)

        sample = classify_sample_errors(
            rec_id,
            raw_text,
            gt,
            source=str(rec.get("source", "")),
            template_id=str(rec.get("template_id", "")),
            currency_tolerances=currency_tolerances,
            default_tolerance=default_tolerance,
        )
        samples[rec_id] = sample
        for bucket in sample.buckets:
            bucket_counts[bucket] += 1
        confusion[sample.confusion_outcome.lower()] += 1
        if sample.confusion_outcome == "FP" and sample.fp_fn_root_cause is not None:
            fp_causes[sample.fp_fn_root_cause] += 1
        elif sample.confusion_outcome == "FN" and sample.fp_fn_root_cause is not None:
            fn_causes[sample.fp_fn_root_cause] += 1

    report = evaluate_predictions(
        raw_texts,
        ground_truths,
        currency_tolerances=currency_tolerances,
        default_tolerance=default_tolerance,
    )
    tp, fp, fn = confusion["tp"], confusion["fp"], confusion["fn"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return SplitErrorAnalysis(
        split=split,
        n=len(samples),
        error_samples=sum(1 for sample in samples.values() if sample.has_gt_error),
        bucket_counts=bucket_counts,
        header_f1=report.header.f1,
        header_anls=report.header.mean_anls,
        line_item_f1=report.line_items.f1,
        per_field_f1={field: score.f1 for field, score in report.header.per_field.items()},
        confusion=confusion,
        error_catch_precision=precision,
        error_catch_recall=recall,
        fp_root_causes=dict(fp_causes),
        fn_root_causes=dict(fn_causes),
        samples=samples,
    )


def compare_paired_runs(
    baseline: SplitErrorAnalysis,
    candidate: SplitErrorAnalysis,
    *,
    top_k: int = 8,
) -> PairedComparisonReport:
    """Compare baseline vs. candidate on shared sample IDs (fixed vs. regressed audit)."""
    shared_ids = sorted(set(baseline.samples) & set(candidate.samples))
    if not shared_ids:
        raise ValueError(f"No shared sample IDs between runs on split {baseline.split!r}.")

    counts = {
        "fixed_full": 0,
        "improved_partial": 0,
        "unchanged_clean": 0,
        "unchanged_error": 0,
        "regressed": 0,
    }
    per_field_delta: dict[str, dict[str, int]] = {
        field: {"fixed": 0, "regressed": 0} for field in HEADER_FIELDS
    }
    score_deltas: list[tuple[float, str]] = []

    for rec_id in shared_ids:
        base_s = baseline.samples[rec_id]
        cand_s = candidate.samples[rec_id]
        if not base_s.has_gt_error and not cand_s.has_gt_error:
            counts["unchanged_clean"] += 1
        elif base_s.has_gt_error and not cand_s.has_gt_error:
            counts["fixed_full"] += 1
        elif not base_s.has_gt_error and cand_s.has_gt_error:
            counts["regressed"] += 1
        elif cand_s.composite_score > base_s.composite_score + 1e-9:
            counts["improved_partial"] += 1
        elif cand_s.composite_score < base_s.composite_score - 1e-9:
            counts["regressed"] += 1
        else:
            counts["unchanged_error"] += 1

        score_deltas.append((cand_s.composite_score - base_s.composite_score, rec_id))
        for field in HEADER_FIELDS:
            if not base_s.field_ok[field] and cand_s.field_ok[field]:
                per_field_delta[field]["fixed"] += 1
            elif base_s.field_ok[field] and not cand_s.field_ok[field]:
                per_field_delta[field]["regressed"] += 1

    top_fixed = [
        rec_id
        for delta, rec_id in sorted(score_deltas, key=lambda item: (-item[0], item[1]))[:top_k]
        if delta > 1e-9
    ]
    top_regressed = [
        rec_id
        for delta, rec_id in sorted(score_deltas, key=lambda item: (item[0], item[1]))[:top_k]
        if delta < -1e-9
    ]
    return PairedComparisonReport(
        split=baseline.split,
        total_paired=len(shared_ids),
        fixed_full=counts["fixed_full"],
        improved_partial=counts["improved_partial"],
        unchanged_clean=counts["unchanged_clean"],
        unchanged_error=counts["unchanged_error"],
        regressed=counts["regressed"],
        per_field_delta=per_field_delta,
        top_fixed_ids=top_fixed,
        top_regressed_ids=top_regressed,
    )


def anonymize_extraction(
    extraction: InvoiceExtraction | None,
    *,
    label: str = "DOC",
) -> dict[str, Any] | None:
    """Redact vendor identity, tax ID, and invoice number while keeping structure and math."""
    if extraction is None:
        return None
    dumped = extraction.model_dump(mode="json")
    if dumped.get("vendor_name") is not None:
        dumped["vendor_name"] = f"[VENDOR_{label}]"
    if dumped.get("vendor_tax_id") is not None:
        dumped["vendor_tax_id"] = "[TAX_ID_REDACTED]"
    if dumped.get("invoice_number") is not None:
        dumped["invoice_number"] = "[INV_REDACTED]"
    return dumped


def extract_case_study_candidates(
    gt_by_id: Mapping[str, InvoiceExtraction],
    zs_analysis: SplitErrorAnalysis,
    ft_analysis: SplitErrorAnalysis,
    gemini_analysis: SplitErrorAnalysis | None = None,
    *,
    max_per_bucket: int = 2,
    anonymize: bool = True,
) -> list[dict[str, Any]]:
    """Select representative failure/fix candidates across the 6 buckets for qualitative review."""
    selected: dict[str, dict[str, Any]] = {}

    def _add_candidate(rec_id: str, reason: str) -> None:
        if rec_id in selected or rec_id not in gt_by_id:
            return
        gt = gt_by_id[rec_id]
        zs_s = zs_analysis.samples[rec_id]
        ft_s = ft_analysis.samples[rec_id]
        gem_s = gemini_analysis.samples.get(rec_id) if gemini_analysis is not None else None

        def _fmt(ext: InvoiceExtraction | None, tag: str) -> dict[str, Any] | None:
            if anonymize:
                return anonymize_extraction(ext, label=tag)
            return ext.model_dump(mode="json") if ext is not None else None

        selected[rec_id] = {
            "id": rec_id,
            "reason": reason,
            "source": ft_s.source,
            "template_id": ft_s.template_id,
            "ft_buckets": list(ft_s.buckets),
            "zs_score": round(zs_s.composite_score, 4),
            "ft_score": round(ft_s.composite_score, 4),
            "ft_parse_error": ft_s.parse_error,
            "ft_confusion": ft_s.confusion_outcome,
            "ft_root_cause": ft_s.fp_fn_root_cause,
            "gt": _fmt(gt, "GT"),
            "zeroshot": _fmt(zs_s.extraction, "ZS"),
            "finetuned": _fmt(ft_s.extraction, "FT"),
            "gemini": _fmt(gem_s.extraction, "GEM") if gem_s is not None else None,
        }

    for bucket in ERROR_BUCKETS:
        bucket_ids = [
            rec_id for rec_id, sample in ft_analysis.samples.items() if bucket in sample.buckets
        ]
        bucket_ids.sort(key=lambda rid: (ft_analysis.samples[rid].composite_score, rid))
        for rec_id in bucket_ids[:max_per_bucket]:
            _add_candidate(rec_id, f"bucket:{bucket}")

    paired = compare_paired_runs(zs_analysis, ft_analysis, top_k=max_per_bucket)
    for rec_id in paired.top_fixed_ids[:max_per_bucket]:
        _add_candidate(rec_id, "top_fixed")
    for rec_id in paired.top_regressed_ids[:max_per_bucket]:
        _add_candidate(rec_id, "top_regressed")

    return list(selected.values())


def _slice_docile_annotation_for_page(
    raw_annotation: Mapping[str, Any],
    page_idx: int,
) -> dict[str, Any]:
    fields = [
        entry
        for entry in (raw_annotation.get("field_extractions") or ())
        if isinstance(entry, Mapping) and int(entry.get("page", 0)) == page_idx
    ]
    items = [
        entry
        for entry in (raw_annotation.get("line_item_extractions") or ())
        if isinstance(entry, Mapping) and int(entry.get("page", 0)) == page_idx
    ]
    return {
        "metadata": raw_annotation.get("metadata") or {},
        "field_extractions": fields,
        "line_item_extractions": items,
    }


def analyze_docile_multipage_stress_set(
    docile_root: Path,
    train_jsonl: Path,
    *,
    limit: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Approach 2 rasterize+merge+reconcile stress test on unseen 2-3 page DocILE PDFs."""
    trainval_path = docile_root / "trainval.json"
    ann_dir = docile_root / "annotations"
    pdf_dir = docile_root / "pdfs"
    if not (trainval_path.is_file() and ann_dir.is_dir() and pdf_dir.is_dir()):
        return {"available": False, "tested": 0, "docs": []}

    train_clusters = {
        str(rec.get("template_id"))
        for rec in read_jsonl(train_jsonl)
        if rec.get("source") == "docile"
    }
    doc_ids = json.loads(trainval_path.read_text(encoding="utf-8"))

    candidates: list[tuple[str, int, str]] = []
    for doc_id in sorted(doc_ids):
        ann_path = ann_dir / f"{doc_id}.json"
        pdf_path = pdf_dir / f"{doc_id}.pdf"
        if not (ann_path.is_file() and pdf_path.is_file()):
            continue
        raw_ann = json.loads(ann_path.read_text(encoding="utf-8"))
        meta = raw_ann.get("metadata") or {}
        page_count = int(meta.get("page_count", 0))
        if page_count not in (2, 3):
            continue
        if meta.get("document_type") not in DEFAULT_INVOICE_DOC_TYPES:
            continue
        raw_cid = meta.get("cluster_id")
        cluster_id = f"docile_c{raw_cid}" if raw_cid is not None else "docile_unclustered"
        if cluster_id in train_clusters:
            continue
        li_pages = {
            int(entry.get("page", 0))
            for entry in (raw_ann.get("line_item_extractions") or ())
            if isinstance(entry, Mapping)
        }
        if len(li_pages) < 2:
            continue
        candidates.append((doc_id, page_count, cluster_id))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:limit]

    docs_summary: list[dict[str, Any]] = []
    totals_lost = 0
    header_drift = 0
    line_count_mismatch = 0
    clean_recon_pass = 0
    drop_caught = 0
    drop_skipped_null = 0
    drop_missed = 0

    for doc_id, expected_pages, cluster_id in selected:
        raw_ann = json.loads((ann_dir / f"{doc_id}.json").read_text(encoding="utf-8"))
        pdf_path = pdf_dir / f"{doc_id}.pdf"
        raster_pages = rasterize_document(pdf_path)
        actual_pages = len(raster_pages)
        assert actual_pages == expected_pages

        full_gt = parse_docile_annotation(raw_ann)
        per_page = [
            parse_docile_annotation(_slice_docile_annotation_for_page(raw_ann, p_idx))
            for p_idx in range(actual_pages)
        ]
        merged, clean_recon = merge_and_reconcile(per_page)

        lost_total = full_gt.total_amount is not None and merged.total_amount is None
        lost_header = (
            full_gt.vendor_name != merged.vendor_name
            or full_gt.invoice_number != merged.invoice_number
        )
        li_diff = len(merged.line_items) != len(full_gt.line_items)
        if lost_total:
            totals_lost += 1
        if lost_header:
            header_drift += 1
        if li_diff:
            line_count_mismatch += 1
        if not clean_recon.needs_review:
            clean_recon_pass += 1

        # Perturbation: drop the first line item from the first continuation page with items.
        dropped_pages = [page.model_copy(deep=True) for page in per_page]
        dropped_page_idx: int | None = None
        for p_idx in range(1, actual_pages):
            if dropped_pages[p_idx].line_items:
                dropped_pages[p_idx].line_items = dropped_pages[p_idx].line_items[1:]
                dropped_page_idx = p_idx
                break

        _, drop_recon = merge_and_reconcile(dropped_pages)
        drop_statuses = {chk.name: chk.status for chk in drop_recon.checks}
        if drop_recon.needs_review:
            drop_outcome = "caught"
            drop_caught += 1
        elif (
            drop_statuses.get("line_sum_check") == "skipped"
            and drop_statuses.get("total_balance_check") == "skipped"
        ):
            drop_outcome = "skipped_null"
            drop_skipped_null += 1
        else:
            drop_outcome = "missed"
            drop_missed += 1

        docs_summary.append(
            {
                "doc_id": f"docile_{doc_id}",
                "cluster_id": cluster_id,
                "pages": actual_pages,
                "gt_line_items": len(full_gt.line_items),
                "merged_line_items": len(merged.line_items),
                "clean_needs_review": clean_recon.needs_review,
                "clean_checks": {chk.name: chk.status for chk in clean_recon.checks},
                "totals_lost": lost_total,
                "header_drift": lost_header,
                "line_count_mismatch": li_diff,
                "dropped_page_idx": dropped_page_idx,
                "drop_outcome": drop_outcome,
            }
        )

    return {
        "available": True,
        "total_eligible_unseen_pdfs": len(candidates),
        "tested": len(docs_summary),
        "totals_lost": totals_lost,
        "header_drift": header_drift,
        "line_count_mismatch": line_count_mismatch,
        "clean_recon_pass": clean_recon_pass,
        "drop_stress_caught": drop_caught,
        "drop_stress_skipped_null": drop_skipped_null,
        "drop_stress_missed": drop_missed,
        "docs": docs_summary,
    }


def _split_summary_dict(analysis: SplitErrorAnalysis) -> dict[str, Any]:
    return {
        "split": analysis.split,
        "n": analysis.n,
        "error_samples": analysis.error_samples,
        "bucket_counts": analysis.bucket_counts,
        "header_f1": analysis.header_f1,
        "header_anls": analysis.header_anls,
        "line_item_f1": analysis.line_item_f1,
        "per_field_f1": analysis.per_field_f1,
        "confusion": analysis.confusion,
        "error_catch_precision": analysis.error_catch_precision,
        "error_catch_recall": analysis.error_catch_recall,
        "fp_root_causes": analysis.fp_root_causes,
        "fn_root_causes": analysis.fn_root_causes,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for automated error analysis and multi-page stress test."""
    parser = argparse.ArgumentParser(description="Run InvoiceVLM-IDP automated error analysis.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--zeroshot-cache-dir", type=Path, default=Path("outputs/eval_cache/zeroshot")
    )
    parser.add_argument(
        "--finetuned-cache-dir", type=Path, default=Path("outputs/eval_cache/finetuned")
    )
    parser.add_argument(
        "--gemini-cache-dir", type=Path, default=Path("outputs/eval_cache/gemini_free")
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--docile-root", type=Path, default=Path("data/raw/docile"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--multipage-limit", type=int, default=12)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/reports/error_analysis_summary.json"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute 3-model error taxonomy, paired regression audit, and multi-page stress test."""
    args = build_arg_parser().parse_args(argv)
    config = load_eval_config(args.config)
    currency_tols, default_tol = _parse_reconciliation_tolerances(config)
    splits_cfg: Mapping[str, str] = config["splits"]

    run_prefixes = {
        "zeroshot": (args.zeroshot_cache_dir, "zeroshot_qwen3_vl_4b"),
        "finetuned": (args.finetuned_cache_dir, "finetuned_qwen3_vl_4b"),
        "gemini": (args.gemini_cache_dir, "gemini_3_5_flash_lite"),
    }

    output_splits: dict[str, Any] = {}
    for split_name in ("test_seen", "test_unseen", "test_unseen_real"):
        jsonl_path = Path(splits_cfg[split_name])
        records = stratified_limit_records(read_jsonl(jsonl_path), args.limit, seed=args.seed)
        gt_by_id = {
            str(r["id"]): InvoiceExtraction.model_validate(r["target_json"]) for r in records
        }

        analyses: dict[str, SplitErrorAnalysis] = {}
        for model_key, (cache_dir, prefix) in run_prefixes.items():
            cache_path = cache_dir / f"{prefix}_{split_name}.jsonl"
            pred_cache = load_prediction_cache(cache_path)
            analyses[model_key] = analyze_run_split(
                records,
                pred_cache,
                split=split_name,
                currency_tolerances=currency_tols,
                default_tolerance=default_tol,
            )

        paired = compare_paired_runs(analyses["zeroshot"], analyses["finetuned"])
        candidates = extract_case_study_candidates(
            gt_by_id,
            analyses["zeroshot"],
            analyses["finetuned"],
            analyses["gemini"],
            max_per_bucket=2,
            anonymize=True,
        )
        output_splits[split_name] = {
            "models": {k: _split_summary_dict(v) for k, v in analyses.items()},
            "paired_zs_to_ft": asdict(paired),
            "case_study_candidates": candidates,
        }

    multipage = analyze_docile_multipage_stress_set(
        args.docile_root,
        args.train_jsonl,
        limit=args.multipage_limit,
        seed=args.seed,
    )

    payload = {
        "limit": args.limit,
        "seed": args.seed,
        "splits": output_splits,
        "multipage_stress_test": multipage,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote error analysis summary to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
