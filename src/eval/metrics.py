"""Evaluation metrics suite for structured B2B invoice extraction."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np
from pydantic import ValidationError
from scipy.optimize import linear_sum_assignment

from src.schemas.invoice import InvoiceExtraction, LineItem
from src.schemas.normalizer import normalize_date, parse_invoice_extraction
from src.validation.reconciler import DEFAULT_TOLERANCE, reconcile_invoice

HEADER_STRING_FIELDS: tuple[str, ...] = (
    "vendor_name",
    "vendor_tax_id",
    "invoice_number",
    "invoice_date",
    "due_date",
    "currency",
)
HEADER_NUMERIC_FIELDS: tuple[str, ...] = (
    "subtotal",
    "discount_amount",
    "shipping_amount",
    "tax_amount",
    "total_amount",
)
HEADER_FIELDS: tuple[str, ...] = (*HEADER_STRING_FIELDS, *HEADER_NUMERIC_FIELDS)
LINE_ITEM_FIELDS: tuple[str, ...] = ("description", "quantity", "unit_price", "amount")
CHECK_NAMES: tuple[str, ...] = ("line_sum_check", "total_balance_check", "line_math_check")

DEFAULT_ANLS_THRESHOLD = 0.5
DEFAULT_LINE_MATCH_THRESHOLD = 0.8
DEFAULT_NUMERIC_TOLERANCE = Decimal("0")

_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


@dataclass(frozen=True, slots=True)
class JsonParseResult:
    """Result of strict and repaired JSON parsing against ``InvoiceExtraction``."""

    raw_valid: bool
    repaired_valid: bool
    was_repaired: bool
    extraction: InvoiceExtraction | None
    error: str | None


@dataclass(frozen=True, slots=True)
class FieldScore:
    """Aggregate precision/recall/F1 and optional ANLS statistics for a field."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    anls_sum: float = 0.0
    anls_count: int = 0

    @property
    def mean_anls(self) -> float | None:
        if self.anls_count == 0:
            return None
        return self.anls_sum / self.anls_count


@dataclass(frozen=True, slots=True)
class HeaderMetrics:
    """Aggregate and per-field header extraction metrics."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_anls: float
    per_field: dict[str, FieldScore]


@dataclass(frozen=True, slots=True)
class LineItemMatch:
    """Single Hungarian-assigned predicted-to-ground-truth line item pair."""

    pred_index: int
    gt_index: int
    similarity: float
    matched: bool


@dataclass(frozen=True, slots=True)
class LineItemMetrics:
    """Order-invariant Hungarian-matched line item extraction metrics."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    matched_pairs: tuple[LineItemMatch, ...]


@dataclass(frozen=True, slots=True)
class ErrorCatchMetrics:
    """Confusion matrix and detection rates for reconciliation ``needs_review``."""

    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    total: int
    flagged_rate: float


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Full benchmark evaluation report over a batch of invoice predictions."""

    num_samples: int
    raw_json_valid_rate: float
    repaired_json_valid_rate: float
    header: HeaderMetrics
    line_items: LineItemMetrics
    reconciliation_pass_rate: float
    check_counts: dict[str, dict[str, int]]
    error_catch: ErrorCatchMetrics
    latency_median_ms: float | None
    latency_p95_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report into pure JSON-compatible primitives."""
        return {
            "num_samples": self.num_samples,
            "raw_json_valid_rate": self.raw_json_valid_rate,
            "repaired_json_valid_rate": self.repaired_json_valid_rate,
            "header": {
                "tp": self.header.tp,
                "fp": self.header.fp,
                "fn": self.header.fn,
                "precision": self.header.precision,
                "recall": self.header.recall,
                "f1": self.header.f1,
                "mean_anls": self.header.mean_anls,
                "per_field": {
                    field: {
                        "tp": score.tp,
                        "fp": score.fp,
                        "fn": score.fn,
                        "precision": score.precision,
                        "recall": score.recall,
                        "f1": score.f1,
                        "mean_anls": score.mean_anls,
                    }
                    for field, score in self.header.per_field.items()
                },
            },
            "line_items": {
                "tp": self.line_items.tp,
                "fp": self.line_items.fp,
                "fn": self.line_items.fn,
                "precision": self.line_items.precision,
                "recall": self.line_items.recall,
                "f1": self.line_items.f1,
            },
            "reconciliation_pass_rate": self.reconciliation_pass_rate,
            "check_counts": {name: dict(counts) for name, counts in self.check_counts.items()},
            "error_catch": {
                "tp": self.error_catch.tp,
                "fp": self.error_catch.fp,
                "fn": self.error_catch.fn,
                "tn": self.error_catch.tn,
                "precision": self.error_catch.precision,
                "recall": self.error_catch.recall,
                "f1": self.error_catch.f1,
                "total": self.error_catch.total,
                "flagged_rate": self.error_catch.flagged_rate,
            },
            "latency_median_ms": self.latency_median_ms,
            "latency_p95_ms": self.latency_p95_ms,
        }


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _extract_balanced_object(text: str) -> str | None:
    """Return the first balanced outermost ``{...}`` substring respecting JSON strings."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _try_parse_payload(candidate: str) -> tuple[InvoiceExtraction | None, str | None]:
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return None, f"JSON decode error: {exc}"
    if not isinstance(parsed, dict):
        return None, f"Expected JSON object, got {type(parsed).__name__}."
    try:
        extraction = parse_invoice_extraction(parsed)
    except (ValidationError, ValueError, TypeError) as exc:
        return None, f"Schema validation error: {exc}"
    return extraction, None


def parse_and_repair_json(raw_text: str) -> JsonParseResult:
    """Parse raw model output into ``InvoiceExtraction`` with bounded repair fallback."""
    extraction, raw_error = _try_parse_payload(raw_text)
    if extraction is not None:
        return JsonParseResult(
            raw_valid=True,
            repaired_valid=True,
            was_repaired=False,
            extraction=extraction,
            error=None,
        )

    candidates: list[str] = []
    fenced_match = _FENCED_BLOCK_RE.search(raw_text)
    if fenced_match is not None:
        candidates.append(fenced_match.group(1).strip())
    balanced = _extract_balanced_object(raw_text)
    if balanced is not None and balanced not in candidates:
        candidates.append(balanced)
    if not candidates:
        candidates.append(raw_text.strip())

    last_error = raw_error or "Unable to parse invoice JSON."
    for candidate in candidates:
        cleaned = _TRAILING_COMMA_RE.sub(r"\1", candidate)
        repaired_extraction, repair_error = _try_parse_payload(cleaned)
        if repaired_extraction is not None:
            return JsonParseResult(
                raw_valid=False,
                repaired_valid=True,
                was_repaired=True,
                extraction=repaired_extraction,
                error=None,
            )
        if repair_error is not None:
            last_error = repair_error

    return JsonParseResult(
        raw_valid=False,
        repaired_valid=False,
        was_repaired=False,
        extraction=None,
        error=last_error,
    )


def normalize_text(value: str | None) -> str:
    """Collapse internal whitespace and lowercase a string for normalized matching."""
    if value is None:
        return ""
    return " ".join(value.split()).lower()


def _levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) < len(right):
        left, right = right, left

    prev_row = list(range(len(right) + 1))
    for i, l_char in enumerate(left, start=1):
        curr_row = [i]
        for j, r_char in enumerate(right, start=1):
            cost = 0 if l_char == r_char else 1
            curr_row.append(
                min(
                    curr_row[j - 1] + 1,
                    prev_row[j] + 1,
                    prev_row[j - 1] + cost,
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def compute_anls(
    pred: str | None,
    gt: str | None,
    *,
    threshold: float = DEFAULT_ANLS_THRESHOLD,
) -> float:
    """Compute Average Normalized Levenshtein Similarity for two optional strings."""
    norm_pred = normalize_text(pred)
    norm_gt = normalize_text(gt)
    if not norm_pred and not norm_gt:
        return 1.0
    if not norm_pred or not norm_gt:
        return 0.0
    max_len = max(len(norm_pred), len(norm_gt))
    similarity = 1.0 - (_levenshtein_distance(norm_pred, norm_gt) / max_len)
    return similarity if similarity >= threshold else 0.0


def _normalize_header_string(field: str, value: str | None) -> str | None:
    if value is None:
        return None
    if field == "currency":
        normalized = value.strip().upper()
        return normalized or None
    if field in {"invoice_date", "due_date"}:
        date_norm = normalize_date(value)
        return normalize_text(date_norm) or None
    return normalize_text(value) or None


def compute_header_metrics(
    pred: InvoiceExtraction | None,
    gt: InvoiceExtraction,
    *,
    numeric_tolerance: Decimal = DEFAULT_NUMERIC_TOLERANCE,
    anls_threshold: float = DEFAULT_ANLS_THRESHOLD,
) -> HeaderMetrics:
    """Compute normalized field-level F1 and ANLS across canonical header fields."""
    per_field: dict[str, FieldScore] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    anls_sum = 0.0
    anls_count = 0

    for field in HEADER_STRING_FIELDS:
        gt_val = _normalize_header_string(field, getattr(gt, field))
        pred_val = (
            _normalize_header_string(field, getattr(pred, field)) if pred is not None else None
        )
        tp = fp = fn = 0
        f_anls_sum = 0.0
        f_anls_count = 0

        if gt_val is None and pred_val is None:
            pass
        elif gt_val is None:
            fp = 1
        elif pred_val is None:
            fn = 1
            f_anls_count = 1
        else:
            f_anls_count = 1
            f_anls_sum = compute_anls(pred_val, gt_val, threshold=anls_threshold)
            if pred_val == gt_val:
                tp = 1
            else:
                fp = 1
                fn = 1

        precision, recall, f1 = _prf(tp, fp, fn)
        per_field[field] = FieldScore(
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
            anls_sum=f_anls_sum,
            anls_count=f_anls_count,
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn
        anls_sum += f_anls_sum
        anls_count += f_anls_count

    for field in HEADER_NUMERIC_FIELDS:
        gt_num: Decimal | None = getattr(gt, field)
        pred_num: Decimal | None = getattr(pred, field) if pred is not None else None
        tp = fp = fn = 0

        if gt_num is None and pred_num is None:
            pass
        elif gt_num is None:
            fp = 1
        elif pred_num is None:
            fn = 1
        elif abs(pred_num - gt_num) <= numeric_tolerance:
            tp = 1
        else:
            fp = 1
            fn = 1

        precision, recall, f1 = _prf(tp, fp, fn)
        per_field[field] = FieldScore(
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision, recall, f1 = _prf(total_tp, total_fp, total_fn)
    mean_anls = anls_sum / anls_count if anls_count > 0 else 1.0
    return HeaderMetrics(
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_anls=mean_anls,
        per_field=per_field,
    )


def line_item_similarity(
    pred: LineItem,
    gt: LineItem,
    *,
    numeric_tolerance: Decimal = DEFAULT_NUMERIC_TOLERANCE,
    anls_threshold: float = DEFAULT_ANLS_THRESHOLD,
) -> float:
    """Score similarity between two line items over active description and numeric fields."""
    scores: list[float] = [compute_anls(pred.description, gt.description, threshold=anls_threshold)]
    for field in ("quantity", "unit_price", "amount"):
        pred_val: Decimal | None = getattr(pred, field)
        gt_val: Decimal | None = getattr(gt, field)
        if pred_val is None and gt_val is None:
            continue
        if (
            pred_val is not None
            and gt_val is not None
            and abs(pred_val - gt_val) <= numeric_tolerance
        ):
            scores.append(1.0)
        else:
            scores.append(0.0)
    return sum(scores) / len(scores)


def compute_line_item_metrics(
    pred_items: Sequence[LineItem],
    gt_items: Sequence[LineItem],
    *,
    match_threshold: float = DEFAULT_LINE_MATCH_THRESHOLD,
    numeric_tolerance: Decimal = DEFAULT_NUMERIC_TOLERANCE,
    anls_threshold: float = DEFAULT_ANLS_THRESHOLD,
) -> LineItemMetrics:
    """Compute row-order-invariant line-item F1 via Hungarian assignment."""
    n_pred = len(pred_items)
    n_gt = len(gt_items)
    if n_pred == 0 and n_gt == 0:
        return LineItemMetrics(
            tp=0,
            fp=0,
            fn=0,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            matched_pairs=(),
        )
    if n_pred == 0 or n_gt == 0:
        precision, recall, f1 = _prf(0, n_pred, n_gt)
        return LineItemMetrics(
            tp=0,
            fp=n_pred,
            fn=n_gt,
            precision=precision,
            recall=recall,
            f1=f1,
            matched_pairs=(),
        )

    sim_matrix = np.zeros((n_pred, n_gt), dtype=np.float64)
    for p_idx, pred_item in enumerate(pred_items):
        for g_idx, gt_item in enumerate(gt_items):
            sim_matrix[p_idx, g_idx] = line_item_similarity(
                pred_item,
                gt_item,
                numeric_tolerance=numeric_tolerance,
                anls_threshold=anls_threshold,
            )

    row_ind, col_ind = linear_sum_assignment(1.0 - sim_matrix)
    matched_pairs: list[LineItemMatch] = []
    tp = 0
    for p_idx, g_idx in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        similarity = float(sim_matrix[p_idx, g_idx])
        matched = similarity >= match_threshold
        if matched:
            tp += 1
        matched_pairs.append(
            LineItemMatch(
                pred_index=p_idx,
                gt_index=g_idx,
                similarity=similarity,
                matched=matched,
            )
        )

    fp = n_pred - tp
    fn = n_gt - tp
    precision, recall, f1 = _prf(tp, fp, fn)
    return LineItemMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        matched_pairs=tuple(matched_pairs),
    )


def has_ground_truth_error(
    pred: InvoiceExtraction | None,
    gt: InvoiceExtraction,
    *,
    numeric_tolerance: Decimal = DEFAULT_NUMERIC_TOLERANCE,
    anls_threshold: float = DEFAULT_ANLS_THRESHOLD,
    line_match_threshold: float = DEFAULT_LINE_MATCH_THRESHOLD,
) -> bool:
    """Return True if a prediction has any header or line-item mismatch against ground truth."""
    if pred is None:
        return True
    header = compute_header_metrics(
        pred,
        gt,
        numeric_tolerance=numeric_tolerance,
        anls_threshold=anls_threshold,
    )
    if header.fp > 0 or header.fn > 0:
        return True
    line_items = compute_line_item_metrics(
        pred.line_items,
        gt.line_items,
        match_threshold=line_match_threshold,
        numeric_tolerance=numeric_tolerance,
        anls_threshold=anls_threshold,
    )
    return line_items.fp > 0 or line_items.fn > 0


def error_catch_metrics(
    needs_review_flags: Sequence[bool],
    has_error_flags: Sequence[bool],
) -> ErrorCatchMetrics:
    """Compute precision/recall/F1 and confusion matrix for ``needs_review`` flags."""
    if len(needs_review_flags) != len(has_error_flags):
        raise ValueError(
            f"Flag sequence length mismatch: {len(needs_review_flags)} != {len(has_error_flags)}."
        )
    tp = fp = fn = tn = 0
    for flagged, erred in zip(needs_review_flags, has_error_flags, strict=True):
        if flagged and erred:
            tp += 1
        elif flagged and not erred:
            fp += 1
        elif not flagged and erred:
            fn += 1
        else:
            tn += 1

    total = len(needs_review_flags)
    precision, recall, f1 = _prf(tp, fp, fn)
    flagged_rate = (tp + fp) / total if total > 0 else 0.0
    return ErrorCatchMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        total=total,
        flagged_rate=flagged_rate,
    )


def compute_latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Return median and p95 latency in milliseconds."""
    if not latencies_ms:
        return {"median_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "median_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def evaluate_predictions(
    raw_predictions: Sequence[str],
    ground_truths: Sequence[InvoiceExtraction],
    *,
    currency_tolerances: dict[str, Decimal] | None = None,
    default_tolerance: Decimal = DEFAULT_TOLERANCE,
    numeric_tolerance: Decimal = DEFAULT_NUMERIC_TOLERANCE,
    anls_threshold: float = DEFAULT_ANLS_THRESHOLD,
    line_match_threshold: float = DEFAULT_LINE_MATCH_THRESHOLD,
    latencies_ms: Sequence[float] | None = None,
) -> EvaluationReport:
    """Evaluate a batch of raw model text outputs against canonical ground-truth invoices."""
    if len(raw_predictions) != len(ground_truths):
        raise ValueError(
            f"Prediction/ground-truth length mismatch: "
            f"{len(raw_predictions)} != {len(ground_truths)}."
        )
    if latencies_ms is not None and len(latencies_ms) != len(raw_predictions):
        raise ValueError(
            f"Latency/prediction length mismatch: {len(latencies_ms)} != {len(raw_predictions)}."
        )

    n = len(ground_truths)
    raw_valid_count = 0
    repaired_valid_count = 0
    reconciliation_pass_count = 0

    header_tp = header_fp = header_fn = 0
    header_anls_sum = 0.0
    header_anls_count = 0
    per_field_accum: dict[str, list[float | int]] = {
        field: [0, 0, 0, 0.0, 0] for field in HEADER_FIELDS
    }

    line_tp = line_fp = line_fn = 0
    check_counts: dict[str, dict[str, int]] = {
        name: {"passed": 0, "failed": 0, "skipped": 0} for name in CHECK_NAMES
    }
    needs_review_flags: list[bool] = []
    has_error_flags: list[bool] = []

    for raw_text, gt in zip(raw_predictions, ground_truths, strict=True):
        parsed = parse_and_repair_json(raw_text)
        if parsed.raw_valid:
            raw_valid_count += 1
        if parsed.repaired_valid:
            repaired_valid_count += 1

        pred = parsed.extraction
        h_metrics = compute_header_metrics(
            pred,
            gt,
            numeric_tolerance=numeric_tolerance,
            anls_threshold=anls_threshold,
        )
        header_tp += h_metrics.tp
        header_fp += h_metrics.fp
        header_fn += h_metrics.fn
        for field, score in h_metrics.per_field.items():
            acc = per_field_accum[field]
            acc[0] = int(acc[0]) + score.tp
            acc[1] = int(acc[1]) + score.fp
            acc[2] = int(acc[2]) + score.fn
            acc[3] = float(acc[3]) + score.anls_sum
            acc[4] = int(acc[4]) + score.anls_count
            header_anls_sum += score.anls_sum
            header_anls_count += score.anls_count

        li_metrics = compute_line_item_metrics(
            pred.line_items if pred is not None else (),
            gt.line_items,
            match_threshold=line_match_threshold,
            numeric_tolerance=numeric_tolerance,
            anls_threshold=anls_threshold,
        )
        line_tp += li_metrics.tp
        line_fp += li_metrics.fp
        line_fn += li_metrics.fn

        if pred is None:
            needs_review = True
        else:
            rec_result = reconcile_invoice(
                pred,
                currency_tolerances=currency_tolerances,
                default_tolerance=default_tolerance,
            )
            needs_review = rec_result.needs_review
            if not needs_review:
                reconciliation_pass_count += 1
            for chk in rec_result.checks:
                check_counts.setdefault(chk.name, {"passed": 0, "failed": 0, "skipped": 0})
                check_counts[chk.name][chk.status] += 1

        needs_review_flags.append(needs_review)
        has_error_flags.append(
            pred is None
            or h_metrics.fp > 0
            or h_metrics.fn > 0
            or li_metrics.fp > 0
            or li_metrics.fn > 0
        )

    per_field_scores: dict[str, FieldScore] = {}
    for field, acc in per_field_accum.items():
        tp_f, fp_f, fn_f = int(acc[0]), int(acc[1]), int(acc[2])
        p_f, r_f, f1_f = _prf(tp_f, fp_f, fn_f)
        per_field_scores[field] = FieldScore(
            tp=tp_f,
            fp=fp_f,
            fn=fn_f,
            precision=p_f,
            recall=r_f,
            f1=f1_f,
            anls_sum=float(acc[3]),
            anls_count=int(acc[4]),
        )

    h_p, h_r, h_f1 = _prf(header_tp, header_fp, header_fn)
    h_mean_anls = header_anls_sum / header_anls_count if header_anls_count > 0 else 1.0
    li_p, li_r, li_f1 = _prf(line_tp, line_fp, line_fn)

    latency_median: float | None = None
    latency_p95: float | None = None
    if latencies_ms is not None:
        summary = compute_latency_summary(latencies_ms)
        latency_median = summary["median_ms"]
        latency_p95 = summary["p95_ms"]

    return EvaluationReport(
        num_samples=n,
        raw_json_valid_rate=raw_valid_count / n if n > 0 else 0.0,
        repaired_json_valid_rate=repaired_valid_count / n if n > 0 else 0.0,
        header=HeaderMetrics(
            tp=header_tp,
            fp=header_fp,
            fn=header_fn,
            precision=h_p,
            recall=h_r,
            f1=h_f1,
            mean_anls=h_mean_anls,
            per_field=per_field_scores,
        ),
        line_items=LineItemMetrics(
            tp=line_tp,
            fp=line_fp,
            fn=line_fn,
            precision=li_p,
            recall=li_r,
            f1=li_f1,
            matched_pairs=(),
        ),
        reconciliation_pass_rate=reconciliation_pass_count / n if n > 0 else 0.0,
        check_counts=check_counts,
        error_catch=error_catch_metrics(needs_review_flags, has_error_flags),
        latency_median_ms=latency_median,
        latency_p95_ms=latency_p95,
    )
