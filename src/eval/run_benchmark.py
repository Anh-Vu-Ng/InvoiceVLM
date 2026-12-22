"""Resumable benchmark runner with per-sample JSONL caching and report export."""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from src.api.inference import InvoiceInferenceBackend, create_backend
from src.data.dedup_and_split import read_jsonl
from src.data.preprocess import normalize_image
from src.eval.metrics import CHECK_NAMES, HEADER_FIELDS, evaluate_predictions
from src.schemas.invoice import InvoiceExtraction
from src.validation.reconciler import DEFAULT_TOLERANCE

DEFAULT_CONFIG_PATH = Path("configs/eval_config.yaml")
DEFAULT_SEED = 42


def _load_dotenv(dotenv_path: Path = Path(".env")) -> None:
    """Load key=value pairs from ``dotenv_path`` into ``os.environ`` without overwriting."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        clean_key = key.strip()
        if not clean_key:
            continue
        clean_value = value.strip().strip('"').strip("'")
        os.environ.setdefault(clean_key, clean_value)


def load_eval_config(config_path: Path) -> dict[str, Any]:
    """Load YAML evaluation configuration, failing loudly if missing or malformed."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Evaluation config not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}.")
    return loaded


def _parse_reconciliation_tolerances(
    config: Mapping[str, Any],
) -> tuple[dict[str, Decimal] | None, Decimal]:
    section = config.get("reconciliation") or {}
    default_tol = Decimal(str(section.get("default_tolerance", DEFAULT_TOLERANCE)))
    raw_map = section.get("currency_tolerances")
    if isinstance(raw_map, Mapping):
        currency_tols = {str(code).upper(): Decimal(str(val)) for code, val in raw_map.items()}
        return currency_tols, default_tol
    return None, default_tol


def stratified_limit_records(
    records: Sequence[dict[str, Any]],
    limit: int | None,
    *,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Select up to ``limit`` records using deterministic round-robin layout stratification."""
    if limit is None or limit >= len(records):
        return list(records)
    if limit < 1:
        raise ValueError(f"limit must be >= 1 when provided, got {limit}.")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = str(rec.get("template_id") or rec.get("cluster_id") or "default")
        grouped[key].append(rec)

    rng = random.Random(seed)
    layout_order = sorted(grouped.keys())
    buckets: dict[str, list[dict[str, Any]]] = {}
    for layout in layout_order:
        bucket = sorted(grouped[layout], key=lambda item: str(item.get("id", "")))
        rng.shuffle(bucket)
        buckets[layout] = bucket

    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        progressed = False
        for layout in layout_order:
            if idx < len(buckets[layout]):
                selected.append(buckets[layout][idx])
                progressed = True
                if len(selected) == limit:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def load_prediction_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load cached raw predictions keyed by record ``id``."""
    if not cache_path.is_file():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            entry = json.loads(stripped)
            rec_id = entry.get("id")
            if isinstance(rec_id, str) and rec_id:
                cache[rec_id] = entry
    return cache


def append_prediction_cache(cache_path: Path, entry: Mapping[str, Any]) -> None:
    """Append a single raw prediction entry to JSONL cache and flush immediately."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        handle.flush()


def run_split_benchmark(
    split_name: str,
    records: Sequence[dict[str, Any]],
    backend: InvoiceInferenceBackend,
    *,
    cache_path: Path | None = None,
    use_cache: bool = True,
    currency_tolerances: dict[str, Decimal] | None = None,
    default_tolerance: Decimal = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Run (or resume from cache) evaluation on a single dataset split."""
    cache = load_prediction_cache(cache_path) if (use_cache and cache_path is not None) else {}
    raw_texts: list[str] = []
    ground_truths: list[InvoiceExtraction] = []
    latencies_ms: list[float] = []
    observed_versions: set[str] = set()
    sources: Counter[str] = Counter()
    cache_hits = 0
    fresh_calls = 0

    total = len(records)
    for idx, rec in enumerate(records, start=1):
        rec_id = str(rec["id"])
        sources[str(rec.get("source", "unknown"))] += 1
        ground_truths.append(InvoiceExtraction.model_validate(rec["target_json"]))

        cached = cache.get(rec_id)
        if cached is not None:
            cache_hits += 1
            entry = cached
        else:
            image_path = Path(str(rec["image_path"]))
            if not image_path.is_file():
                raise FileNotFoundError(f"Invoice image not found for {rec_id!r}: {image_path}")
            with Image.open(image_path) as img:
                norm_img = normalize_image(img).copy()
            prediction = backend.extract_page_raw(norm_img)
            print(
                f"[{split_name} {idx}/{total}] {rec_id} | "
                f"{prediction.latency_ms / 1000:.1f}s | chars={len(prediction.raw_text)}",
                flush=True,
            )
            entry = {
                "id": rec_id,
                "split": split_name,
                "source": str(rec.get("source", "unknown")),
                "template_id": str(rec.get("template_id") or rec.get("cluster_id") or ""),
                "backend": prediction.backend,
                "model_name": prediction.model_name,
                "model_version": prediction.model_version,
                "latency_ms": prediction.latency_ms,
                "raw_text": prediction.raw_text,
            }
            if cache_path is not None and use_cache:
                append_prediction_cache(cache_path, entry)
            cache[rec_id] = entry
            fresh_calls += 1

        raw_texts.append(str(entry["raw_text"]))
        latencies_ms.append(float(entry.get("latency_ms", 0.0)))
        version = entry.get("model_version")
        if isinstance(version, str) and version.strip():
            observed_versions.add(version.strip())

    report = evaluate_predictions(
        raw_texts,
        ground_truths,
        currency_tolerances=currency_tolerances,
        default_tolerance=default_tolerance,
        latencies_ms=latencies_ms,
    )
    return {
        "split": split_name,
        "n": len(records),
        "sources": dict(sources),
        "backend": backend.backend_name,
        "model_name": backend.model_name,
        "model_versions": sorted(observed_versions),
        "cache_hits": cache_hits,
        "fresh_calls": fresh_calls,
        "metrics": report.to_dict(),
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_markdown_report(run_summary: Mapping[str, Any]) -> str:
    """Render a GFM Markdown benchmark summary from ``run_benchmark()`` output."""
    splits: list[Mapping[str, Any]] = list(run_summary.get("splits", ()))
    all_versions = sorted(
        {
            str(ver)
            for item in splits
            for ver in (item.get("model_versions") or ())
            if str(ver).strip()
        }
    )
    versions_text = ", ".join(f"`{ver}`" for ver in all_versions) if all_versions else "n/a"
    limit_text = str(run_summary["limit"]) if run_summary.get("limit") is not None else "full"

    lines: list[str] = [
        f"# Benchmark Results — `{run_summary['run_name']}`",
        "",
        f"- **Backend:** `{run_summary['backend']}`",
        f"- **Model:** `{run_summary['model_name']}`",
        f"- **Served `model_version`(s):** {versions_text}",
        f"- **Seed:** `{run_summary['seed']}` | **Limit per split:** `{limit_text}`",
        "",
        "## Split Summary",
        "",
        "| Split | n | Raw JSON | Repaired JSON | Header F1 | Header ANLS | Line-Item F1 | "
        "Recon Pass | Error-Catch P / R | Latency (med / p95 ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for item in splits:
        m = item["metrics"]
        ec = m["error_catch"]
        med = m["latency_median_ms"]
        p95 = m["latency_p95_ms"]
        lat_text = f"{med:.1f} / {p95:.1f}" if med is not None and p95 is not None else "n/a"
        lines.append(
            f"| `{item['split']}` | {item['n']} | {_pct(m['raw_json_valid_rate'])} | "
            f"{_pct(m['repaired_json_valid_rate'])} | {m['header']['f1']:.4f} | "
            f"{m['header']['mean_anls']:.4f} | {m['line_items']['f1']:.4f} | "
            f"{_pct(m['reconciliation_pass_rate'])} | "
            f"{_pct(ec['precision'])} / {_pct(ec['recall'])} | {lat_text} |"
        )

    lines.extend(
        [
            "",
            "> **Note (Option 1 dataset caveat):** `total_balance_check` and Reconciliation "
            "Ablation (`needs_review`) are valid on `DocILE` (`test_unseen_real`). On `FATURA2` "
            "(`test_seen`, `test_unseen`), upstream synthetic `TOTAL` values contradict "
            "`subtotal + tax - discount` on the rendered images (`0/501` pass), so report only "
            "extraction metrics, `line_sum_check`, and `line_math_check` for `FATURA2`.",
            "",
            "## Reconciliation Checks & `needs_review` Confusion Matrix",
            "",
            "| Split | `line_sum_check` (P/F/S) | `total_balance_check` (P/F/S) | "
            "`line_math_check` (P/F/S) | TP | FP | FN | TN | Flagged |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for item in splits:
        m = item["metrics"]
        cc = m["check_counts"]
        ec = m["error_catch"]
        check_cells = []
        for cname in CHECK_NAMES:
            c = cc.get(cname, {"passed": 0, "failed": 0, "skipped": 0})
            check_cells.append(f"{c['passed']}/{c['failed']}/{c['skipped']}")
        lines.append(
            f"| `{item['split']}` | {check_cells[0]} | {check_cells[1]} | {check_cells[2]} | "
            f"{ec['tp']} | {ec['fp']} | {ec['fn']} | {ec['tn']} | {_pct(ec['flagged_rate'])} |"
        )

    if splits:
        split_headers = " | ".join(f"`{item['split']}`" for item in splits)
        sep_cols = " | ".join(":---:" for _ in splits)
        lines.extend(
            [
                "",
                "## Per-Field Header F1",
                "",
                f"| Field | {split_headers} |",
                f"| :--- | {sep_cols} |",
            ]
        )
        for field in HEADER_FIELDS:
            scores = " | ".join(
                f"{item['metrics']['header']['per_field'][field]['f1']:.4f}" for item in splits
            )
            lines.append(f"| `{field}` | {scores} |")

    lines.append("")
    return "\n".join(lines)


def _default_run_name(backend_name: str, adapter_path: str | None) -> str:
    if backend_name == "hf_qlora":
        suffix = Path(adapter_path).name if adapter_path else "zero_shot"
        return f"hf_qlora_{suffix}"
    return backend_name


def _resolve_output_paths(
    config: Mapping[str, Any],
    backend_name: str,
    run_name: str,
    output_json: Path | None,
    output_markdown: Path | None,
) -> tuple[Path, Path]:
    if backend_name == "mock_demo":
        default_dir = Path("outputs/reports")
        json_path = output_json or (default_dir / f"{run_name}.json")
        md_path = output_markdown or (default_dir / f"{run_name}.md")
        return json_path, md_path

    reports_cfg = config.get("reports") or {}
    default_md = Path(str(reports_cfg.get("benchmark_markdown", "reports/benchmark_results.md")))
    json_path = output_json or (Path("reports") / f"{run_name}.json")
    md_path = output_markdown or default_md
    return json_path, md_path


def _resolve_cache_dir(
    config: Mapping[str, Any],
    backend_name: str,
    cache_dir_override: Path | None,
) -> Path:
    if cache_dir_override is not None:
        return cache_dir_override
    section = config.get(backend_name) or {}
    raw_dir = section.get("cache_dir") if isinstance(section, Mapping) else None
    if raw_dir:
        return Path(str(raw_dir))
    return Path("outputs/eval_cache") / backend_name


def run_benchmark(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    backend_name: str | None = None,
    split_names: Sequence[str] | None = None,
    limit: int | None = None,
    adapter_path: str | None = None,
    run_name: str | None = None,
    cache_dir: Path | None = None,
    output_json: Path | None = None,
    output_markdown: Path | None = None,
    use_cache: bool = True,
    backend_instance: InvoiceInferenceBackend | None = None,
) -> dict[str, Any]:
    """Execute benchmark across configured splits and export JSON + Markdown reports."""
    config = load_eval_config(config_path)
    seed = int(config.get("seed", DEFAULT_SEED))
    resolved_backend_name = backend_name or str(config.get("backend", "mock_demo"))
    resolved_run_name = run_name or _default_run_name(resolved_backend_name, adapter_path)

    if backend_instance is not None:
        backend = backend_instance
    else:
        overrides: dict[str, Any] = {}
        if resolved_backend_name == "hf_qlora" and adapter_path is not None:
            overrides["adapter_path"] = adapter_path
        backend = create_backend(resolved_backend_name, config, **overrides)

    splits_cfg = config.get("splits") or {}
    if not isinstance(splits_cfg, Mapping) or not splits_cfg:
        raise ValueError(f"No splits configured in {config_path}.")

    explicit_splits = split_names is not None
    requested = list(split_names) if split_names is not None else list(splits_cfg.keys())
    currency_tols, default_tol = _parse_reconciliation_tolerances(config)
    resolved_cache_dir = _resolve_cache_dir(config, backend.backend_name, cache_dir)

    split_results: list[dict[str, Any]] = []
    for name in requested:
        if name not in splits_cfg:
            raise ValueError(f"Unknown split {name!r}. Available: {sorted(splits_cfg.keys())}")
        split_path = Path(str(splits_cfg[name]))
        if not split_path.is_file():
            if explicit_splits:
                raise FileNotFoundError(f"Requested split file not found: {split_path}")
            print(f"Skipping missing configured split {name!r}: {split_path}")
            continue

        records = read_jsonl(split_path)
        selected = stratified_limit_records(records, limit, seed=seed)
        cache_path = resolved_cache_dir / f"{resolved_run_name}_{name}.jsonl"
        result = run_split_benchmark(
            name,
            selected,
            backend,
            cache_path=cache_path,
            use_cache=use_cache,
            currency_tolerances=currency_tols,
            default_tolerance=default_tol,
        )
        split_results.append(result)

    if not split_results:
        raise FileNotFoundError(f"No existing split JSONL files found from {config_path}.")

    summary: dict[str, Any] = {
        "run_name": resolved_run_name,
        "backend": backend.backend_name,
        "model_name": backend.model_name,
        "seed": seed,
        "limit": limit,
        "splits": split_results,
    }

    json_path, md_path = _resolve_output_paths(
        config, backend.backend_name, resolved_run_name, output_json, output_markdown
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")

    summary["output_json"] = json_path.as_posix()
    summary["output_markdown"] = md_path.as_posix()
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run InvoiceVLM-IDP evaluation benchmark with resumable JSONL caching."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to evaluation YAML config.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Override inference backend (mock_demo, gemini_free, hf_qlora).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Optional subset of configured split names to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional stratified sample limit per split.",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional LoRA adapter path when using hf_qlora.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Custom run identifier used for cache and report filenames.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override per-sample JSONL cache directory.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Override output JSON summary path.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Override output Markdown report path.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable reading and writing the per-sample JSONL cache.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for benchmark execution."""
    _load_dotenv()
    args = _build_parser().parse_args(argv)
    summary = run_benchmark(
        args.config,
        backend_name=args.backend,
        split_names=args.splits,
        limit=args.limit,
        adapter_path=args.adapter_path,
        run_name=args.run_name,
        cache_dir=args.cache_dir,
        output_json=args.output_json,
        output_markdown=args.output_markdown,
        use_cache=not args.no_cache,
    )
    print(
        f"Benchmark {summary['run_name']} complete "
        f"(splits={len(summary['splits'])}). "
        f"JSON: {summary['output_json']} | Markdown: {summary['output_markdown']}"
    )
    return summary


if __name__ == "__main__":
    main()
