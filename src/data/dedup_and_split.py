"""Deterministic template-based splitter and two-layer leakage guard."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image

from src.data.preprocess import normalize_image

DEFAULT_SEED = 42
DEFAULT_PHASH_THRESHOLD = 2
DEFAULT_TEST_SEEN_RATIO = 0.10
CORE_SPLITS: tuple[str, ...] = ("train", "val", "test_seen", "test_unseen")
VALID_SPLITS: tuple[str, ...] = (*CORE_SPLITS, "test_unseen_real")

_DISJOINT_PAIRS: tuple[tuple[str, str], ...] = (
    ("train", "val"),
    ("train", "test_unseen"),
    ("train", "test_unseen_real"),
    ("val", "test_unseen"),
    ("val", "test_unseen_real"),
)
_POPCOUNT_LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_PHASH_CHUNK_SIZE = 256


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from ``path``, failing loudly if missing."""
    if not path.is_file():
        raise FileNotFoundError(f"Expected JSONL file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> Path:
    """Write ``records`` as UTF-8 JSONL to ``path``, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def _layout_key(record: Mapping[str, Any]) -> str:
    value = record.get("template_id") or record.get("cluster_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Record {record.get('id')!r} is missing a non-empty 'template_id' or 'cluster_id'."
        )
    return value


def _resolve_template_counts(
    n_templates: int,
    train_templates: int | None,
    val_templates: int | None,
    test_unseen_templates: int | None,
) -> tuple[int, int, int]:
    provided = (train_templates, val_templates, test_unseen_templates)
    if all(count is None for count in provided):
        if n_templates < 3:
            raise ValueError(f"Need at least 3 unique templates to split, got {n_templates}.")
        n_val = max(1, round(n_templates * 0.10))
        n_unseen = max(1, round(n_templates * 0.20))
        n_train = n_templates - n_val - n_unseen
        if n_train < 1:
            raise ValueError(
                f"Cannot derive valid train/val/test_unseen counts from {n_templates} templates."
            )
        return n_train, n_val, n_unseen

    if any(count is None for count in provided):
        raise ValueError(
            "All three of train_templates, val_templates, and test_unseen_templates "
            "must be provided together."
        )

    assert train_templates is not None
    assert val_templates is not None
    assert test_unseen_templates is not None

    if train_templates < 1 or val_templates < 0 or test_unseen_templates < 1:
        raise ValueError(
            "Expected train_templates >= 1, val_templates >= 0, and test_unseen_templates >= 1."
        )
    if train_templates + val_templates + test_unseen_templates != n_templates:
        raise ValueError(
            f"Explicit template counts must sum to {n_templates}, "
            f"got {train_templates + val_templates + test_unseen_templates}."
        )
    return train_templates, val_templates, test_unseen_templates


def split_records_by_template(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    train_templates: int | None = None,
    val_templates: int | None = None,
    test_unseen_templates: int | None = None,
    test_seen_ratio: float = DEFAULT_TEST_SEEN_RATIO,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically split canonical records by ``template_id`` / ``cluster_id``."""
    if not records:
        raise ValueError("records must be non-empty.")
    if not (0.0 <= test_seen_ratio < 1.0):
        raise ValueError(f"test_seen_ratio must be in [0.0, 1.0), got {test_seen_ratio}.")

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    for record in records:
        rec_id = record.get("id")
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError(f"Record is missing a non-empty string 'id': {record!r}")
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record id detected: {rec_id!r}")
        seen_ids.add(rec_id)
        grouped[_layout_key(record)].append(record)

    unique_templates = sorted(grouped.keys())
    n_train, n_val, _n_unseen = _resolve_template_counts(
        len(unique_templates),
        train_templates,
        val_templates,
        test_unseen_templates,
    )

    rng = random.Random(seed)
    shuffled_templates = list(unique_templates)
    rng.shuffle(shuffled_templates)

    train_tpls = sorted(shuffled_templates[:n_train])
    val_tpls = sorted(shuffled_templates[n_train : n_train + n_val])
    unseen_tpls = sorted(shuffled_templates[n_train + n_val :])

    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in CORE_SPLITS}

    for tpl in train_tpls:
        ordered = sorted(grouped[tpl], key=lambda rec: str(rec["id"]))
        rng.shuffle(ordered)
        if len(ordered) >= 2 and test_seen_ratio > 0:
            n_seen = min(len(ordered) - 1, max(1, round(len(ordered) * test_seen_ratio)))
        else:
            n_seen = 0
        for rec in ordered[:n_seen]:
            splits["test_seen"].append({**rec, "split": "test_seen"})
        for rec in ordered[n_seen:]:
            splits["train"].append({**rec, "split": "train"})

    for tpl in val_tpls:
        for rec in sorted(grouped[tpl], key=lambda rec: str(rec["id"])):
            splits["val"].append({**rec, "split": "val"})

    for tpl in unseen_tpls:
        for rec in sorted(grouped[tpl], key=lambda rec: str(rec["id"])):
            splits["test_unseen"].append({**rec, "split": "test_unseen"})

    return splits


def assert_template_disjoint(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    """Assert zero ``template_id`` / ``cluster_id`` overlap across disjoint split pairs."""
    layout_sets: dict[str, set[str]] = {}
    checked_names = {name for pair in _DISJOINT_PAIRS for name in pair}
    for name in checked_names:
        items = splits.get(name)
        if not items:
            continue
        layout_sets[name] = {_layout_key(rec) for rec in items}

    for left, right in _DISJOINT_PAIRS:
        left_set = layout_sets.get(left)
        right_set = layout_sets.get(right)
        if not left_set or not right_set:
            continue
        overlap = sorted(left_set & right_set)
        if overlap:
            raise AssertionError(
                f"Template/cluster leakage detected between {left!r} and {right!r}: {overlap}"
            )


def compute_phash(image_path: Path | str, *, hash_size: int = 8) -> imagehash.ImageHash:
    """Compute perceptual hash (``phash``) for an image file after RGB/EXIF normalization."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found for phash computation: {path}")
    with Image.open(path) as img:
        normalized = normalize_image(img)
        return imagehash.phash(normalized, hash_size=hash_size)


def _resolve_image_path(image_path: str | Path, base_dir: Path | None) -> Path:
    path = Path(image_path)
    if base_dir is not None and not path.is_absolute():
        return base_dir / path
    return path


def _pack_hashes(hashes: Sequence[imagehash.ImageHash]) -> np.ndarray:
    matrix = np.stack([h.hash.astype(np.uint8).ravel() for h in hashes], axis=0)
    return np.packbits(matrix, axis=1)


def _eval_split_names(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    ordered: list[str] = []
    for name in ("val", "test_seen", "test_unseen", "test_unseen_real"):
        if splits.get(name):
            ordered.append(name)
    for name in sorted(splits.keys()):
        if name.startswith("test_") and name not in ordered and splits.get(name):
            ordered.append(name)
    return ordered


def _compute_packed_hashes(
    records: Sequence[Mapping[str, Any]],
    cache: dict[Path, imagehash.ImageHash],
    *,
    hash_size: int,
    base_dir: Path | None,
) -> np.ndarray:
    hashes: list[imagehash.ImageHash] = []
    for record in records:
        resolved = _resolve_image_path(record["image_path"], base_dir)
        if resolved not in cache:
            cache[resolved] = compute_phash(resolved, hash_size=hash_size)
        hashes.append(cache[resolved])
    return _pack_hashes(hashes)


def _compute_sha256(image_path: Path | str) -> str:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found for SHA-256 computation: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_sha256_list(
    records: Sequence[Mapping[str, Any]],
    sha_cache: dict[Path, str],
    *,
    base_dir: Path | None,
) -> list[str]:
    digests: list[str] = []
    for record in records:
        resolved = _resolve_image_path(record["image_path"], base_dir)
        if resolved not in sha_cache:
            sha_cache[resolved] = _compute_sha256(resolved)
        digests.append(sha_cache[resolved])
    return digests


def _disjoint_phash_eval_names(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    return [name for name in _eval_split_names(splits) if name != "test_seen"]


def assert_phash_no_leakage(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    max_hamming_distance: int = DEFAULT_PHASH_THRESHOLD,
    hash_size: int = 8,
    base_dir: Path | None = None,
    _phash_cache: dict[Path, imagehash.ImageHash] | None = None,
    _sha_cache: dict[Path, str] | None = None,
) -> None:
    """Assert zero exact-byte leakage to all eval splits and pHash leakage to disjoint splits."""
    if max_hamming_distance < 0:
        raise ValueError(f"max_hamming_distance must be >= 0, got {max_hamming_distance}.")

    train_records = splits.get("train")
    if not train_records:
        return

    eval_split_names = _eval_split_names(splits)
    if not eval_split_names:
        return

    sha_cache = _sha_cache if _sha_cache is not None else {}
    train_shas = _compute_sha256_list(train_records, sha_cache, base_dir=base_dir)
    train_sha_to_idx: dict[str, int] = {}
    for idx, digest in enumerate(train_shas):
        train_sha_to_idx.setdefault(digest, idx)

    for eval_name in eval_split_names:
        eval_records = splits[eval_name]
        eval_shas = _compute_sha256_list(eval_records, sha_cache, base_dir=base_dir)
        for ev_idx, digest in enumerate(eval_shas):
            tr_idx = train_sha_to_idx.get(digest)
            if tr_idx is not None:
                train_id = train_records[tr_idx].get("id")
                eval_id = eval_records[ev_idx].get("id")
                raise AssertionError(
                    f"Exact image duplicate leakage detected: train record {train_id!r} "
                    f"matches {eval_name!r} record {eval_id!r} (distance=0, sha256 match)."
                )

    disjoint_names = _disjoint_phash_eval_names(splits)
    if not disjoint_names:
        return

    cache = _phash_cache if _phash_cache is not None else {}
    train_packed = _compute_packed_hashes(
        train_records, cache, hash_size=hash_size, base_dir=base_dir
    )

    for eval_name in disjoint_names:
        eval_records = splits[eval_name]
        eval_packed = _compute_packed_hashes(
            eval_records, cache, hash_size=hash_size, base_dir=base_dir
        )

        for start in range(0, len(eval_records), _PHASH_CHUNK_SIZE):
            end = min(start + _PHASH_CHUNK_SIZE, len(eval_records))
            xor_bytes = np.bitwise_xor(
                train_packed[:, np.newaxis, :], eval_packed[np.newaxis, start:end, :]
            )
            distances = _POPCOUNT_LUT[xor_bytes].sum(axis=2)
            train_hits, eval_hits = np.nonzero(distances <= max_hamming_distance)
            if train_hits.size > 0:
                tr_idx = int(train_hits[0])
                ev_offset = int(eval_hits[0])
                dist = int(distances[tr_idx, ev_offset])
                train_id = train_records[tr_idx].get("id")
                eval_id = eval_records[start + ev_offset].get("id")
                raise AssertionError(
                    f"Perceptual hash leakage detected: train record {train_id!r} "
                    f"matches {eval_name!r} record {eval_id!r} "
                    f"(distance={dist} <= {max_hamming_distance})."
                )


def prune_train_phash_duplicates(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    max_hamming_distance: int = DEFAULT_PHASH_THRESHOLD,
    hash_size: int = 8,
    base_dir: Path | None = None,
    _phash_cache: dict[Path, imagehash.ImageHash] | None = None,
    _sha_cache: dict[Path, str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Drop ``train`` records matching any eval SHA-256 or layout-disjoint eval ``pHash``."""
    if max_hamming_distance < 0:
        raise ValueError(f"max_hamming_distance must be >= 0, got {max_hamming_distance}.")

    copied: dict[str, list[dict[str, Any]]] = {
        name: [dict(rec) for rec in items] for name, items in splits.items()
    }
    train_records = copied.get("train")
    if not train_records:
        return copied, []

    eval_split_names = _eval_split_names(copied)
    if not eval_split_names:
        return copied, []

    sha_cache = _sha_cache if _sha_cache is not None else {}
    train_shas = _compute_sha256_list(train_records, sha_cache, base_dir=base_dir)
    flagged_indices: set[int] = set()

    eval_sha_set: set[str] = set()
    for eval_name in eval_split_names:
        eval_sha_set.update(_compute_sha256_list(copied[eval_name], sha_cache, base_dir=base_dir))
    for tr_idx, digest in enumerate(train_shas):
        if digest in eval_sha_set:
            flagged_indices.add(tr_idx)

    disjoint_names = _disjoint_phash_eval_names(copied)
    if disjoint_names:
        cache = _phash_cache if _phash_cache is not None else {}
        train_packed = _compute_packed_hashes(
            train_records, cache, hash_size=hash_size, base_dir=base_dir
        )
        for eval_name in disjoint_names:
            eval_records = copied[eval_name]
            eval_packed = _compute_packed_hashes(
                eval_records, cache, hash_size=hash_size, base_dir=base_dir
            )
            for start in range(0, len(eval_records), _PHASH_CHUNK_SIZE):
                end = min(start + _PHASH_CHUNK_SIZE, len(eval_records))
                xor_bytes = np.bitwise_xor(
                    train_packed[:, np.newaxis, :], eval_packed[np.newaxis, start:end, :]
                )
                distances = _POPCOUNT_LUT[xor_bytes].sum(axis=2)
                train_hits, _ = np.nonzero(distances <= max_hamming_distance)
                for tr_idx in train_hits.tolist():
                    flagged_indices.add(int(tr_idx))

    kept = [rec for idx, rec in enumerate(train_records) if idx not in flagged_indices]
    removed = [rec for idx, rec in enumerate(train_records) if idx in flagged_indices]
    copied["train"] = kept
    return copied, removed


def verify_no_leakage(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    max_hamming_distance: int = DEFAULT_PHASH_THRESHOLD,
    hash_size: int = 8,
    base_dir: Path | None = None,
    _phash_cache: dict[Path, imagehash.ImageHash] | None = None,
    _sha_cache: dict[Path, str] | None = None,
) -> None:
    """Run both template-disjoint and exact/perceptual-hash leakage assertions."""
    assert_template_disjoint(splits)
    assert_phash_no_leakage(
        splits,
        max_hamming_distance=max_hamming_distance,
        hash_size=hash_size,
        base_dir=base_dir,
        _phash_cache=_phash_cache,
        _sha_cache=_sha_cache,
    )


def _cap_per_template(
    records: Sequence[dict[str, Any]],
    max_per_template: int,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    if max_per_template < 1:
        raise ValueError(f"max_per_template must be >= 1, got {max_per_template}.")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[_layout_key(rec)].append(rec)

    rng = random.Random(seed)
    capped: list[dict[str, Any]] = []
    for tpl in sorted(grouped.keys()):
        bucket = sorted(grouped[tpl], key=lambda rec: str(rec["id"]))
        rng.shuffle(bucket)
        capped.extend(bucket[:max_per_template])
    return capped


def _cap_stratified_total(
    records: Sequence[dict[str, Any]],
    max_total: int,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    if max_total < 1:
        raise ValueError(f"max_total must be >= 1, got {max_total}.")
    if len(records) <= max_total:
        return list(records)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[_layout_key(rec)].append(rec)

    rng = random.Random(seed)
    tpl_order = sorted(grouped.keys())
    buckets: dict[str, list[dict[str, Any]]] = {}
    for tpl in tpl_order:
        bucket = sorted(grouped[tpl], key=lambda rec: str(rec["id"]))
        rng.shuffle(bucket)
        buckets[tpl] = bucket

    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < max_total:
        progressed = False
        for tpl in tpl_order:
            if idx < len(buckets[tpl]):
                selected.append(buckets[tpl][idx])
                progressed = True
                if len(selected) == max_total:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _build_merged_splits(
    fatura_records: Sequence[Mapping[str, Any]],
    *,
    docile_records: Sequence[Mapping[str, Any]] | None,
    seed: int,
    test_seen_ratio: float,
    train_templates: int | None,
    val_templates: int | None,
    test_unseen_templates: int | None,
    max_fatura_train_per_template: int | None,
    max_fatura_val: int | None,
    max_fatura_test_unseen: int | None,
) -> dict[str, list[dict[str, Any]]]:
    splits = split_records_by_template(
        fatura_records,
        seed=seed,
        train_templates=train_templates,
        val_templates=val_templates,
        test_unseen_templates=test_unseen_templates,
        test_seen_ratio=test_seen_ratio,
    )

    if max_fatura_train_per_template is not None:
        splits["train"] = _cap_per_template(
            splits["train"], max_fatura_train_per_template, seed=seed
        )
    if max_fatura_val is not None:
        splits["val"] = _cap_stratified_total(splits["val"], max_fatura_val, seed=seed)
    if max_fatura_test_unseen is not None:
        splits["test_unseen"] = _cap_stratified_total(
            splits["test_unseen"], max_fatura_test_unseen, seed=seed
        )

    if docile_records:
        allowed_docile_splits = {"train", "val", "test_unseen_real"}
        for rec in docile_records:
            target_split = rec.get("split") or "test_unseen_real"
            if target_split not in allowed_docile_splits:
                raise ValueError(
                    f"Unsupported DocILE split {target_split!r} for record {rec.get('id')!r}. "
                    f"Allowed: {sorted(allowed_docile_splits)}"
                )
            splits.setdefault(target_split, []).append({**rec, "split": target_split})
    return splits


def dedup_and_split_records(
    fatura_records: Sequence[Mapping[str, Any]],
    *,
    docile_records: Sequence[Mapping[str, Any]] | None = None,
    seed: int = DEFAULT_SEED,
    test_seen_ratio: float = DEFAULT_TEST_SEEN_RATIO,
    train_templates: int | None = None,
    val_templates: int | None = None,
    test_unseen_templates: int | None = None,
    max_fatura_train_per_template: int | None = None,
    max_fatura_val: int | None = None,
    max_fatura_test_unseen: int | None = None,
    prune_train_phash_dups: bool = False,
    max_hamming_distance: int = DEFAULT_PHASH_THRESHOLD,
    hash_size: int = 8,
    base_dir: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Split ``FATURA2`` records, optionally cap/merge ``DocILE``, and verify zero leakage."""
    splits = _build_merged_splits(
        fatura_records,
        docile_records=docile_records,
        seed=seed,
        test_seen_ratio=test_seen_ratio,
        train_templates=train_templates,
        val_templates=val_templates,
        test_unseen_templates=test_unseen_templates,
        max_fatura_train_per_template=max_fatura_train_per_template,
        max_fatura_val=max_fatura_val,
        max_fatura_test_unseen=max_fatura_test_unseen,
    )

    phash_cache: dict[Path, imagehash.ImageHash] = {}
    sha_cache: dict[Path, str] = {}
    assert_template_disjoint(splits)
    if prune_train_phash_dups:
        splits, _removed = prune_train_phash_duplicates(
            splits,
            max_hamming_distance=max_hamming_distance,
            hash_size=hash_size,
            base_dir=base_dir,
            _phash_cache=phash_cache,
            _sha_cache=sha_cache,
        )

    verify_no_leakage(
        splits,
        max_hamming_distance=max_hamming_distance,
        hash_size=hash_size,
        base_dir=base_dir,
        _phash_cache=phash_cache,
        _sha_cache=sha_cache,
    )
    return splits


def write_splits(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    output_dir: Path,
) -> dict[str, Path]:
    """Write core split JSONLs (and ``test_unseen_real.jsonl`` when present and non-empty)."""
    written: dict[str, Path] = {}
    for split_name in CORE_SPLITS:
        written[split_name] = write_jsonl(
            output_dir / f"{split_name}.jsonl", splits.get(split_name, [])
        )
    real_records = splits.get("test_unseen_real")
    if real_records:
        written["test_unseen_real"] = write_jsonl(
            output_dir / "test_unseen_real.jsonl", real_records
        )
    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Split canonical invoice JSONLs by template and enforce two-layer leakage guard."
        )
    )
    parser.add_argument(
        "--fatura-input",
        type=Path,
        default=Path("data/processed/fatura2_canonical.jsonl"),
        help="Path to canonical FATURA2 JSONL file.",
    )
    parser.add_argument(
        "--docile-input",
        type=Path,
        default=None,
        help="Optional path to canonical DocILE JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to write split JSONL files.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument(
        "--test-seen-ratio",
        type=float,
        default=DEFAULT_TEST_SEEN_RATIO,
        help="Fraction of each train template held out into test_seen.",
    )
    parser.add_argument(
        "--max-fatura-train-per-template",
        type=int,
        default=None,
        help="Optional cap on FATURA2 train records per template.",
    )
    parser.add_argument(
        "--max-fatura-val",
        type=int,
        default=None,
        help="Optional stratified cap on total FATURA2 val records.",
    )
    parser.add_argument(
        "--max-fatura-test-unseen",
        type=int,
        default=None,
        help="Optional stratified cap on total FATURA2 test_unseen records.",
    )
    parser.add_argument(
        "--prune-train-phash-dups",
        action="store_true",
        help="Drop offending train records matching val/test_* within phash threshold.",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=DEFAULT_PHASH_THRESHOLD,
        help="Maximum phash Hamming distance treated as leakage.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    """CLI entrypoint for deterministic splitting and leakage verification."""
    args = _build_parser().parse_args(argv)
    fatura_records = read_jsonl(args.fatura_input)

    docile_records: list[dict[str, Any]] | None = None
    if args.docile_input is not None:
        docile_records = read_jsonl(args.docile_input)
    else:
        default_docile = Path("data/processed/docile_canonical.jsonl")
        if default_docile.is_file():
            docile_records = read_jsonl(default_docile)

    if args.prune_train_phash_dups:
        splits = _build_merged_splits(
            fatura_records,
            docile_records=docile_records,
            seed=args.seed,
            test_seen_ratio=args.test_seen_ratio,
            train_templates=None,
            val_templates=None,
            test_unseen_templates=None,
            max_fatura_train_per_template=args.max_fatura_train_per_template,
            max_fatura_val=args.max_fatura_val,
            max_fatura_test_unseen=args.max_fatura_test_unseen,
        )
        phash_cache: dict[Path, imagehash.ImageHash] = {}
        sha_cache: dict[Path, str] = {}
        assert_template_disjoint(splits)
        splits, removed = prune_train_phash_duplicates(
            splits,
            max_hamming_distance=args.phash_threshold,
            _phash_cache=phash_cache,
            _sha_cache=sha_cache,
        )
        if removed:
            removed_ids = [str(rec.get("id")) for rec in removed]
            print(f"Pruned {len(removed)} train pHash duplicate(s): {removed_ids}")
        verify_no_leakage(
            splits,
            max_hamming_distance=args.phash_threshold,
            _phash_cache=phash_cache,
            _sha_cache=sha_cache,
        )
    else:
        splits = dedup_and_split_records(
            fatura_records,
            docile_records=docile_records,
            seed=args.seed,
            test_seen_ratio=args.test_seen_ratio,
            max_fatura_train_per_template=args.max_fatura_train_per_template,
            max_fatura_val=args.max_fatura_val,
            max_fatura_test_unseen=args.max_fatura_test_unseen,
            max_hamming_distance=args.phash_threshold,
        )

    written = write_splits(splits, args.output_dir)
    summary = ", ".join(f"{name}={len(splits.get(name, []))}" for name in written)
    print(f"Verified zero leakage and wrote splits: {summary}")
    return written


if __name__ == "__main__":
    main()
