"""Unit tests for the two-layer leakage guard and deterministic template splitter."""

from pathlib import Path

import imagehash
import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.data.dedup_and_split import (
    DEFAULT_PHASH_THRESHOLD,
    DEFAULT_SEED,
    assert_phash_no_leakage,
    assert_template_disjoint,
    compute_phash,
    dedup_and_split_records,
    main,
    prune_train_phash_duplicates,
    read_jsonl,
    split_records_by_template,
    verify_no_leakage,
    write_jsonl,
    write_splits,
)


def _make_pattern_image(seed: int, size: int = 128) -> Image.Image:
    """Create a deterministic structured block image with distinct DCT phash per seed."""
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    arr = np.repeat(np.repeat(grid, size // 8, axis=0), size // 8, axis=1)
    return Image.fromarray(arr, mode="RGB")


def _make_near_duplicate_image(base_img: Image.Image) -> tuple[Image.Image, int]:
    """Perturb base_img deterministically until 1 <= phash Hamming distance <= 2."""
    base_hash = imagehash.phash(base_img)
    base_arr = np.array(base_img, dtype=np.int16)
    w, h = base_img.size

    # Sweep small localized edits across intensities to hit a 1-2 bit DCT flip reliably.
    for box_size in (16, 24, 32, 48):
        for y in range(0, h - box_size + 1, 16):
            for x in range(0, w - box_size + 1, 16):
                for delta in (40, -40, 80, -80, 120, -120):
                    cand_arr = base_arr.copy()
                    cand_arr[y : y + box_size, x : x + box_size] = np.clip(
                        cand_arr[y : y + box_size, x : x + box_size] + delta, 0, 255
                    )
                    cand = Image.fromarray(cand_arr.astype(np.uint8), mode="RGB")
                    dist = int(base_hash - imagehash.phash(cand))
                    if 1 <= dist <= DEFAULT_PHASH_THRESHOLD:
                        return cand, dist

    # Fallback: draw thin horizontal/vertical bars.
    for offset in range(0, h, 8):
        cand = base_img.copy()
        draw = ImageDraw.Draw(cand)
        draw.rectangle([0, offset, w, offset + 4], fill=(0, 0, 0))
        dist = int(base_hash - imagehash.phash(cand))
        if 1 <= dist <= DEFAULT_PHASH_THRESHOLD:
            return cand, dist

    raise AssertionError("Failed to generate a near-duplicate image with phash distance in [1, 2].")


def _save_image(path: Path, image: Image.Image) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path


def _make_fatura_records(
    n_templates: int,
    samples_per_template: int = 4,
    *,
    image_paths: dict[str, Path] | None = None,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for t_idx in range(n_templates):
        tpl_id = f"tpl_{t_idx:02d}"
        for s_idx in range(samples_per_template):
            rec_id = f"fatura_{tpl_id}_{s_idx:03d}"
            img_path = (
                str(image_paths[rec_id])
                if image_paths and rec_id in image_paths
                else f"data/raw/fatura2/{rec_id}.png"
            )
            records.append(
                {
                    "id": rec_id,
                    "source": "fatura2",
                    "template_id": tpl_id,
                    "split": "unassigned",
                    "image_path": img_path,
                    "target_json": {"invoice_number": f"INV-{t_idx:02d}-{s_idx:03d}"},
                }
            )
    return records


class TestSplitRecordsByTemplate:
    def test_50_templates_produces_exact_35_5_10_split_and_test_seen(self) -> None:
        records = _make_fatura_records(50, samples_per_template=10)

        splits = split_records_by_template(records, seed=DEFAULT_SEED, test_seen_ratio=0.10)

        assert set(splits.keys()) == {"train", "val", "test_seen", "test_unseen"}
        train_tpls = {r["template_id"] for r in splits["train"]}
        val_tpls = {r["template_id"] for r in splits["val"]}
        seen_tpls = {r["template_id"] for r in splits["test_seen"]}
        unseen_tpls = {r["template_id"] for r in splits["test_unseen"]}

        assert len(train_tpls) == 35
        assert len(val_tpls) == 5
        assert len(unseen_tpls) == 10
        assert seen_tpls == train_tpls
        assert train_tpls.isdisjoint(val_tpls)
        assert train_tpls.isdisjoint(unseen_tpls)
        assert val_tpls.isdisjoint(unseen_tpls)

        assert len(splits["test_seen"]) == 35
        assert len(splits["train"]) == 315
        assert len(splits["val"]) == 50
        assert len(splits["test_unseen"]) == 100

        for split_name, items in splits.items():
            assert all(item["split"] == split_name for item in items)

        # Input dicts must not be mutated.
        assert all(r["split"] == "unassigned" for r in records)

    def test_split_is_deterministic_order_independent_and_seed_sensitive(self) -> None:
        records = _make_fatura_records(20, samples_per_template=5)
        reversed_records = list(reversed(records))

        s1 = split_records_by_template(records, seed=42)
        s2 = split_records_by_template(reversed_records, seed=42)
        s3 = split_records_by_template(records, seed=99)

        for name in ("train", "val", "test_seen", "test_unseen"):
            assert [r["id"] for r in s1[name]] == [r["id"] for r in s2[name]]

        assert {r["template_id"] for r in s1["test_unseen"]} != {
            r["template_id"] for r in s3["test_unseen"]
        }

    def test_small_template_count_and_explicit_counts(self) -> None:
        records = _make_fatura_records(10, samples_per_template=3)

        auto_splits = split_records_by_template(records, seed=42)
        assert len({r["template_id"] for r in auto_splits["train"]}) == 7
        assert len({r["template_id"] for r in auto_splits["val"]}) == 1
        assert len({r["template_id"] for r in auto_splits["test_unseen"]}) == 2

        explicit_splits = split_records_by_template(
            records,
            seed=42,
            train_templates=6,
            val_templates=2,
            test_unseen_templates=2,
            test_seen_ratio=0.0,
        )
        assert len({r["template_id"] for r in explicit_splits["train"]}) == 6
        assert len({r["template_id"] for r in explicit_splits["val"]}) == 2
        assert len({r["template_id"] for r in explicit_splits["test_unseen"]}) == 2
        assert explicit_splits["test_seen"] == []

    def test_rejects_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            split_records_by_template([])

        with pytest.raises(ValueError, match="test_seen_ratio"):
            split_records_by_template(_make_fatura_records(5), test_seen_ratio=1.0)

        with pytest.raises(ValueError, match="test_seen_ratio"):
            split_records_by_template(_make_fatura_records(5), test_seen_ratio=-0.1)

        with pytest.raises(ValueError, match="at least 3"):
            split_records_by_template(_make_fatura_records(2))

        missing_tpl = [{"id": "a", "image_path": "a.png", "target_json": {}}]
        with pytest.raises(ValueError, match="template_id|cluster_id"):
            split_records_by_template(missing_tpl)

        dup_records = _make_fatura_records(4, samples_per_template=2)
        dup_records[1]["id"] = dup_records[0]["id"]
        with pytest.raises(ValueError, match="Duplicate"):
            split_records_by_template(dup_records)

        records_5 = _make_fatura_records(5)
        with pytest.raises(ValueError, match="All three"):
            split_records_by_template(records_5, train_templates=3)

        with pytest.raises(ValueError, match="sum"):
            split_records_by_template(
                records_5, train_templates=2, val_templates=1, test_unseen_templates=1
            )


class TestTemplateDisjointGuard:
    def test_passes_when_only_test_seen_shares_train_templates(self) -> None:
        splits = {
            "train": [{"id": "t1", "template_id": "tpl_01"}],
            "test_seen": [{"id": "s1", "template_id": "tpl_01"}],
            "val": [{"id": "v1", "template_id": "tpl_02"}],
            "test_unseen": [{"id": "u1", "template_id": "tpl_03"}],
            "test_unseen_real": [{"id": "r1", "cluster_id": "doc_c1"}],
        }
        assert_template_disjoint(splits)

    def test_raises_on_train_and_test_unseen_overlap(self) -> None:
        splits = {
            "train": [{"id": "t1", "template_id": "tpl_01"}],
            "test_unseen": [{"id": "u1", "template_id": "tpl_01"}],
        }
        with pytest.raises(AssertionError, match=r"train.*test_unseen.*tpl_01"):
            assert_template_disjoint(splits)

    def test_raises_on_train_and_test_unseen_real_cluster_overlap(self) -> None:
        splits = {
            "train": [{"id": "t1", "cluster_id": "cluster_shared"}],
            "test_unseen_real": [{"id": "r1", "cluster_id": "cluster_shared"}],
        }
        with pytest.raises(AssertionError, match=r"train.*test_unseen_real.*cluster_shared"):
            assert_template_disjoint(splits)

    def test_raises_on_val_and_test_unseen_overlap(self) -> None:
        splits = {
            "val": [{"id": "v1", "template_id": "tpl_09"}],
            "test_unseen": [{"id": "u1", "template_id": "tpl_09"}],
        }
        with pytest.raises(AssertionError, match=r"val.*test_unseen.*tpl_09"):
            assert_template_disjoint(splits)

    def test_raises_on_train_and_val_overlap(self) -> None:
        splits = {
            "train": [{"id": "t1", "template_id": "tpl_04"}],
            "val": [{"id": "v1", "template_id": "tpl_04"}],
        }
        with pytest.raises(AssertionError, match=r"train.*val.*tpl_04"):
            assert_template_disjoint(splits)

        doc_splits = {
            "train": [{"id": "d1", "cluster_id": "docile_c7"}],
            "val": [{"id": "d2", "cluster_id": "docile_c7"}],
        }
        with pytest.raises(AssertionError, match=r"train.*val.*docile_c7"):
            assert_template_disjoint(doc_splits)


class TestPhashLeakageGuard:
    def test_distinct_patterned_images_pass(self, tmp_path: Path) -> None:
        paths = [
            _save_image(tmp_path / f"img_{i}.png", _make_pattern_image(100 + i * 37))
            for i in range(4)
        ]
        splits = {
            "train": [{"id": "tr_0", "image_path": str(paths[0])}],
            "test_seen": [{"id": "ts_0", "image_path": str(paths[1])}],
            "test_unseen": [{"id": "tu_0", "image_path": str(paths[2])}],
            "test_unseen_real": [{"id": "tur_0", "image_path": str(paths[3])}],
        }
        assert_phash_no_leakage(splits)

    @pytest.mark.parametrize("eval_split", ["val", "test_seen", "test_unseen", "test_unseen_real"])
    def test_identical_image_fails_across_any_eval_split(
        self, tmp_path: Path, eval_split: str
    ) -> None:
        img = _make_pattern_image(777)
        train_path = _save_image(tmp_path / "train.png", img)
        eval_path = _save_image(tmp_path / f"{eval_split}.png", img)
        splits = {
            "train": [{"id": "tr_dup", "image_path": str(train_path)}],
            eval_split: [{"id": "ev_dup", "image_path": str(eval_path)}],
        }

        with pytest.raises(AssertionError, match=rf"tr_dup.*{eval_split}.*ev_dup.*distance=0"):
            assert_phash_no_leakage(splits)

    def test_prune_train_phash_duplicates_removes_only_offending_train(
        self, tmp_path: Path
    ) -> None:
        dup_img = _make_pattern_image(303)
        near_dup_img, dist = _make_near_duplicate_image(dup_img)
        assert 1 <= dist <= DEFAULT_PHASH_THRESHOLD
        clean_img = _make_pattern_image(808)

        tr_dup = _save_image(tmp_path / "tr_dup.png", near_dup_img)
        tr_clean = _save_image(tmp_path / "tr_clean.png", clean_img)
        val_ref = _save_image(tmp_path / "val_ref.png", dup_img)

        splits = {
            "train": [
                {"id": "tr_bad", "template_id": "tpl_01", "image_path": str(tr_dup)},
                {"id": "tr_good", "template_id": "tpl_02", "image_path": str(tr_clean)},
            ],
            "val": [{"id": "val_1", "template_id": "tpl_03", "image_path": str(val_ref)}],
        }

        pruned, removed = prune_train_phash_duplicates(splits, max_hamming_distance=2)
        assert [rec["id"] for rec in removed] == ["tr_bad"]
        assert [rec["id"] for rec in pruned["train"]] == ["tr_good"]
        assert [rec["id"] for rec in pruned["val"]] == ["val_1"]
        verify_no_leakage(pruned, max_hamming_distance=2)

    def test_test_seen_allows_near_duplicate_same_template_but_rejects_exact_bytes(
        self, tmp_path: Path
    ) -> None:
        base_img = _make_pattern_image(4242)
        near_img, dist = _make_near_duplicate_image(base_img)
        assert 1 <= dist <= DEFAULT_PHASH_THRESHOLD
        clean_img = _make_pattern_image(9999)

        tr_path = _save_image(tmp_path / "tr_tpl.png", base_img)
        seen_near_path = _save_image(tmp_path / "seen_near.png", near_img)
        seen_exact_path = _save_image(tmp_path / "seen_exact.png", base_img)
        unseen_near_path = _save_image(tmp_path / "unseen_near.png", near_img)
        tr_clean_path = _save_image(tmp_path / "tr_clean.png", clean_img)

        # Near-duplicate between train and test_seen (different bytes/SHA-256) is allowed.
        allowed_splits = {
            "train": [{"id": "tr_1", "template_id": "tpl_01", "image_path": str(tr_path)}],
            "test_seen": [
                {"id": "ts_1", "template_id": "tpl_01", "image_path": str(seen_near_path)}
            ],
        }
        assert_phash_no_leakage(allowed_splits, max_hamming_distance=2)

        # Near-duplicate between train and test_unseen still fails.
        bad_unseen = {
            "train": [{"id": "tr_1", "template_id": "tpl_01", "image_path": str(tr_path)}],
            "test_unseen": [
                {"id": "tu_1", "template_id": "tpl_02", "image_path": str(unseen_near_path)}
            ],
        }
        with pytest.raises(AssertionError, match=rf"distance={dist}"):
            assert_phash_no_leakage(bad_unseen, max_hamming_distance=2)

        # Pruner keeps train near-dup against test_seen, drops exact SHA-256 match against test_seen
        # and drops near-dup against test_unseen.
        prune_splits = {
            "train": [
                {"id": "tr_keep_seen", "template_id": "tpl_01", "image_path": str(tr_path)},
                {"id": "tr_drop_clean", "template_id": "tpl_02", "image_path": str(tr_clean_path)},
            ],
            "test_seen": [
                {"id": "ts_near", "template_id": "tpl_01", "image_path": str(seen_near_path)}
            ],
        }
        pruned_keep, removed_keep = prune_train_phash_duplicates(
            prune_splits, max_hamming_distance=2
        )
        assert removed_keep == []
        assert len(pruned_keep["train"]) == 2

        exact_seen_splits = {
            "train": [
                {"id": "tr_exact", "template_id": "tpl_01", "image_path": str(tr_path)},
                {"id": "tr_ok", "template_id": "tpl_02", "image_path": str(tr_clean_path)},
            ],
            "test_seen": [
                {"id": "ts_exact", "template_id": "tpl_01", "image_path": str(seen_exact_path)}
            ],
        }
        pruned_exact, removed_exact = prune_train_phash_duplicates(
            exact_seen_splits, max_hamming_distance=2
        )
        assert [rec["id"] for rec in removed_exact] == ["tr_exact"]
        assert [rec["id"] for rec in pruned_exact["train"]] == ["tr_ok"]
        verify_no_leakage(pruned_exact, max_hamming_distance=2)

    def test_near_duplicate_fails_at_threshold_2_and_passes_at_0(self, tmp_path: Path) -> None:
        base_img = _make_pattern_image(2025)
        near_img, dist = _make_near_duplicate_image(base_img)
        assert 1 <= dist <= 2

        train_path = _save_image(tmp_path / "base.png", base_img)
        test_path = _save_image(tmp_path / "near.png", near_img)
        assert train_path.read_bytes() != test_path.read_bytes()

        splits = {
            "train": [{"id": "tr_1", "image_path": str(train_path)}],
            "test_unseen": [{"id": "tu_1", "image_path": str(test_path)}],
        }

        with pytest.raises(AssertionError, match=rf"distance={dist}"):
            assert_phash_no_leakage(splits, max_hamming_distance=2)

        assert_phash_no_leakage(splits, max_hamming_distance=0)

    def test_missing_image_raises_file_not_found(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.png"
        with pytest.raises(FileNotFoundError):
            compute_phash(missing)

        splits = {
            "train": [{"id": "tr_0", "image_path": str(missing)}],
            "test_unseen": [{"id": "tu_0", "image_path": str(missing)}],
        }
        with pytest.raises(FileNotFoundError):
            assert_phash_no_leakage(splits)

    def test_verify_no_leakage_runs_both_layers(self, tmp_path: Path) -> None:
        img_a = _save_image(tmp_path / "a.png", _make_pattern_image(11))
        img_b = _save_image(tmp_path / "b.png", _make_pattern_image(999))
        splits = {
            "train": [{"id": "t1", "template_id": "tpl_01", "image_path": str(img_a)}],
            "test_unseen": [{"id": "u1", "template_id": "tpl_02", "image_path": str(img_b)}],
        }
        verify_no_leakage(splits)


class TestPipelineAndIO:
    def test_read_and_write_jsonl_roundtrip_and_missing(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "records.jsonl"
        sample = [{"id": "1", "vendor": "ACME Café"}, {"id": "2", "value": 42}]

        write_jsonl(target, sample)
        assert read_jsonl(target) == sample

        with pytest.raises(FileNotFoundError):
            read_jsonl(tmp_path / "missing.jsonl")

    def test_dedup_and_split_without_and_with_docile(self, tmp_path: Path) -> None:
        fatura_paths: dict[str, Path] = {}
        seed_counter = 10
        for t_idx in range(10):
            for s_idx in range(2):
                rec_id = f"fatura_tpl_{t_idx:02d}_{s_idx:03d}"
                fatura_paths[rec_id] = _save_image(
                    tmp_path / "fatura" / f"{rec_id}.png", _make_pattern_image(seed_counter)
                )
                seed_counter += 17
        fatura_records = _make_fatura_records(10, samples_per_template=2, image_paths=fatura_paths)

        splits_no_docile = dedup_and_split_records(fatura_records, seed=42)
        out_a = tmp_path / "out_a"
        written_a = write_splits(splits_no_docile, out_a)
        assert set(written_a.keys()) == {"train", "val", "test_seen", "test_unseen"}
        assert not (out_a / "test_unseen_real.jsonl").exists()

        docile_img_real = _save_image(tmp_path / "docile" / "r1.png", _make_pattern_image(5001))
        docile_img_train = _save_image(tmp_path / "docile" / "t1.png", _make_pattern_image(5019))
        docile_records = [
            {
                "id": "docile_real_1",
                "source": "docile",
                "cluster_id": "doc_real_cluster",
                "split": "test_unseen_real",
                "image_path": str(docile_img_real),
                "target_json": {},
            },
            {
                "id": "docile_train_1",
                "source": "docile",
                "cluster_id": "doc_train_cluster",
                "split": "train",
                "image_path": str(docile_img_train),
                "target_json": {},
            },
        ]
        splits_with_docile = dedup_and_split_records(
            fatura_records, docile_records=docile_records, seed=42
        )
        out_b = tmp_path / "out_b"
        written_b = write_splits(splits_with_docile, out_b)
        assert set(written_b.keys()) == {
            "train",
            "val",
            "test_seen",
            "test_unseen",
            "test_unseen_real",
        }
        assert len(read_jsonl(written_b["test_unseen_real"])) == 1

    def test_docile_train_cluster_collision_with_test_unseen_real_fails(
        self, tmp_path: Path
    ) -> None:
        fatura_paths: dict[str, Path] = {}
        seed_counter = 200
        for t_idx in range(5):
            rec_id = f"fatura_tpl_{t_idx:02d}_000"
            fatura_paths[rec_id] = _save_image(
                tmp_path / "f" / f"{rec_id}.png", _make_pattern_image(seed_counter)
            )
            seed_counter += 29
        fatura_records = _make_fatura_records(5, samples_per_template=1, image_paths=fatura_paths)

        doc_a = _save_image(tmp_path / "d" / "a.png", _make_pattern_image(9001))
        doc_b = _save_image(tmp_path / "d" / "b.png", _make_pattern_image(9029))
        docile_records = [
            {
                "id": "doc_train",
                "source": "docile",
                "cluster_id": "shared_vendor",
                "split": "train",
                "image_path": str(doc_a),
                "target_json": {},
            },
            {
                "id": "doc_real",
                "source": "docile",
                "cluster_id": "shared_vendor",
                "split": "test_unseen_real",
                "image_path": str(doc_b),
                "target_json": {},
            },
        ]

        with pytest.raises(AssertionError, match=r"train.*test_unseen_real.*shared_vendor"):
            dedup_and_split_records(fatura_records, docile_records=docile_records, seed=42)

    def test_cli_main_writes_verified_splits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        fatura_paths: dict[str, Path] = {}
        seed_counter = 400
        for t_idx in range(10):
            for s_idx in range(2):
                rec_id = f"fatura_tpl_{t_idx:02d}_{s_idx:03d}"
                fatura_paths[rec_id] = _save_image(
                    tmp_path / "imgs" / f"{rec_id}.png", _make_pattern_image(seed_counter)
                )
                seed_counter += 41
        fatura_jsonl = tmp_path / "fatura2_canonical.jsonl"
        write_jsonl(
            fatura_jsonl,
            _make_fatura_records(10, samples_per_template=2, image_paths=fatura_paths),
        )

        out_dir = tmp_path / "processed"
        written = main(
            [
                "--fatura-input",
                str(fatura_jsonl),
                "--output-dir",
                str(out_dir),
                "--seed",
                "42",
                "--phash-threshold",
                "2",
            ]
        )

        assert set(written.keys()) == {"train", "val", "test_seen", "test_unseen"}
        for path in written.values():
            assert path.is_file()

    def test_stratified_fatura_caps_balance_splits(self, tmp_path: Path) -> None:
        fatura_paths: dict[str, Path] = {}
        seed_counter = 1000
        for t_idx in range(10):
            for s_idx in range(6):
                rec_id = f"fatura_tpl_{t_idx:02d}_{s_idx:03d}"
                fatura_paths[rec_id] = _save_image(
                    tmp_path / "cap" / f"{rec_id}.png", _make_pattern_image(seed_counter)
                )
                seed_counter += 23
        records = _make_fatura_records(10, samples_per_template=6, image_paths=fatura_paths)

        splits = dedup_and_split_records(
            records,
            seed=42,
            max_fatura_train_per_template=2,
            max_fatura_val=3,
            max_fatura_test_unseen=5,
        )
        # 7 train templates * 2 = 14
        assert len(splits["train"]) == 14
        assert len(splits["val"]) == 3
        assert len(splits["test_unseen"]) == 5
        verify_no_leakage(splits)
