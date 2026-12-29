"""Unit tests for T4 fp16 QLoRA config validation, CLI overrides, and checkpoint resume."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from src.training.train_qlora import (
    DEFAULT_CONFIG_PATH,
    apply_cli_overrides,
    build_arg_parser,
    compute_warmup_steps,
    load_train_config,
    main,
    resolve_resume_checkpoint,
    validate_train_config,
)

TRAIN_JSONL_PATH = Path("data/processed/train.jsonl")
VAL_JSONL_PATH = Path("data/processed/val.jsonl")


def _sample_record(rec_id: str, image_path: str) -> dict[str, Any]:
    return {
        "id": rec_id,
        "source": "fatura2",
        "template_id": "template_01",
        "split": "train",
        "image_path": image_path,
        "target_json": {
            "vendor_name": "Acme Corp",
            "vendor_tax_id": None,
            "invoice_number": "INV-1",
            "invoice_date": "2026-01-01",
            "due_date": None,
            "currency": "USD",
            "subtotal": "10.00",
            "discount_amount": None,
            "shipping_amount": None,
            "tax_amount": None,
            "total_amount": "10.00",
            "line_items": [{"description": "Item", "amount": "10.00"}],
        },
    }


def _base_config() -> dict[str, Any]:
    return load_train_config(DEFAULT_CONFIG_PATH)


class TestConfigLoadingAndValidation:
    def test_loads_and_validates_default_t4_config(self) -> None:
        cfg = validate_train_config(_base_config())

        assert cfg["model_name"] == "Qwen/Qwen3-VL-4B-Instruct"
        assert cfg["seed"] == 42
        assert cfg["quantization"]["bnb_4bit_compute_dtype"] == "float16"
        assert cfg["training"]["fp16"] is True
        assert cfg["training"]["bf16"] is False
        assert cfg["training"]["attn_implementation"] == "sdpa"
        assert cfg["training"]["max_pixels"] == 589824
        assert cfg["training"]["save_total_limit"] == 3

    def test_load_train_config_fails_fast_on_missing_or_invalid_yaml(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing.yaml"
        with pytest.raises(FileNotFoundError):
            load_train_config(missing)

        bad_yaml = tmp_path / "list.yaml"
        bad_yaml.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ValueError, match="mapping"):
            load_train_config(bad_yaml)

    def test_validate_does_not_mutate_input_dict(self) -> None:
        raw = _base_config()
        snapshot = copy.deepcopy(raw)
        validated = validate_train_config(raw)
        validated["training"]["learning_rate"] = 1.0
        assert raw == snapshot

    @pytest.mark.parametrize(
        ("section", "key", "value", "match"),
        [
            ("training", "bf16", True, "bf16"),
            ("training", "fp16", False, "fp16"),
            ("training", "attn_implementation", "flash_attention_2", "sdpa|attention"),
            ("quantization", "bnb_4bit_compute_dtype", "bfloat16", "float16"),
            ("training", "max_pixels", 0, "max_pixels"),
            ("training", "max_pixels", -512, "max_pixels"),
        ],
    )
    def test_t4_safety_guards_reject_unsafe_settings(
        self,
        section: str,
        key: str,
        value: Any,
        match: str,
    ) -> None:
        cfg = _base_config()
        cfg[section][key] = value
        with pytest.raises(ValueError, match=match):
            validate_train_config(cfg)

    def test_push_to_hub_requires_non_empty_repo_id(self) -> None:
        cfg = _base_config()
        cfg["training"]["push_to_hub"] = True
        cfg["training"]["hub_model_id"] = "   "
        with pytest.raises(ValueError, match="hub_model_id"):
            validate_train_config(cfg)


class TestCliOverridesAndWarmup:
    def test_smoke_test_applies_expected_defaults(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--smoke-test"])
        merged = apply_cli_overrides(_base_config(), args)

        training = merged["training"]
        data = merged["data"]
        assert data["train_limit"] == 16
        assert data["val_limit"] == 4
        assert training["max_steps"] == 10
        assert training["gradient_accumulation_steps"] == 2
        assert training["logging_steps"] == 1
        assert training["eval_steps"] == 5
        assert training["save_steps"] == 10

    def test_explicit_cli_overrides_take_precedence_over_smoke_defaults(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--smoke-test",
                "--max-steps",
                "12",
                "--learning-rate",
                "1e-4",
                "--output-dir",
                "outputs/custom_smoke",
                "--train-limit",
                "20",
                "--val-limit",
                "6",
                "--save-steps",
                "6",
                "--eval-steps",
                "3",
                "--logging-steps",
                "2",
                "--num-train-epochs",
                "1.5",
                "--push-to-hub",
                "--hub-model-id",
                "user/invoice-adapter",
            ]
        )
        merged = apply_cli_overrides(_base_config(), args)
        training = merged["training"]
        data = merged["data"]

        assert training["max_steps"] == 12
        assert training["learning_rate"] == pytest.approx(1e-4)
        assert training["output_dir"] == "outputs/custom_smoke"
        assert data["train_limit"] == 20
        assert data["val_limit"] == 6
        assert training["save_steps"] == 6
        assert training["eval_steps"] == 3
        assert training["logging_steps"] == 2
        assert training["num_train_epochs"] == pytest.approx(1.5)
        assert training["push_to_hub"] is True
        assert training["hub_model_id"] == "user/invoice-adapter"

    def test_compute_warmup_steps_epoch_and_max_steps_modes(self) -> None:
        # 2276 samples, batch=1, accum=8 => 285 steps/epoch * 2 = 570 steps * 0.05 = 28.5 => 29
        assert (
            compute_warmup_steps(
                num_train_samples=2276,
                batch_size=1,
                grad_accum=8,
                num_train_epochs=2.0,
                max_steps=-1,
                warmup_ratio=0.05,
            )
            == 29
        )
        # Explicit max_steps=100 * 0.05 = 5
        assert (
            compute_warmup_steps(
                num_train_samples=2276,
                batch_size=1,
                grad_accum=8,
                num_train_epochs=2.0,
                max_steps=100,
                warmup_ratio=0.05,
            )
            == 5
        )
        assert (
            compute_warmup_steps(
                num_train_samples=16,
                batch_size=1,
                grad_accum=2,
                num_train_epochs=2.0,
                max_steps=10,
                warmup_ratio=0.0,
            )
            == 0
        )


class TestResumeCheckpointResolution:
    def test_none_returns_none(self, tmp_path: Path) -> None:
        assert resolve_resume_checkpoint(tmp_path, None) is None
        assert resolve_resume_checkpoint(tmp_path, "") is None

    def test_auto_on_empty_or_missing_dir_returns_none(self, tmp_path: Path) -> None:
        assert resolve_resume_checkpoint(tmp_path / "does_not_exist", "auto") is None
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        assert resolve_resume_checkpoint(empty_dir, "auto") is None

    def test_auto_selects_numerically_highest_checkpoint(self, tmp_path: Path) -> None:
        for name in ("checkpoint-50", "checkpoint-100", "checkpoint-150", "final_adapter"):
            (tmp_path / name).mkdir()
        resolved = resolve_resume_checkpoint(tmp_path, "auto")
        assert resolved == str(tmp_path / "checkpoint-150")

    def test_explicit_existing_and_missing_checkpoint(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "checkpoint-42"
        ckpt.mkdir()
        assert resolve_resume_checkpoint(tmp_path, str(ckpt)) == str(ckpt)

        with pytest.raises(FileNotFoundError):
            resolve_resume_checkpoint(tmp_path, str(tmp_path / "checkpoint-999"))


class TestValidateOnlyCli:
    def test_validate_only_runs_on_synthetic_config_without_torch(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (32, 32), (255, 255, 255)).save(img_path)

        train_jsonl = tmp_path / "train.jsonl"
        val_jsonl = tmp_path / "val.jsonl"
        train_jsonl.write_text(
            json.dumps(_sample_record("t1", str(img_path))) + "\n", encoding="utf-8"
        )
        val_jsonl.write_text(
            json.dumps(_sample_record("v1", str(img_path))) + "\n", encoding="utf-8"
        )

        cfg = _base_config()
        cfg["data"]["train_jsonl"] = str(train_jsonl)
        cfg["data"]["val_jsonl"] = str(val_jsonl)
        cfg["training"]["output_dir"] = str(tmp_path / "out")

        cfg_path = tmp_path / "train.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        exit_code = main(["--config", str(cfg_path), "--validate-only"])
        assert exit_code == 0
        out = json.loads(capsys.readouterr().out)
        assert out["train_samples"] == 1
        assert out["val_samples"] == 1
        assert out["max_pixels"] == 589824

    @pytest.mark.skipif(
        not (TRAIN_JSONL_PATH.is_file() and VAL_JSONL_PATH.is_file()),
        reason="Processed train/val JSONL splits not available locally.",
    )
    def test_validate_only_default_config_with_real_splits(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exit_code = main(["--config", str(DEFAULT_CONFIG_PATH), "--validate-only"])
        assert exit_code == 0
        out = json.loads(capsys.readouterr().out)
        assert out["train_samples"] == 2276
        assert out["val_samples"] == 370
        assert out["warmup_steps"] == 29
