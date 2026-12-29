"""Reproducible T4 fp16 QLoRA training entrypoint driven by YAML config."""

import argparse
import copy
import gc
import json
import math
import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.training.dataset import (
    DEFAULT_SEED,
    InvoiceVLMDataset,
    VLMInvoiceDataCollator,
    configure_processor_max_pixels,
)

DEFAULT_CONFIG_PATH = Path("configs/train_qlora_t4.yaml")
_SMOKE_DEFAULTS: dict[str, Any] = {
    "train_limit": 16,
    "val_limit": 4,
    "max_steps": 10,
    "gradient_accumulation_steps": 2,
    "logging_steps": 1,
    "eval_steps": 5,
    "save_steps": 10,
}


def load_train_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML training configuration, failing loudly if missing or malformed."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Training config not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}.")
    return loaded


def validate_train_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-copy and validate all config sections plus T4 fp16 safety invariants."""
    cfg = copy.deepcopy(dict(config))

    model_name = cfg.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Config 'model_name' must be a non-empty string.")

    for section in ("quantization", "lora", "training", "data"):
        if not isinstance(cfg.get(section), Mapping):
            raise ValueError(f"Config section '{section}' must be a mapping.")

    quant = cfg["quantization"]
    compute_dtype = str(quant.get("bnb_4bit_compute_dtype", "")).strip().lower()
    if compute_dtype != "float16":
        raise ValueError(
            f"T4 safety guard: quantization.bnb_4bit_compute_dtype must be 'float16', "
            f"got {compute_dtype!r}."
        )

    lora = cfg["lora"]
    if int(lora.get("r", 0)) <= 0:
        raise ValueError(f"lora.r must be positive, got {lora.get('r')!r}.")
    target_modules = lora.get("target_modules")
    if not isinstance(target_modules, list) or not target_modules:
        raise ValueError("lora.target_modules must be a non-empty list of module names.")

    training = cfg["training"]
    if training.get("bf16") is True:
        raise ValueError("T4 safety guard: training.bf16 must be false on Turing T4 GPUs.")
    if training.get("fp16") is not True:
        raise ValueError("T4 safety guard: training.fp16 must be true.")

    attn_impl = str(training.get("attn_implementation", "")).strip().lower()
    if attn_impl != "sdpa":
        raise ValueError(
            f"T4 safety guard: training.attn_implementation must be 'sdpa', got {attn_impl!r}."
        )

    max_pixels = int(training.get("max_pixels", 0))
    if max_pixels <= 0:
        raise ValueError(f"training.max_pixels must be positive, got {max_pixels}.")

    batch_size = int(training.get("per_device_train_batch_size", 0))
    grad_accum = int(training.get("gradient_accumulation_steps", 0))
    if batch_size <= 0 or grad_accum <= 0:
        raise ValueError(
            f"Batch size and gradient_accumulation_steps must be positive, "
            f"got batch={batch_size}, grad_accum={grad_accum}."
        )

    push_to_hub = bool(training.get("push_to_hub", False))
    hub_model_id = str(training.get("hub_model_id", "") or "").strip()
    if push_to_hub and not hub_model_id:
        raise ValueError("training.hub_model_id must be non-empty when push_to_hub is enabled.")

    output_dir = str(training.get("output_dir", "") or "").strip()
    if not output_dir:
        raise ValueError("training.output_dir must be a non-empty path.")

    data = cfg["data"]
    for key in ("train_jsonl", "val_jsonl"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"data.{key} must be a non-empty path string.")

    cfg.setdefault("seed", DEFAULT_SEED)
    return cfg


def compute_warmup_steps(
    num_train_samples: int,
    batch_size: int,
    grad_accum: int,
    num_train_epochs: float,
    max_steps: int,
    warmup_ratio: float,
) -> int:
    """Compute integer warmup steps from ratio to avoid deprecated HF Trainer args."""
    if warmup_ratio <= 0.0:
        return 0
    if max_steps > 0:
        total_steps = max_steps
    else:
        steps_per_epoch = math.ceil(num_train_samples / max(1, batch_size * grad_accum))
        total_steps = max(1, math.ceil(steps_per_epoch * num_train_epochs))
    return math.ceil(total_steps * warmup_ratio)


def resolve_resume_checkpoint(output_dir: Path, resume_arg: str | None) -> str | None:
    """Resolve ``None``, ``'auto'``, or an explicit checkpoint directory for Trainer resume."""
    if resume_arg is None or not str(resume_arg).strip():
        return None
    cleaned = str(resume_arg).strip()
    if cleaned.lower() == "auto":
        if not output_dir.is_dir():
            return None
        candidates: list[tuple[int, Path]] = []
        for entry in output_dir.iterdir():
            if not entry.is_dir() or not entry.name.startswith("checkpoint-"):
                continue
            step_str = entry.name.removeprefix("checkpoint-")
            if step_str.isdigit():
                candidates.append((int(step_str), entry))
        if not candidates:
            return None
        _, latest = max(candidates, key=lambda pair: pair[0])
        return str(latest)

    ckpt_path = Path(cleaned)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Resume checkpoint directory not found: {ckpt_path}")
    return str(ckpt_path)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and (when installed) PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``src.training.train_qlora``."""
    parser = argparse.ArgumentParser(
        description="Run reproducible T4 fp16 QLoRA fine-tuning for InvoiceVLM-IDP."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to training YAML config (default: configs/train_qlora_t4.yaml).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate config and JSONL datasets on CPU without importing torch.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Apply fast 10-step GPU smoke test defaults (16 train / 4 val samples).",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Checkpoint directory path or 'auto' to pick the latest checkpoint-* in output_dir.",
    )
    parser.add_argument("--push-to-hub", action="store_true", default=False)
    parser.add_argument("--hub-model-id", type=str, default=None)
    return parser


def apply_cli_overrides(
    config: Mapping[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Return a deep-copied config with smoke-test defaults and explicit CLI overrides applied."""
    cfg = copy.deepcopy(dict(config))
    training = cfg["training"]
    data = cfg["data"]

    if getattr(args, "smoke_test", False):
        data["train_limit"] = _SMOKE_DEFAULTS["train_limit"]
        data["val_limit"] = _SMOKE_DEFAULTS["val_limit"]
        training["max_steps"] = _SMOKE_DEFAULTS["max_steps"]
        training["gradient_accumulation_steps"] = _SMOKE_DEFAULTS["gradient_accumulation_steps"]
        training["logging_steps"] = _SMOKE_DEFAULTS["logging_steps"]
        training["eval_steps"] = _SMOKE_DEFAULTS["eval_steps"]
        training["save_steps"] = _SMOKE_DEFAULTS["save_steps"]

    if args.train_limit is not None:
        data["train_limit"] = args.train_limit
    if args.val_limit is not None:
        data["val_limit"] = args.val_limit

    training_overrides = {
        "max_steps": args.max_steps,
        "output_dir": args.output_dir,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "logging_steps": args.logging_steps,
    }
    for key, value in training_overrides.items():
        if value is not None:
            training[key] = value

    if args.push_to_hub:
        training["push_to_hub"] = True
    if args.hub_model_id is not None:
        training["hub_model_id"] = args.hub_model_id

    return cfg


def validate_training_setup(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate YAML safety invariants and JSONL datasets without importing GPU libraries."""
    cfg = validate_train_config(config)
    seed = int(cfg["seed"])
    data = cfg["data"]
    training = cfg["training"]

    train_ds = InvoiceVLMDataset(
        data["train_jsonl"],
        seed=seed,
        shuffle=True,
        limit=data.get("train_limit"),
        validate_targets=True,
    )
    val_ds = InvoiceVLMDataset(
        data["val_jsonl"],
        seed=seed,
        shuffle=True,
        limit=data.get("val_limit"),
        validate_targets=True,
    )

    max_steps = int(training.get("max_steps", -1))
    warmup_steps = compute_warmup_steps(
        num_train_samples=len(train_ds),
        batch_size=int(training["per_device_train_batch_size"]),
        grad_accum=int(training["gradient_accumulation_steps"]),
        num_train_epochs=float(training["num_train_epochs"]),
        max_steps=max_steps,
        warmup_ratio=float(training.get("warmup_ratio", 0.0)),
    )

    return {
        "model_name": cfg["model_name"],
        "seed": seed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "max_steps": max_steps,
        "warmup_steps": warmup_steps,
        "max_pixels": int(training["max_pixels"]),
        "output_dir": training["output_dir"],
        "fp16": training["fp16"],
        "bf16": training["bf16"],
        "attn_implementation": training["attn_implementation"],
    }


def run_training(
    config: Mapping[str, Any],
    *,
    resume_from_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Execute T4-safe 4-bit fp16 QLoRA training and save adapter + training log."""
    cfg = validate_train_config(config)
    seed = int(cfg["seed"])
    model_name: str = cfg["model_name"]
    quant = cfg["quantization"]
    lora_cfg_dict = cfg["lora"]
    training = cfg["training"]
    data = cfg["data"]

    output_dir = Path(training["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_resume = resolve_resume_checkpoint(output_dir, resume_from_checkpoint)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    seed_everything(seed)

    train_dataset = InvoiceVLMDataset(
        data["train_jsonl"],
        seed=seed,
        shuffle=True,
        limit=data.get("train_limit"),
        validate_targets=True,
    )
    val_dataset = InvoiceVLMDataset(
        data["val_jsonl"],
        seed=seed,
        shuffle=True,
        limit=data.get("val_limit"),
        validate_targets=True,
    )

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    max_pixels = int(training["max_pixels"])
    processor = AutoProcessor.from_pretrained(model_name)
    configure_processor_max_pixels(processor, max_pixels=max_pixels)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(quant.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quant.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(quant.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        dtype=torch.float16,
        attn_implementation=str(training["attn_implementation"]),
        device_map="auto",
    )
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False

    grad_ckpt = bool(training.get("gradient_checkpointing", True))
    grad_ckpt_kwargs = dict(training.get("gradient_checkpointing_kwargs") or {})
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs=grad_ckpt_kwargs,
    )

    lora_config = LoraConfig(
        r=int(lora_cfg_dict["r"]),
        lora_alpha=int(lora_cfg_dict["lora_alpha"]),
        lora_dropout=float(lora_cfg_dict["lora_dropout"]),
        target_modules=list(lora_cfg_dict["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    collator = VLMInvoiceDataCollator(
        processor,
        max_pixels=max_pixels,
        return_tensors="pt",
    )

    if len(train_dataset) > 0:
        probe_count = min(8, len(train_dataset))
        probe_item = max(
            (train_dataset[i] for i in range(probe_count)),
            key=lambda item: item["image"].width * item["image"].height,
        )
        orig_size = probe_item["image"].size
        probe_batch = collator([probe_item])
        seq_len = int(probe_batch["input_ids"].shape[1])
        unmasked_tokens = int((probe_batch["labels"] != -100).sum().item())
        grid_thw = (
            probe_batch["image_grid_thw"].tolist() if "image_grid_thw" in probe_batch else None
        )
        if torch.cuda.is_available():
            alloc_gib = torch.cuda.memory_allocated() / (1024**3)
            reserved_gib = torch.cuda.memory_reserved() / (1024**3)
            vram_info = f"alloc={alloc_gib:.2f}GiB reserved={reserved_gib:.2f}GiB"
        else:
            vram_info = "cpu"
        print(
            f"[preflight] largest_of_{probe_count} orig_size={orig_size} "
            f"max_pixels={max_pixels} seq_len={seq_len} "
            f"unmasked_label_tokens={unmasked_tokens} "
            f"image_grid_thw={grid_thw} vram=({vram_info})",
            flush=True,
        )
        del probe_batch, probe_item
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    max_steps = int(training.get("max_steps", -1))
    warmup_steps = compute_warmup_steps(
        num_train_samples=len(train_dataset),
        batch_size=int(training["per_device_train_batch_size"]),
        grad_accum=int(training["gradient_accumulation_steps"]),
        num_train_epochs=float(training["num_train_epochs"]),
        max_steps=max_steps,
        warmup_ratio=float(training.get("warmup_ratio", 0.0)),
    )
    has_eval = len(val_dataset) > 0

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        fp16=True,
        bf16=False,
        per_device_train_batch_size=int(training["per_device_train_batch_size"]),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs=grad_ckpt_kwargs,
        optim=str(training.get("optim", "paged_adamw_8bit")),
        learning_rate=float(training["learning_rate"]),
        max_grad_norm=float(training.get("max_grad_norm", 0.3)),
        lr_scheduler_type=str(training.get("lr_scheduler_type", "cosine")),
        warmup_steps=warmup_steps,
        num_train_epochs=float(training["num_train_epochs"]),
        max_steps=max_steps,
        logging_steps=int(training.get("logging_steps", 10)),
        logging_first_step=True,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=int(training.get("eval_steps", 100)) if has_eval else None,
        save_strategy="steps",
        save_steps=int(training.get("save_steps", 100)),
        save_total_limit=int(training.get("save_total_limit", 3)),
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=seed,
        data_seed=seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset if has_eval else None,
        data_collator=collator,
        processing_class=processor,
    )

    train_result = trainer.train(resume_from_checkpoint=resolved_resume)

    final_adapter_dir = output_dir / "final_adapter"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter_dir))
    processor.save_pretrained(str(final_adapter_dir))

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log_payload: dict[str, Any] = {
        "config": cfg,
        "gpu_name": gpu_name,
        "resume_from_checkpoint": resolved_resume,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "warmup_steps": warmup_steps,
        "train_metrics": dict(train_result.metrics),
        "log_history": list(trainer.state.log_history),
        "final_adapter_dir": str(final_adapter_dir),
    }
    log_path = output_dir / "training_log.json"
    log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")

    if bool(training.get("push_to_hub", False)):
        hub_repo = str(training["hub_model_id"]).strip()
        model.push_to_hub(hub_repo)
        processor.push_to_hub(hub_repo)

    return log_payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for validating config or launching T4 fp16 QLoRA training."""
    args = build_arg_parser().parse_args(argv)
    raw_cfg = load_train_config(args.config)
    cfg = apply_cli_overrides(raw_cfg, args)

    if args.validate_only:
        summary = validate_training_setup(cfg)
        print(json.dumps(summary, indent=2))
        return 0

    result = run_training(cfg, resume_from_checkpoint=args.resume_from_checkpoint)
    print(
        json.dumps(
            {
                "final_adapter_dir": result["final_adapter_dir"],
                "train_metrics": result["train_metrics"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
