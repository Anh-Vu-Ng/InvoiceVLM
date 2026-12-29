"""VLM chat-template dataset and collator with assistant-only loss masking."""

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.api.prompts import build_vlm_messages
from src.data.dedup_and_split import read_jsonl
from src.data.preprocess import cap_image_pixels, normalize_image
from src.schemas.invoice import InvoiceExtraction

IGNORE_INDEX: int = -100
DEFAULT_SEED: int = 42
DEFAULT_MAX_PIXELS: int = 589824  # 576 * 32 * 32 (Qwen3-VL patch_size=16, merge=2)
DEFAULT_MIN_PIXELS: int = 262144  # 256 * 32 * 32


def format_target_json(target: InvoiceExtraction | Mapping[str, Any]) -> str:
    """Validate and serialize an invoice target into compact canonical JSON."""
    extraction = (
        target
        if isinstance(target, InvoiceExtraction)
        else InvoiceExtraction.model_validate(target)
    )
    return json.dumps(
        extraction.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_training_messages(
    image: Any,
    target_json_text: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(prompt_messages, full_messages)`` reusing the shared inference prompt."""
    prompt_messages = build_vlm_messages(image)
    full_messages = [
        *prompt_messages,
        {
            "role": "assistant",
            "content": [{"type": "text", "text": target_json_text}],
        },
    ]
    return prompt_messages, full_messages


def configure_processor_max_pixels(
    processor: Any,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    *,
    min_pixels: int | None = None,
) -> Any:
    """Enforce pixel bounds on a Qwen-VL processor across transformers v4 and v5 APIs."""
    if max_pixels <= 0:
        raise ValueError(f"max_pixels must be positive, got {max_pixels}.")
    if min_pixels is not None and (min_pixels <= 0 or min_pixels > max_pixels):
        raise ValueError(f"min_pixels must be in (0, max_pixels={max_pixels}], got {min_pixels}.")

    shortest_edge = min_pixels if min_pixels is not None else min(max_pixels, DEFAULT_MIN_PIXELS)
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None:
        size = getattr(image_processor, "size", None)
        if isinstance(size, dict) and "longest_edge" in size:
            image_processor.size = {
                **size,
                "longest_edge": max_pixels,
                "shortest_edge": shortest_edge,
            }
        elif size is not None and hasattr(size, "longest_edge"):
            # transformers v5 uses a SizeDict dataclass where isinstance(size, dict) is False.
            try:
                size.longest_edge = max_pixels
                if hasattr(size, "shortest_edge"):
                    size.shortest_edge = shortest_edge
            except (AttributeError, TypeError):
                image_processor.size = {
                    "longest_edge": max_pixels,
                    "shortest_edge": shortest_edge,
                }
        if hasattr(image_processor, "max_pixels"):
            image_processor.max_pixels = max_pixels
        if hasattr(image_processor, "min_pixels"):
            image_processor.min_pixels = shortest_edge
    return processor


def _to_int_matrix(values: Any) -> list[list[int]]:
    raw = values.tolist() if hasattr(values, "tolist") else values
    return [[int(item) for item in row] for row in raw]


def _longest_common_prefix(left: Sequence[int], right: Sequence[int]) -> int:
    count = 0
    for a, b in zip(left, right, strict=False):
        if a != b:
            break
        count += 1
    return count


def mask_prompt_and_padding_labels(
    full_input_ids: Any,
    full_attention_mask: Any,
    prompt_input_ids: Any,
    prompt_attention_mask: Any,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> list[list[int]]:
    """Build assistant-only labels with prompt, vision, and pad tokens set to ``ignore_index``."""
    full_ids_rows = _to_int_matrix(full_input_ids)
    full_mask_rows = _to_int_matrix(full_attention_mask)
    prompt_ids_rows = _to_int_matrix(prompt_input_ids)
    prompt_mask_rows = _to_int_matrix(prompt_attention_mask)

    batch_size = len(full_ids_rows)
    if not (
        len(full_mask_rows) == batch_size
        and len(prompt_ids_rows) == batch_size
        and len(prompt_mask_rows) == batch_size
    ):
        raise ValueError(
            "Batch size mismatch across full/prompt input_ids and attention_mask tensors."
        )

    labels: list[list[int]] = []
    for full_ids, full_mask, prompt_ids, prompt_mask in zip(
        full_ids_rows,
        full_mask_rows,
        prompt_ids_rows,
        prompt_mask_rows,
        strict=True,
    ):
        if len(full_ids) != len(full_mask):
            raise ValueError("full_input_ids and full_attention_mask row lengths must match.")
        if len(prompt_ids) != len(prompt_mask):
            raise ValueError("prompt_input_ids and prompt_attention_mask row lengths must match.")

        full_active_indices = [idx for idx, mask_val in enumerate(full_mask) if mask_val != 0]
        full_active_ids = [full_ids[idx] for idx in full_active_indices]
        prompt_active_ids = [
            tok for tok, mask_val in zip(prompt_ids, prompt_mask, strict=True) if mask_val != 0
        ]

        if not prompt_active_ids:
            raise ValueError("Prompt sequence has no active tokens.")
        if len(full_active_ids) <= len(prompt_active_ids):
            raise ValueError("Full sequence must contain assistant tokens beyond the prompt.")

        lcp = _longest_common_prefix(full_active_ids, prompt_active_ids)
        if lcp == len(prompt_active_ids):
            mask_len = lcp
        elif lcp == len(prompt_active_ids) - 1 and len(prompt_active_ids) >= 2:
            # Handles rare BPE boundary token merges without masking assistant output tokens.
            mask_len = lcp
        else:
            raise ValueError(
                f"Prompt tokens do not match prefix of full sequence "
                f"(matched {lcp}/{len(prompt_active_ids)} tokens)."
            )

        row_labels = [ignore_index] * len(full_ids)
        for pos in full_active_indices[mask_len:]:
            row_labels[pos] = full_ids[pos]
        labels.append(row_labels)

    return labels


def _wrap_labels_like(labels: list[list[int]], reference: Any) -> Any:
    if type(reference).__module__.startswith("torch"):
        import torch

        return torch.tensor(labels, dtype=torch.long)
    if isinstance(reference, np.ndarray):
        return np.asarray(labels, dtype=np.int64)
    return labels


class InvoiceVLMDataset:
    """Lazy map-style dataset loading canonical invoice JSONL records and RGB images."""

    def __init__(
        self,
        jsonl_path: Path | str,
        *,
        image_root: Path | str | None = None,
        seed: int = DEFAULT_SEED,
        shuffle: bool = False,
        limit: int | None = None,
        validate_targets: bool = True,
    ) -> None:
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be >= 1 when provided, got {limit}.")

        self._jsonl_path = Path(jsonl_path)
        self._image_root = Path(image_root) if image_root is not None else None
        self._seed = seed

        raw_records = read_jsonl(self._jsonl_path)
        entries: list[tuple[dict[str, Any], str]] = []
        for record in raw_records:
            image_path = record.get("image_path")
            if not isinstance(image_path, str) or not image_path:
                raise ValueError(f"Record {record.get('id')!r} is missing a valid 'image_path'.")
            target_json = record.get("target_json")
            if not isinstance(target_json, Mapping):
                raise ValueError(f"Record {record.get('id')!r} is missing mapping 'target_json'.")
            target_text = (
                format_target_json(target_json)
                if validate_targets
                else json.dumps(target_json, ensure_ascii=False, separators=(",", ":"))
            )
            entries.append((record, target_text))

        if shuffle:
            random.Random(seed).shuffle(entries)
        if limit is not None:
            entries = entries[:limit]

        self._entries = entries

    @property
    def jsonl_path(self) -> Path:
        """Path to the source canonical JSONL file."""
        return self._jsonl_path

    @property
    def seed(self) -> int:
        """Deterministic shuffle seed configured for this dataset."""
        return self._seed

    @property
    def records(self) -> list[dict[str, Any]]:
        """Ordered list of underlying JSONL record dicts."""
        return [record for record, _ in self._entries]

    def __len__(self) -> int:
        return len(self._entries)

    def _resolve_image_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if self._image_root is not None and not path.is_absolute():
            return self._image_root / path
        return path

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, target_text = self._entries[index]
        img_path = self._resolve_image_path(record["image_path"])
        if not img_path.is_file():
            raise FileNotFoundError(f"Invoice image not found for {record.get('id')!r}: {img_path}")
        with Image.open(img_path) as raw_img:
            image = normalize_image(raw_img)
        return {
            "id": record.get("id"),
            "source": record.get("source"),
            "template_id": record.get("template_id"),
            "image": image,
            "target_text": target_text,
        }


class VLMInvoiceDataCollator:
    """Multimodal chat-template collator producing assistant-only masked labels."""

    def __init__(
        self,
        processor: Any,
        *,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        min_pixels: int | None = None,
        return_tensors: str | None = "pt",
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        configure_processor_max_pixels(processor, max_pixels, min_pixels=min_pixels)
        self.processor = processor
        self.max_pixels = max_pixels
        self.return_tensors = return_tensors
        self.ignore_index = ignore_index

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        images: list[Image.Image] = []
        prompt_texts: list[str] = []
        full_texts: list[str] = []

        for item in features:
            image = cap_image_pixels(normalize_image(item["image"]), self.max_pixels)
            if "target_text" in item and isinstance(item["target_text"], str):
                target_text = item["target_text"]
            else:
                target_text = format_target_json(item["target_json"])

            prompt_msgs, full_msgs = build_training_messages(image, target_text)
            prompt_texts.append(
                self.processor.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            full_texts.append(
                self.processor.apply_chat_template(
                    full_msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
            images.append(image)

        processor_kwargs: dict[str, Any] = {"padding": True}
        if self.return_tensors is not None:
            processor_kwargs["return_tensors"] = self.return_tensors

        full_batch = dict(self.processor(text=full_texts, images=images, **processor_kwargs))
        prompt_batch = dict(self.processor(text=prompt_texts, images=images, **processor_kwargs))

        labels_list = mask_prompt_and_padding_labels(
            full_batch["input_ids"],
            full_batch["attention_mask"],
            prompt_batch["input_ids"],
            prompt_batch["attention_mask"],
            ignore_index=self.ignore_index,
        )
        full_batch["labels"] = _wrap_labels_like(labels_list, full_batch["input_ids"])
        return full_batch
