"""Unit tests for VLM chat-template dataset, max_pixels config, and assistant-only masking."""

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from src.api.prompts import SYSTEM_PROMPT, USER_PROMPT
from src.data.preprocess import cap_image_pixels
from src.schemas.invoice import InvoiceExtraction, LineItem
from src.training import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    IGNORE_INDEX,
    InvoiceVLMDataset,
    VLMInvoiceDataCollator,
    build_training_messages,
    configure_processor_max_pixels,
    format_target_json,
    mask_prompt_and_padding_labels,
)

TRAIN_CONFIG_PATH = Path("configs/train_qlora_t4.yaml")
TRAIN_JSONL_PATH = Path("data/processed/train.jsonl")
VAL_JSONL_PATH = Path("data/processed/val.jsonl")


def _sample_target_dict(vendor: str = "Acme Ltd", total: str = "110.00") -> dict[str, Any]:
    return {
        "vendor_name": vendor,
        "vendor_tax_id": "US-99-1234567",
        "invoice_number": "INV-001",
        "invoice_date": "2026-01-10",
        "due_date": "2026-02-10",
        "currency": "USD",
        "subtotal": "100.00",
        "discount_amount": None,
        "shipping_amount": None,
        "tax_amount": "10.00",
        "total_amount": total,
        "line_items": [
            {
                "description": "Analytics Plan",
                "quantity": "1",
                "unit_price": "100.00",
                "tax_rate": None,
                "amount": "100.00",
            }
        ],
    }


def _make_rgb_image(
    size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (240, 240, 240)
):
    return Image.new("RGB", size, color)


class _FakeV5ImageProcessor:
    def __init__(self, longest_edge: int = 12845056, shortest_edge: int = 3136) -> None:
        self.size = {
            "longest_edge": longest_edge,
            "shortest_edge": shortest_edge,
            "other_flag": True,
        }


class _FakeV4ImageProcessor:
    def __init__(self, max_pixels: int = 12845056, min_pixels: int = 3136) -> None:
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels


@dataclass
class _FakeSizeDict:
    """Mimics transformers v5 SizeDict where isinstance(size, dict) is False."""

    height: int | None = None
    width: int | None = None
    longest_edge: int = 16777216
    shortest_edge: int = 65536


@dataclass(frozen=True)
class _FakeFrozenSizeDict:
    longest_edge: int = 16777216
    shortest_edge: int = 65536


class _FakeSizeDictImageProcessor:
    def __init__(self, size: Any) -> None:
        self.size = size


class _FakeHybridV5ImageProcessor:
    def __init__(
        self,
        longest_edge: int = 16777216,
        shortest_edge: int = 65536,
        max_pixels: int = 16777216,
        min_pixels: int = 65536,
    ) -> None:
        self.size = {"longest_edge": longest_edge, "shortest_edge": shortest_edge}
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels


class _FakeQwenVLProcessor:
    """Lightweight character-level Qwen3-VL processor fake supporting variable image tokens."""

    PAD_TOKEN_ID = 0
    IMAGE_PAD_TOKEN = "<|image_pad|>"
    IMAGE_PAD_TOKEN_ID = 151655
    IM_START_ID = 151644
    IM_END_ID = 151645

    def __init__(
        self,
        *,
        padding_side: str = "right",
        image_processor: Any | None = None,
    ) -> None:
        self.padding_side = padding_side
        self.image_processor = (
            image_processor if image_processor is not None else _FakeV5ImageProcessor()
        )
        self._id_to_str: dict[int, str] = {
            self.PAD_TOKEN_ID: "<|endoftext|>",
            self.IMAGE_PAD_TOKEN_ID: self.IMAGE_PAD_TOKEN,
            self.IM_START_ID: "<|im_start|>",
            self.IM_END_ID: "<|im_end|>",
        }
        self._str_to_id: dict[str, int] = {v: k for k, v in self._id_to_str.items()}
        self._next_id = 10

    def _encode_text(self, text: str) -> list[int]:
        ids: list[int] = []
        specials = (
            "<|im_start|>",
            "<|im_end|>",
            self.IMAGE_PAD_TOKEN,
        )
        pos = 0
        while pos < len(text):
            matched = False
            for tok in specials:
                if text.startswith(tok, pos):
                    ids.append(self._str_to_id[tok])
                    pos += len(tok)
                    matched = True
                    break
            if matched:
                continue
            ch = text[pos]
            if ch not in self._str_to_id:
                tok_id = self._next_id
                self._next_id += 1
                self._str_to_id[ch] = tok_id
                self._id_to_str[tok_id] = ch
            ids.append(self._str_to_id[ch])
            pos += 1
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._id_to_str[tok] for tok in token_ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            parts.append(f"<|im_start|>{role}\n")
            for item in msg["content"]:
                if item["type"] == "image":
                    parts.append(f"<|vision_start|>{self.IMAGE_PAD_TOKEN}<|vision_end|>")
                elif item["type"] == "text":
                    parts.append(item["text"])
            parts.append("<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(
        self,
        *,
        text: list[str],
        images: list[Image.Image],
        padding: bool = True,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        assert padding is True
        assert len(text) == len(images)

        encoded_rows: list[list[int]] = []
        grid_rows: list[list[int]] = []
        for raw_text, img in zip(text, images, strict=True):
            # Vary number of vision tokens deterministically by image width/height.
            vision_tokens = max(2, (img.width // 32) + (img.height // 32))
            expanded = raw_text.replace(
                self.IMAGE_PAD_TOKEN,
                self.IMAGE_PAD_TOKEN * vision_tokens,
            )
            encoded_rows.append(self._encode_text(expanded))
            grid_rows.append([1, max(1, img.height // 32), max(1, img.width // 32)])

        max_len = max(len(row) for row in encoded_rows)
        padded_ids: list[list[int]] = []
        padded_masks: list[list[int]] = []
        for row in encoded_rows:
            pad_len = max_len - len(row)
            if self.padding_side == "left":
                padded_ids.append([self.PAD_TOKEN_ID] * pad_len + row)
                padded_masks.append([0] * pad_len + [1] * len(row))
            else:
                padded_ids.append(row + [self.PAD_TOKEN_ID] * pad_len)
                padded_masks.append([1] * len(row) + [0] * pad_len)

        pixel_values = [[float(img.width), float(img.height)] for img in images]
        if return_tensors == "np":
            return {
                "input_ids": np.asarray(padded_ids, dtype=np.int64),
                "attention_mask": np.asarray(padded_masks, dtype=np.int64),
                "pixel_values": np.asarray(pixel_values, dtype=np.float32),
                "image_grid_thw": np.asarray(grid_rows, dtype=np.int64),
            }
        return {
            "input_ids": padded_ids,
            "attention_mask": padded_masks,
            "pixel_values": pixel_values,
            "image_grid_thw": grid_rows,
        }


class TestTrainingMessagesAndFormatting:
    def test_format_target_json_is_compact_and_roundtrips(self) -> None:
        raw = _sample_target_dict(vendor="Café B2B GmbH")
        formatted = format_target_json(raw)

        assert "\n" not in formatted
        assert ": " not in formatted
        assert ", " not in formatted
        assert "Café B2B GmbH" in formatted

        parsed = InvoiceExtraction.model_validate_json(formatted)
        assert parsed.vendor_name == "Café B2B GmbH"
        assert parsed.total_amount == Decimal("110.00")

        model_instance = InvoiceExtraction(
            vendor_name="Model Direct Co",
            total_amount=Decimal("25.50"),
            line_items=[LineItem(description="Item A", amount=Decimal("25.50"))],
        )
        formatted_model = format_target_json(model_instance)
        assert json.loads(formatted_model)["total_amount"] == "25.50"

    def test_format_target_json_rejects_invalid_target(self) -> None:
        with pytest.raises(ValueError):
            format_target_json({"total_amount": "not-a-number", "line_items": []})

    def test_build_training_messages_reuses_canonical_prompts(self) -> None:
        img = _make_rgb_image()
        target_text = format_target_json(_sample_target_dict())
        prompt_msgs, full_msgs = build_training_messages(img, target_text)

        assert len(prompt_msgs) == 2
        assert prompt_msgs[0]["role"] == "system"
        assert prompt_msgs[0]["content"][0]["text"] == SYSTEM_PROMPT
        assert prompt_msgs[1]["role"] == "user"
        assert prompt_msgs[1]["content"][0] == {"type": "image", "image": img}
        assert prompt_msgs[1]["content"][1]["text"] == USER_PROMPT

        assert len(full_msgs) == 3
        assert full_msgs[:2] == prompt_msgs
        assert full_msgs[2] == {
            "role": "assistant",
            "content": [{"type": "text", "text": target_text}],
        }


class TestMaxPixelsConfig:
    def test_configure_processor_v5_size_dict(self) -> None:
        img_proc = _FakeV5ImageProcessor()
        processor = _FakeQwenVLProcessor(image_processor=img_proc)

        configure_processor_max_pixels(processor, max_pixels=DEFAULT_MAX_PIXELS)

        assert img_proc.size["longest_edge"] == DEFAULT_MAX_PIXELS
        assert img_proc.size["shortest_edge"] == DEFAULT_MIN_PIXELS
        assert img_proc.size["other_flag"] is True

    def test_configure_processor_v5_caps_shortest_edge_to_max_pixels(self) -> None:
        img_proc = _FakeV5ImageProcessor()
        processor = _FakeQwenVLProcessor(image_processor=img_proc)

        configure_processor_max_pixels(processor, max_pixels=100_000)

        assert img_proc.size["longest_edge"] == 100_000
        assert img_proc.size["shortest_edge"] == 100_000

    def test_configure_processor_v4_fallback(self) -> None:
        img_proc = _FakeV4ImageProcessor()
        processor = _FakeQwenVLProcessor(image_processor=img_proc)

        configure_processor_max_pixels(processor, max_pixels=589824, min_pixels=131072)

        assert img_proc.max_pixels == 589824
        assert img_proc.min_pixels == 131072

    def test_configure_processor_updates_mutable_sizedict(self) -> None:
        size_obj = _FakeSizeDict()
        img_proc = _FakeSizeDictImageProcessor(size=size_obj)
        processor = _FakeQwenVLProcessor(image_processor=img_proc)

        assert not isinstance(img_proc.size, dict)
        configure_processor_max_pixels(processor, max_pixels=DEFAULT_MAX_PIXELS)

        assert img_proc.size.longest_edge == DEFAULT_MAX_PIXELS
        assert img_proc.size.shortest_edge == DEFAULT_MIN_PIXELS

    def test_configure_processor_replaces_frozen_sizedict(self) -> None:
        size_obj = _FakeFrozenSizeDict()
        img_proc = _FakeSizeDictImageProcessor(size=size_obj)
        processor = _FakeQwenVLProcessor(image_processor=img_proc)

        configure_processor_max_pixels(processor, max_pixels=DEFAULT_MAX_PIXELS)

        assert isinstance(img_proc.size, dict)
        assert img_proc.size["longest_edge"] == DEFAULT_MAX_PIXELS
        assert img_proc.size["shortest_edge"] == DEFAULT_MIN_PIXELS

    def test_configure_processor_updates_both_size_and_pixel_attrs(self) -> None:
        img_proc = _FakeHybridV5ImageProcessor()
        processor = _FakeQwenVLProcessor(image_processor=img_proc)

        configure_processor_max_pixels(processor, max_pixels=DEFAULT_MAX_PIXELS)

        assert img_proc.size["longest_edge"] == DEFAULT_MAX_PIXELS
        assert img_proc.size["shortest_edge"] == DEFAULT_MIN_PIXELS
        assert img_proc.max_pixels == DEFAULT_MAX_PIXELS
        assert img_proc.min_pixels == DEFAULT_MIN_PIXELS

    def test_cap_image_pixels_noop_downscale_extreme_aspect_and_validation(self) -> None:
        small = _make_rgb_image((595, 841))
        assert cap_image_pixels(small, max_pixels=DEFAULT_MAX_PIXELS) is small

        huge = _make_rgb_image((1875, 2339))
        capped = cap_image_pixels(huge, max_pixels=DEFAULT_MAX_PIXELS)
        assert capped.width * capped.height <= DEFAULT_MAX_PIXELS
        assert abs((huge.width / huge.height) - (capped.width / capped.height)) < 0.02

        strip = _make_rgb_image((4000, 20))
        capped_strip = cap_image_pixels(strip, max_pixels=1000, min_side=32)
        assert capped_strip.width * capped_strip.height <= 1000
        assert capped_strip.width >= 1 and capped_strip.height >= 1

        with pytest.raises(ValueError, match="max_pixels"):
            cap_image_pixels(small, max_pixels=0)
        with pytest.raises(ValueError, match="min_side"):
            cap_image_pixels(small, max_pixels=1000, min_side=0)

    @pytest.mark.parametrize(
        ("max_pixels", "min_pixels"),
        [
            (0, None),
            (-100, None),
            (1000, 0),
            (1000, -5),
            (1000, 2000),
        ],
    )
    def test_configure_processor_rejects_invalid_pixels(
        self, max_pixels: int, min_pixels: int | None
    ) -> None:
        processor = _FakeQwenVLProcessor()
        with pytest.raises(ValueError):
            configure_processor_max_pixels(processor, max_pixels=max_pixels, min_pixels=min_pixels)

    def test_collator_applies_yaml_max_pixels(self) -> None:
        cfg = yaml.safe_load(TRAIN_CONFIG_PATH.read_text(encoding="utf-8"))
        yaml_max_pixels = int(cfg["training"]["max_pixels"])
        assert yaml_max_pixels == 589824

        processor = _FakeQwenVLProcessor()
        collator = VLMInvoiceDataCollator(
            processor, max_pixels=yaml_max_pixels, return_tensors="np"
        )
        assert collator.max_pixels == 589824
        assert processor.image_processor.size["longest_edge"] == 589824


class TestAssistantOnlyMasking:
    def test_right_padded_batch_masks_prompt_and_padding(self) -> None:
        full_ids = [[1, 2, 3, 4, 5, 0], [1, 2, 9, 8, 7, 6]]
        full_mask = [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]]
        prompt_ids = [[1, 2, 0], [1, 2, 9]]
        prompt_mask = [[1, 1, 0], [1, 1, 1]]

        labels = mask_prompt_and_padding_labels(full_ids, full_mask, prompt_ids, prompt_mask)
        assert labels == [
            [IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5, IGNORE_INDEX],
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 8, 7, 6],
        ]

    def test_left_padded_batch_masks_prompt_and_padding(self) -> None:
        full_ids = [[0, 0, 1, 2, 3, 4], [1, 2, 9, 8, 7, 6]]
        full_mask = [[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]
        prompt_ids = [[0, 1, 2], [1, 2, 9]]
        prompt_mask = [[0, 1, 1], [1, 1, 1]]

        labels = mask_prompt_and_padding_labels(full_ids, full_mask, prompt_ids, prompt_mask)
        assert labels == [
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 3, 4],
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 8, 7, 6],
        ]

    def test_bpe_boundary_off_by_one_prefix_is_handled(self) -> None:
        # Simulates final prompt newline token merging with first assistant token.
        full_ids = [[10, 11, 99, 21, 22]]
        full_mask = [[1, 1, 1, 1, 1]]
        prompt_ids = [[10, 11, 12]]
        prompt_mask = [[1, 1, 1]]

        labels = mask_prompt_and_padding_labels(full_ids, full_mask, prompt_ids, prompt_mask)
        assert labels == [[IGNORE_INDEX, IGNORE_INDEX, 99, 21, 22]]

    def test_prefix_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="prefix"):
            mask_prompt_and_padding_labels(
                [[1, 2, 3, 4]],
                [[1, 1, 1, 1]],
                [[9, 8, 7]],
                [[1, 1, 1]],
            )

    def test_empty_assistant_target_raises(self) -> None:
        with pytest.raises(ValueError, match="assistant"):
            mask_prompt_and_padding_labels(
                [[1, 2, 3]],
                [[1, 1, 1]],
                [[1, 2, 3]],
                [[1, 1, 1]],
            )

    def test_batch_size_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="Batch size"):
            mask_prompt_and_padding_labels(
                [[1, 2, 3]],
                [[1, 1, 1]],
                [[1, 2], [1, 2]],
                [[1, 1], [1, 1]],
            )


class TestVLMInvoiceDataCollator:
    @pytest.mark.parametrize("padding_side", ["right", "left"])
    @pytest.mark.parametrize("return_tensors", ["np", None])
    def test_collates_variable_vision_tokens_and_masks_only_assistant(
        self,
        padding_side: str,
        return_tensors: str | None,
    ) -> None:
        processor = _FakeQwenVLProcessor(padding_side=padding_side)
        collator = VLMInvoiceDataCollator(
            processor,
            max_pixels=DEFAULT_MAX_PIXELS,
            return_tensors=return_tensors,
        )

        target_a = format_target_json(_sample_target_dict(vendor="Vendor A", total="110.00"))
        target_b = format_target_json(
            _sample_target_dict(vendor="Longer Vendor Name B", total="220.50")
        )
        features = [
            {"image": _make_rgb_image((64, 64)), "target_text": target_a},
            {"image": _make_rgb_image((128, 96)), "target_text": target_b},
        ]
        batch = collator(features)

        assert "labels" in batch
        assert "pixel_values" in batch
        assert "image_grid_thw" in batch

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        if return_tensors == "np":
            assert isinstance(labels, np.ndarray)
            assert labels.dtype == np.int64
            assert labels.shape == input_ids.shape
            id_rows = input_ids.tolist()
            mask_rows = attention_mask.tolist()
            label_rows = labels.tolist()
        else:
            assert isinstance(labels, list)
            assert len(labels) == len(input_ids)
            id_rows = input_ids
            mask_rows = attention_mask
            label_rows = labels

        for row_ids, row_mask, row_labels, expected_target in zip(
            id_rows, mask_rows, label_rows, (target_a, target_b), strict=True
        ):
            assert len(row_ids) == len(row_mask) == len(row_labels)
            # Every padding token and every vision placeholder token must be masked.
            for tok, mask_val, lbl in zip(row_ids, row_mask, row_labels, strict=True):
                if mask_val == 0:
                    assert lbl == IGNORE_INDEX
                if tok == processor.IMAGE_PAD_TOKEN_ID:
                    assert lbl == IGNORE_INDEX

            unmasked = [lbl for lbl in row_labels if lbl != IGNORE_INDEX]
            assert processor.decode(unmasked) == f"{expected_target}<|im_end|>\n"

    def test_collator_supports_raw_target_json_fallback(self) -> None:
        processor = _FakeQwenVLProcessor()
        collator = VLMInvoiceDataCollator(processor, return_tensors=None)
        raw_target = _sample_target_dict(vendor="Fallback Co")
        batch = collator([{"image": _make_rgb_image(), "target_json": raw_target}])

        unmasked = [lbl for lbl in batch["labels"][0] if lbl != IGNORE_INDEX]
        expected = format_target_json(raw_target)
        assert processor.decode(unmasked) == f"{expected}<|im_end|>\n"

    def test_collator_rejects_empty_batch(self) -> None:
        processor = _FakeQwenVLProcessor()
        collator = VLMInvoiceDataCollator(processor, return_tensors=None)
        with pytest.raises(ValueError, match="empty"):
            collator([])

    def test_collator_caps_oversized_image_before_calling_processor(self) -> None:
        seen_sizes: list[tuple[int, int]] = []

        class _RecordingProcessor(_FakeQwenVLProcessor):
            def __call__(
                self,
                *,
                text: list[str],
                images: list[Image.Image],
                padding: bool = True,
                return_tensors: str | None = None,
            ) -> dict[str, Any]:
                seen_sizes.extend(img.size for img in images)
                return super().__call__(
                    text=text,
                    images=images,
                    padding=padding,
                    return_tensors=return_tensors,
                )

        processor = _RecordingProcessor()
        collator = VLMInvoiceDataCollator(
            processor, max_pixels=DEFAULT_MAX_PIXELS, return_tensors=None
        )
        huge_img = _make_rgb_image((1875, 2339))
        collator([{"image": huge_img, "target_text": format_target_json(_sample_target_dict())}])

        assert seen_sizes
        for width, height in seen_sizes:
            assert width * height <= DEFAULT_MAX_PIXELS


class TestInvoiceVLMDataset:
    def test_synthetic_jsonl_lazy_loading_and_deterministic_shuffle(self, tmp_path: Path) -> None:
        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        records = []
        for idx in range(5):
            img_path = img_dir / f"inv_{idx}.png"
            _make_rgb_image((32 + idx * 8, 48)).save(img_path)
            records.append(
                {
                    "id": f"rec_{idx}",
                    "source": "fatura2",
                    "template_id": f"template_{idx:02d}",
                    "split": "train",
                    "image_path": f"imgs/inv_{idx}.png",
                    "target_json": _sample_target_dict(vendor=f"Vendor {idx}"),
                }
            )
        jsonl_path = tmp_path / "train.jsonl"
        jsonl_path.write_text(
            "\n".join(json.dumps(rec) for rec in records) + "\n",
            encoding="utf-8",
        )

        ds_a = InvoiceVLMDataset(jsonl_path, image_root=tmp_path, seed=42, shuffle=True, limit=3)
        ds_b = InvoiceVLMDataset(jsonl_path, image_root=tmp_path, seed=42, shuffle=True, limit=3)
        ds_c = InvoiceVLMDataset(jsonl_path, image_root=tmp_path, seed=99, shuffle=True, limit=3)

        assert len(ds_a) == 3
        assert ds_a.jsonl_path == jsonl_path
        assert ds_a.seed == 42
        assert [r["id"] for r in ds_a.records] == [r["id"] for r in ds_b.records]
        assert [r["id"] for r in ds_a.records] != [r["id"] for r in ds_c.records]

        sample = ds_a[0]
        assert isinstance(sample["image"], Image.Image)
        assert sample["image"].mode == "RGB"
        assert sample["id"] == ds_a.records[0]["id"]
        InvoiceExtraction.model_validate_json(sample["target_text"])

    def test_dataset_fails_fast_on_invalid_limit_target_or_missing_image(
        self, tmp_path: Path
    ) -> None:
        bad_jsonl = tmp_path / "bad.jsonl"
        bad_jsonl.write_text(
            json.dumps(
                {
                    "id": "bad_1",
                    "source": "fatura2",
                    "template_id": "t1",
                    "split": "train",
                    "image_path": "missing.png",
                    "target_json": {"total_amount": "oops", "line_items": []},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            InvoiceVLMDataset(bad_jsonl, validate_targets=True)

        ds_unchecked = InvoiceVLMDataset(bad_jsonl, image_root=tmp_path, validate_targets=False)
        with pytest.raises(FileNotFoundError):
            _ = ds_unchecked[0]

        with pytest.raises(ValueError):
            InvoiceVLMDataset(bad_jsonl, limit=0, validate_targets=False)

    @pytest.mark.skipif(
        not (TRAIN_JSONL_PATH.is_file() and VAL_JSONL_PATH.is_file()),
        reason="Processed train/val JSONL splits not available locally.",
    )
    def test_real_processed_splits_validate_and_collate(self) -> None:
        train_ds = InvoiceVLMDataset(TRAIN_JSONL_PATH, seed=42, shuffle=False)
        val_ds = InvoiceVLMDataset(VAL_JSONL_PATH, seed=42, shuffle=False)

        assert len(train_ds) == 2276
        assert len(val_ds) == 370

        processor = _FakeQwenVLProcessor(padding_side="left")
        collator = VLMInvoiceDataCollator(
            processor,
            max_pixels=DEFAULT_MAX_PIXELS,
            return_tensors="np",
        )
        batch_features = [train_ds[0], val_ds[0]]
        batch = collator(batch_features)

        assert batch["labels"].shape == batch["input_ids"].shape
        for row_idx, item in enumerate(batch_features):
            unmasked = [int(tok) for tok in batch["labels"][row_idx] if tok != IGNORE_INDEX]
            assert processor.decode(unmasked) == f"{item['target_text']}<|im_end|>\n"
