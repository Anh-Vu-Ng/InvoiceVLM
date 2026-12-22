"""QLoRA training dataset, chat-template collation, and loss-masking utilities."""

from src.training.dataset import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_SEED,
    IGNORE_INDEX,
    InvoiceVLMDataset,
    VLMInvoiceDataCollator,
    build_training_messages,
    configure_processor_max_pixels,
    format_target_json,
    mask_prompt_and_padding_labels,
)

__all__ = [
    "DEFAULT_MAX_PIXELS",
    "DEFAULT_MIN_PIXELS",
    "DEFAULT_SEED",
    "IGNORE_INDEX",
    "InvoiceVLMDataset",
    "VLMInvoiceDataCollator",
    "build_training_messages",
    "configure_processor_max_pixels",
    "format_target_json",
    "mask_prompt_and_padding_labels",
]
