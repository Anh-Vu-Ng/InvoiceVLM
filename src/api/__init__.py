"""Inference backends and canonical prompt exports for InvoiceVLM-IDP."""

from src.api.inference import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_HF_BASE_MODEL,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_PIXELS,
    GeminiFreeBackend,
    HfQloraBackend,
    InvoiceInferenceBackend,
    MockDemoBackend,
    RawPrediction,
    create_backend,
    extract_invoice_document,
    extract_invoice_page,
)
from src.api.prompts import (
    CANONICAL_SCHEMA_TEMPLATE,
    SYSTEM_PROMPT,
    USER_PROMPT,
    build_vlm_messages,
    get_canonical_schema_json,
)

__all__ = [
    "CANONICAL_SCHEMA_TEMPLATE",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_HF_BASE_MODEL",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_MAX_PIXELS",
    "SYSTEM_PROMPT",
    "USER_PROMPT",
    "GeminiFreeBackend",
    "HfQloraBackend",
    "InvoiceInferenceBackend",
    "MockDemoBackend",
    "RawPrediction",
    "build_vlm_messages",
    "create_backend",
    "extract_invoice_document",
    "extract_invoice_page",
    "get_canonical_schema_json",
]
