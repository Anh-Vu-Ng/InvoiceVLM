"""Canonical prompt and schema contract shared across training and inference."""

import json
from typing import Any

from src.schemas.invoice import InvoiceExtraction

CANONICAL_SCHEMA_TEMPLATE = """{
  "vendor_name": "string | null",
  "vendor_tax_id": "string | null",
  "invoice_number": "string | null",
  "invoice_date": "YYYY-MM-DD | null",
  "due_date": "YYYY-MM-DD | null",
  "currency": "ISO 4217 3-letter code | null",
  "subtotal": "number string | null",
  "discount_amount": "non-negative number string | null",
  "shipping_amount": "number string | null",
  "tax_amount": "number string | null",
  "total_amount": "number string | null",
  "line_items": [
    {
      "description": "string",
      "quantity": "number string | null",
      "unit_price": "number string | null",
      "tax_rate": "percentage number string without % | null",
      "amount": "number string | null"
    }
  ]
}"""

SYSTEM_PROMPT = (
    "You are a precise B2B invoice extraction engine. "
    "Return ONLY a single valid JSON object matching the requested schema, with no markdown "
    "fences or extra prose. Use null for any field not printed on the invoice — never guess or "
    "fabricate values. Copy printed monetary numbers faithfully (do not recalculate totals to "
    "override printed values). Format dates as ISO YYYY-MM-DD when unambiguous, currency as an "
    "uppercase ISO 4217 3-letter code (e.g. USD, EUR, GBP, JPY, VND), and discount_amount as a "
    "positive number. Extract all line_items in reading order using null for unprinted columns."
)

USER_PROMPT = (
    "Extract the structured invoice data from this single invoice page into a single valid JSON "
    "object matching this exact schema:\n"
    f"{CANONICAL_SCHEMA_TEMPLATE}"
)


def get_canonical_schema_json() -> str:
    """Return the canonical ``InvoiceExtraction`` JSON Schema as a formatted string."""
    return json.dumps(InvoiceExtraction.model_json_schema(), indent=2)


def build_vlm_messages(image: Any = None) -> list[dict[str, Any]]:
    """Build chat-template messages shared by zero-shot, QLoRA inference, and training."""
    image_content: dict[str, Any] = (
        {"type": "image", "image": image} if image is not None else {"type": "image"}
    )
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                image_content,
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]
