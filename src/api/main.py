"""FastAPI serving layer for single-image and multi-page PDF invoice extraction."""

import os
import time
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.api.inference import (
    InvoiceInferenceBackend,
    create_backend,
    extract_invoice_page,
)
from src.data.preprocess import (
    DEFAULT_DPI,
    MAX_PAGES,
    SUPPORTED_EXTENSIONS,
    rasterize_document,
)
from src.schemas.invoice import ExtractionResponse, InvoiceExtraction
from src.validation.page_merger import merge_and_reconcile
from src.validation.reconciler import DEFAULT_TOLERANCE

DEFAULT_CONFIG_PATH = Path("configs/eval_config.yaml")
DEFAULT_WEB_DIR = Path("web")
DEFAULT_MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MiB


class HealthResponse(BaseModel):
    """Health check payload reporting active backend metadata and upload limits."""

    status: Literal["ok"] = "ok"
    backend: str
    model_name: str
    max_pages: int = Field(ge=1)
    max_file_size_mb: float = Field(gt=0.0)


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
        os.environ.setdefault(clean_key, value.strip().strip('"').strip("'"))


def _load_service_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration mapping, failing loudly if malformed or explicitly missing."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Service config not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}.")
    return loaded


def _parse_tolerances(
    config: Mapping[str, Any],
) -> tuple[dict[str, Decimal] | None, Decimal]:
    section = config.get("reconciliation") or {}
    default_tol = Decimal(str(section.get("default_tolerance", DEFAULT_TOLERANCE)))
    raw_map = section.get("currency_tolerances")
    if isinstance(raw_map, Mapping):
        currency_tols = {str(code).upper(): Decimal(str(val)) for code, val in raw_map.items()}
        return currency_tols, default_tol
    return None, default_tol


def _resolve_max_file_size_bytes(override: int | None) -> int:
    if override is not None:
        if override < 1:
            raise ValueError(f"max_file_size_bytes must be >= 1, got {override}.")
        return override
    env_mb = os.environ.get("INVOICE_VLM_MAX_FILE_SIZE_MB")
    if env_mb:
        size_mb = float(env_mb)
        if size_mb <= 0:
            raise ValueError(f"INVOICE_VLM_MAX_FILE_SIZE_MB must be > 0, got {size_mb}.")
        return int(size_mb * 1024 * 1024)
    return DEFAULT_MAX_FILE_SIZE_BYTES


def _resolve_backend(
    backend: InvoiceInferenceBackend | None,
    config: Mapping[str, Any],
) -> InvoiceInferenceBackend:
    if backend is not None:
        return backend
    backend_name = os.environ.get("INVOICE_VLM_BACKEND") or str(config.get("backend", "mock_demo"))
    overrides: dict[str, Any] = {}
    if backend_name == "hf_qlora":
        adapter_path = os.environ.get("INVOICE_VLM_ADAPTER_PATH")
        if adapter_path:
            overrides["adapter_path"] = adapter_path
    elif backend_name == "gemini_free":
        gemini_model = os.environ.get("INVOICE_VLM_GEMINI_MODEL")
        if gemini_model:
            overrides["model_name"] = gemini_model
    return create_backend(backend_name, config, **overrides)


def _extract_pages_and_reconcile(
    pages: list[Image.Image],
    backend: InvoiceInferenceBackend,
    *,
    currency_tolerances: dict[str, Decimal] | None,
    default_tolerance: Decimal,
    start_ts: float,
) -> ExtractionResponse:
    """Run per-page extraction, deterministic merge, and financial reconciliation."""
    api_error_types: tuple[type[BaseException], ...] = (RuntimeError, OSError)
    if backend.backend_name == "gemini_free":
        from google.genai import errors

        api_error_types = (RuntimeError, OSError, errors.APIError)

    extractions: list[InvoiceExtraction] = []
    for page_image in pages:
        try:
            extraction, _ = extract_invoice_page(backend, page_image)
        except ValueError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Inference backend returned invalid extraction payload: {exc}",
            ) from exc
        except api_error_types as exc:
            raise HTTPException(
                status_code=502,
                detail="Inference backend request failed.",
            ) from exc
        extractions.append(extraction)

    merged, reconciliation = merge_and_reconcile(
        extractions,
        currency_tolerances=currency_tolerances,
        default_tolerance=default_tolerance,
    )
    latency_ms = (time.perf_counter() - start_ts) * 1000.0
    return ExtractionResponse(
        extraction=merged,
        reconciliation=reconciliation,
        pages_processed=len(pages),
        backend=backend.backend_name,
        latency_ms=latency_ms,
    )


def create_app(
    *,
    backend: InvoiceInferenceBackend | None = None,
    config_path: Path | str | None = None,
    web_dir: Path | str | None = None,
    max_pages: int | None = None,
    dpi: int | None = None,
    max_file_size_bytes: int | None = None,
) -> FastAPI:
    """Create and configure the ``InvoiceVLM-IDP`` FastAPI application."""
    _load_dotenv()

    env_config = os.environ.get("INVOICE_VLM_CONFIG")
    resolved_config_path = Path(config_path or env_config or DEFAULT_CONFIG_PATH)
    config = _load_service_config(resolved_config_path)

    pdf_cfg = config.get("pdf") or {}
    resolved_dpi = dpi if dpi is not None else int(pdf_cfg.get("dpi", DEFAULT_DPI))
    resolved_max_pages = (
        max_pages if max_pages is not None else int(pdf_cfg.get("max_pages", MAX_PAGES))
    )
    resolved_max_bytes = _resolve_max_file_size_bytes(max_file_size_bytes)
    max_file_size_mb = round(resolved_max_bytes / (1024 * 1024), 2)
    currency_tolerances, default_tolerance = _parse_tolerances(config)
    active_backend = _resolve_backend(backend, config)

    application = FastAPI(
        title="InvoiceVLM-IDP",
        version="0.1.0",
        description=(
            "Structured B2B invoice extraction with deterministic financial reconciliation."
        ),
    )

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            backend=active_backend.backend_name,
            model_name=active_backend.model_name,
            max_pages=resolved_max_pages,
            max_file_size_mb=max_file_size_mb,
        )

    @application.post("/extract", response_model=ExtractionResponse)
    async def extract(file: UploadFile = File(...)) -> ExtractionResponse:  # noqa: B008
        filename = (file.filename or "").strip()
        try:
            if not filename:
                raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")
            ext = Path(filename).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type {ext!r}. Allowed: {allowed}.",
                )
            raw_bytes = await file.read(resolved_max_bytes + 1)
        finally:
            await file.close()

        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > resolved_max_bytes:
            raise HTTPException(
                status_code=400,
                detail=(f"Uploaded file exceeds maximum allowed size ({max_file_size_mb:.2f} MB)."),
            )

        start_ts = time.perf_counter()
        try:
            pages = await run_in_threadpool(
                rasterize_document,
                raw_bytes,
                filename=filename,
                dpi=resolved_dpi,
                max_pages=resolved_max_pages,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await run_in_threadpool(
            _extract_pages_and_reconcile,
            pages,
            active_backend,
            currency_tolerances=currency_tolerances,
            default_tolerance=default_tolerance,
            start_ts=start_ts,
        )

    resolved_web_dir = Path(web_dir) if web_dir is not None else DEFAULT_WEB_DIR
    if resolved_web_dir.is_dir():
        application.mount(
            "/",
            StaticFiles(directory=str(resolved_web_dir), html=True),
            name="web",
        )

    return application


app = create_app()
