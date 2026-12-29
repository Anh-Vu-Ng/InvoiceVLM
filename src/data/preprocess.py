"""Image normalization and PyMuPDF document rasterization utilities."""

import io
import math
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_DPI = 200
MAX_PAGES = 10
SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
SUPPORTED_EXTENSIONS: frozenset[str] = SUPPORTED_IMAGE_EXTENSIONS | {".pdf"}


def normalize_image(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation correction and convert an image to white-backed RGB."""
    transposed = ImageOps.exif_transpose(image)
    has_transparency = transposed.mode in {"RGBA", "LA"} or (
        transposed.mode == "P" and "transparency" in transposed.info
    )
    if has_transparency:
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if transposed.mode != "RGB":
        return transposed.convert("RGB")
    return transposed


def cap_image_pixels(
    image: Image.Image,
    max_pixels: int,
    *,
    min_side: int = 32,
) -> Image.Image:
    """Downscale an image proportionally if ``width * height`` exceeds ``max_pixels``."""
    if max_pixels <= 0:
        raise ValueError(f"max_pixels must be positive, got {max_pixels}.")
    if min_side < 1:
        raise ValueError(f"min_side must be >= 1, got {min_side}.")

    width, height = image.size
    if width * height <= max_pixels:
        return image

    scale = math.sqrt(max_pixels / (width * height))
    new_width = max(min_side, math.floor(width * scale))
    new_height = max(min_side, math.floor(height * scale))
    if new_width * new_height > max_pixels:
        if new_width >= new_height:
            new_width = max(1, max_pixels // new_height)
        else:
            new_height = max(1, max_pixels // new_width)
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def rasterize_pdf_bytes(
    pdf_bytes: bytes,
    *,
    dpi: int = DEFAULT_DPI,
    max_pages: int = MAX_PAGES,
) -> list[Image.Image]:
    """Rasterize PDF bytes into RGB Pillow images using PyMuPDF.

    Raises ``ValueError`` if ``dpi <= 0``, ``max_pages < 1``, the PDF is invalid
    or empty, or the page count exceeds ``max_pages``.
    """
    if dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi}")
    if max_pages < 1:
        raise ValueError(f"max_pages must be at least 1, got {max_pages}")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.EmptyFileError, pymupdf.FileDataError) as exc:
        raise ValueError("Invalid or corrupted PDF file.") from exc

    with doc:
        if doc.page_count == 0:
            raise ValueError("PDF document contains no pages.")
        if doc.page_count > max_pages:
            raise ValueError(
                f"PDF page count ({doc.page_count}) exceeds MAX_PAGES limit ({max_pages})."
            )
        pages: list[Image.Image] = []
        for page in doc:
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            pages.append(Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples))
        return pages


def rasterize_image_bytes(image_bytes: bytes) -> list[Image.Image]:
    """Decode and normalize a single image from raw bytes into a 1-element RGB list."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return [normalize_image(img).copy()]
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc


def rasterize_document(
    source: Path | str | bytes,
    *,
    filename: str | None = None,
    dpi: int = DEFAULT_DPI,
    max_pages: int = MAX_PAGES,
) -> list[Image.Image]:
    """Load an image or multi-page PDF into a list of normalized RGB Pillow images."""
    if isinstance(source, bytes):
        if filename is None:
            raise ValueError("filename is required when rasterizing raw bytes.")
        ext = Path(filename).suffix.lower()
        raw_bytes = source
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Document file not found: {path}")
        ext = path.suffix.lower()
        raw_bytes = path.read_bytes()

    if ext == ".pdf":
        return rasterize_pdf_bytes(raw_bytes, dpi=dpi, max_pages=max_pages)
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return rasterize_image_bytes(raw_bytes)
    raise ValueError(f"Unsupported file extension {ext!r}. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")
