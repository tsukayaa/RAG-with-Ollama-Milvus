#!/usr/bin/env python3
"""
src/ingestion/loader.py

Production-oriented loader for the RAG project.

Responsibilities:
- Scan data/raw/ for PDFs and image files
- Extract selectable text from PDFs (LangChain PyPDFLoader preferred)
- Fallback to pdfplumber for text PDFs
- If PDF looks scanned / low text => convert pages to images and OCR via pytesseract
- OCR for image files (.png/.jpg/.jpeg/.tiff, etc.)
- Save outputs to data/processed/<source>.txt with a small metadata header
- Idempotent: will not reprocess existing outputs unless --force is used

Usage:
    python src/ingestion/loader.py                # process all files under data/raw/
    python src/ingestion/loader.py --file path    # process single file
    python src/ingestion/loader.py --force        # force reprocess even if output exists
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

# --------------------
# CONFIGURABLE CONSTANTS (industry standard: keep things here)
# --------------------
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# OCR
TESSERACT_LANG = None          # e.g., "eng" or "ind" (None -> default)
PDF2IMAGE_DPI = 300            # DPI for pdf2image conversion for OCR fallback

# Heuristics
SCANNED_TEXT_THRESHOLD = 200   # if extracted text length < threshold -> consider scanned

# File handling
SUPPORTED_PDF_EXT = ".pdf"
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif"}

# Logging
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"

# --------------------
# Setup logging
# --------------------
logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger("loader")

# --------------------
# Optional imports (graceful fallback)
# --------------------
HAS_LANGCHAIN = False
try:
    from langchain.document_loaders import PyPDFLoader  # type: ignore
    HAS_LANGCHAIN = True
except Exception:
    logger.debug("LangChain PyPDFLoader not available; will fallback to pdfplumber for PDFs")

try:
    import pdfplumber  # type: ignore
except Exception as e:
    logger.debug(f"pdfplumber import failed: {e}")

try:
    from pdf2image import convert_from_path  # type: ignore
except Exception:
    logger.debug("pdf2image not available; OCR fallback on scanned PDFs may fail")

try:
    from PIL import Image  # type: ignore
except Exception:
    logger.debug("Pillow (PIL) not available; image OCR may fail")

try:
    import pytesseract  # type: ignore
except Exception:
    logger.debug("pytesseract not available; OCR will not work")

# --------------------
# Helpers
# --------------------
def ensure_dirs() -> None:
    """Ensure raw & processed directories exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _processed_path_for(source_path: Path) -> Path:
    """Map source file -> processed .txt path."""
    return PROCESSED_DIR / f"{source_path.stem}.txt"


def _write_processed_text(dest: Path, source_name: str, extracted_text: str, used_ocr: bool) -> None:
    """Write extracted text to destination file with a small metadata header."""
    header = f"Source: {source_name}\nExtractedWithOCR: {used_ocr}\n\n"
    dest.write_text(header + extracted_text, encoding="utf-8")
    logger.info("Saved processed text: %s", dest)


# --------------------
# Extraction Strategies
# --------------------
def extract_text_with_langchain(pdf_path: Path) -> str:
    """Use LangChain's PyPDFLoader to extract text. Raises RuntimeError if not available."""
    if not HAS_LANGCHAIN:
        raise RuntimeError("LangChain's PyPDFLoader is not available in this environment.")
    logger.debug("Extracting with LangChain PyPDFLoader: %s", pdf_path)
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    texts = [d.page_content for d in docs]
    return "\n\n".join(texts)


def extract_text_with_pdfplumber(pdf_path: Path) -> str:
    """Extract text using pdfplumber (good for text-based PDFs)."""
    logger.debug("Extracting with pdfplumber: %s", pdf_path)
    try:
        import pdfplumber  # local import for test isolation
    except Exception as e:
        raise RuntimeError(f"pdfplumber not installed: {e}") from e

    pieces: List[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for idx, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ""
            pieces.append(page_text)
            logger.debug("pdfplumber: page %d len=%d", idx, len(page_text))
    return "\n\n".join(pieces)


def ocr_pdf(pdf_path: Path, dpi: int = PDF2IMAGE_DPI, tesseract_lang: Optional[str] = TESSERACT_LANG) -> str:
    """Convert PDF pages to images using pdf2image and run pytesseract on each page."""
    logger.info("Performing OCR on PDF: %s (dpi=%d)", pdf_path, dpi)
    try:
        from pdf2image import convert_from_path
    except Exception as e:
        raise RuntimeError("pdf2image not available for OCR fallback") from e

    try:
        import pytesseract
    except Exception as e:
        raise RuntimeError("pytesseract not installed for OCR") from e

    text_pages: List[str] = []
    images = convert_from_path(str(pdf_path), dpi=dpi)
    for i, img in enumerate(images):
        page_text = pytesseract.image_to_string(img, lang=tesseract_lang) if tesseract_lang else pytesseract.image_to_string(img)
        logger.debug("OCR page %d length=%d", i, len(page_text))
        text_pages.append(page_text)
    return "\n\n".join(text_pages)


def ocr_image(image_path: Path, tesseract_lang: Optional[str] = TESSERACT_LANG) -> str:
    """Run pytesseract OCR on an image file."""
    logger.info("Performing OCR on image: %s", image_path)
    try:
        from PIL import Image
        import pytesseract
    except Exception as e:
        raise RuntimeError("Pillow or pytesseract not installed for image OCR") from e

    img = Image.open(image_path)
    text = pytesseract.image_to_string(img, lang=tesseract_lang) if tesseract_lang else pytesseract.image_to_string(img)
    logger.debug("OCR image length=%d", len(text))
    return text


def is_scanned_pdf(extracted_text: str, threshold: int = SCANNED_TEXT_THRESHOLD) -> bool:
    """Heuristic: if extracted text length below threshold, treat as scanned PDF."""
    if not extracted_text:
        return True
    return len(extracted_text.strip()) < threshold


# --------------------
# High-level processing functions
# --------------------
def process_pdf(pdf_path: Path, force: bool = False) -> Path:
    """
    Extract text for a PDF file and save output .txt.
    Workflow:
      1) try LangChain PyPDFLoader
      2) fallback to pdfplumber
      3) if text is too short -> OCR via pdf2image + pytesseract
    Returns path to the processed .txt
    """
    out_path = _processed_path_for(pdf_path)
    if out_path.exists() and not force:
        logger.info("Output exists, skipping (use --force to override): %s", out_path)
        return out_path

    logger.info("Processing PDF: %s", pdf_path)
    text = ""
    used_ocr = False

    # Try the best-first approach
    try:
        if HAS_LANGCHAIN:
            logger.debug("Attempt LangChain extraction for %s", pdf_path)
            text = extract_text_with_langchain(pdf_path)
    except Exception as e:
        logger.warning("LangChain extraction failed (%s). Falling back. Error: %s", pdf_path, e)

    # fallback to pdfplumber
    if not text:
        try:
            text = extract_text_with_pdfplumber(pdf_path)
        except Exception as e:
            logger.warning("pdfplumber extraction failed for %s: %s", pdf_path, e)

    # If the text seems too short, assume scanned PDF and OCR
    if is_scanned_pdf(text):
        logger.info("PDF appears scanned or low-text; using OCR fallback for %s", pdf_path)
        try:
            text = ocr_pdf(pdf_path, dpi=PDF2IMAGE_DPI, tesseract_lang=TESSERACT_LANG)
            used_ocr = True
        except Exception as e:
            logger.error("OCR fallback failed for %s: %s", pdf_path, e)
            # keep whatever text we got (even if empty) and proceed

    # Save processed text
    _write_processed_text(out_path, pdf_path.name, text, used_ocr)
    return out_path


def process_image_file(image_path: Path, force: bool = False) -> Path:
    """OCR an image and save processed .txt output."""
    out_path = _processed_path_for(image_path)
    if out_path.exists() and not force:
        logger.info("Output exists, skipping (use --force to override): %s", out_path)
        return out_path

    logger.info("Processing image file: %s", image_path)
    text = ""
    try:
        text = ocr_image(image_path, tesseract_lang=TESSERACT_LANG)
        _write_processed_text(out_path, image_path.name, text, True)
    except Exception as e:
        logger.error("Failed to OCR image %s: %s", image_path, e)
        raise
    return out_path


def process_all(raw_dir: Path = RAW_DIR, force: bool = False) -> List[Path]:
    """
    Process every supported file in data/raw/.
    Returns list of processed paths.
    """
    ensure_dirs()
    processed_paths: List[Path] = []
    for p in sorted(raw_dir.iterdir()):
        if p.is_dir():
            logger.debug("Skipping directory: %s", p)
            continue
        ext = p.suffix.lower()
        try:
            if ext == SUPPORTED_PDF_EXT:
                processed_paths.append(process_pdf(p, force=force))
            elif ext in SUPPORTED_IMAGE_EXTS:
                processed_paths.append(process_image_file(p, force=force))
            else:
                logger.info("Unsupported filetype '%s' for %s — skipping", ext, p.name)
        except Exception as e:
            logger.exception("Failed processing %s: %s", p.name, e)
    return processed_paths


# --------------------
# CLI
# --------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Loader: extract text from PDFs and images into data/processed/")
    p.add_argument("--file", "-f", type=str, help="Single file to process (path)")
    p.add_argument("--force", action="store_true", help="Force reprocessing even if outputs exist")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    ensure_dirs()

    if args.file:
        target = Path(args.file)
        if not target.exists():
            logger.error("Specified file not found: %s", target)
            return 2
        try:
            if target.suffix.lower() == SUPPORTED_PDF_EXT:
                process_pdf(target, force=args.force)
            elif target.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                process_image_file(target, force=args.force)
            else:
                logger.error("Unsupported file type: %s", target.suffix)
                return 3
        except Exception as e:
            logger.exception("Error processing file %s: %s", target, e)
            return 1
    else:
        try:
            processed = process_all(force=args.force)
            logger.info("Processing complete. %d files processed.", len(processed))
        except Exception as e:
            logger.exception("Error during processing: %s", e)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
