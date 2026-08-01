"""
pdf_content.py — downloads, caches, and extracts text from individual
PYQ PDFs so specific-question queries ("what was Q3 in the Dec2024 OS
paper") can be answered from the actual paper content, not just its
catalog metadata.

Design decision: caching is per-PAPER (course_code + session), fetched
lazily on first access, not a bulk pre-download of all ~1000 PDFs.
Most papers in the catalog will never be asked about by content in a
single demo/eval session, so pre-fetching everything wastes time and
bandwidth on papers nobody queries. See graph.py's answer_from_pdf_node
for where this gets called.

Requires:
    pip install pymupdf pytesseract pillow
    Tesseract OCR binary installed separately (brew install tesseract on Mac)
"""

import os
import re
import io
import requests
import fitz  # PyMuPDF
import pytesseract
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(SCRIPT_DIR, "pdf_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# A paper whose extracted text comes back shorter than this is almost
# certainly a scanned-image PDF where PyMuPDF's text-layer extraction
# found nothing real (a few stray characters from a header, say), not a
# genuinely short exam paper. Below this threshold we don't trust the
# native extraction and fall back to OCR instead.
MIN_TEXT_LENGTH_BEFORE_OCR_FALLBACK = 200


def _cache_key(course_code: str, session: str) -> str:
    """
    Turns e.g. 'MCS-022' + 'Dec2024' into a filesystem-safe stem
    'MCS022_Dec2024'. Strips the hyphen because it's harmless in a
    filename but we standardize on alphanumeric-only for readability
    and to avoid any OS-specific filename edge cases.
    """
    safe_code = re.sub(r"[^A-Za-z0-9]", "", course_code)
    return f"{safe_code}_{session}"


def _download_pdf(pdf_url: str, dest_path: str) -> None:
    """Downloads the PDF bytes to disk, but only if not already cached."""
    if os.path.exists(dest_path):
        return  # cache hit — skip the network call entirely
    response = requests.get(pdf_url, timeout=30)
    response.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(response.content)


def _extract_text_native(pdf_path: str) -> str:
    """
    Pulls the embedded text layer out of a PDF, page by page. This is
    fast and exact when the PDF actually has selectable text (i.e. it
    wasn't produced by scanning a paper document).
    """
    doc = fitz.open(pdf_path)
    page_texts = []
    for page in doc:
        page_texts.append(page.get_text())
    doc.close()
    return "\n".join(page_texts).strip()


def _extract_text_ocr(pdf_path: str) -> str:
    """
    Renders each page to an image, then runs Tesseract OCR over it.
    Only called when native extraction came back empty or too short,
    i.e. the PDF is a scan with no real text layer to read directly.
    Slower than native extraction, so it's the fallback, not the default.
    """
    doc = fitz.open(pdf_path)
    page_texts = []
    for page in doc:
        pixmap = page.get_pixmap(dpi=200)  # 200dpi: enough for OCR accuracy without being slow
        image_bytes = pixmap.tobytes("png")
        image = Image.open(io.BytesIO(image_bytes))
        page_texts.append(pytesseract.image_to_string(image))
    doc.close()
    return "\n".join(page_texts).strip()


def get_paper_text(pdf_url: str, course_code: str, session: str) -> str:
    """
    Returns the full text of one question paper. Downloads, extracts,
    and caches it to a .txt file on first access; every call after
    that for the SAME paper reads the cached text file directly and
    never touches the network or OCR again.
    """
    key = _cache_key(course_code, session)
    pdf_path = os.path.join(CACHE_DIR, f"{key}.pdf")
    text_path = os.path.join(CACHE_DIR, f"{key}.txt")

    if os.path.exists(text_path):
        with open(text_path, "r", encoding="utf-8") as f:
            return f.read()

    _download_pdf(pdf_url, pdf_path)

    text = _extract_text_native(pdf_path)
    if len(text) < MIN_TEXT_LENGTH_BEFORE_OCR_FALLBACK:
        text = _extract_text_ocr(pdf_path)  # native extraction found ~nothing, this is a scan

    with open(text_path, "w", encoding="utf-8") as f:
        f.write(text)

    return text


if __name__ == "__main__":
    # Standalone test — confirm extraction works before wiring into graph.py.
    # Real record pulled from pyq_catalog.json (ACC-1, Dec2024).
    sample_url = "https://www.ignou.ac.in/viewFile/ldd/downloads/ACC-1.pdf"
    text = get_paper_text(sample_url, "ACC-1", "Dec2024")
    print(f"Extracted {len(text)} characters.")
    print(text[:500])