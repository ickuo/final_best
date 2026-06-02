"""
slide_renderer.py
====================================================================
Convert a presentation file (.pptx or .pdf) to per-slide PNG images
so tkinter can display them.

Pipeline:
    .pptx  → LibreOffice (soffice) → .pdf → pdftoppm → .png series
    .pdf   →                                pdftoppm → .png series

PDF inputs skip the LibreOffice step entirely, which means:
  1. Faster rendering (no conversion)
  2. No font fallback issues — what you see in your PDF reader is exactly
     what reader.py will show. Recommended for Chinese content.

Two-page (book) mode:
  When `two_page_mode=True`, pages are paired side-by-side like a real book:
      page 1                  → standalone (cover)
      pages 2 & 3             → combined into one image
      pages 4 & 5             → combined into one image
      ...
  If the total page count is even, the back cover is also standalone.
"""
import os
import shutil
import subprocess
import tempfile
import glob

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def _has_soffice():
    return shutil.which("soffice") is not None or shutil.which("libreoffice") is not None


def _has_pdftoppm():
    return shutil.which("pdftoppm") is not None


def _pair_pages_book(png_paths, output_dir):
    """
    Combine pages into book-style spreads.
    Layout:  [page 1 alone] [pages 2+3] [pages 4+5] ... [maybe last page alone]
    Returns a new list of png paths (some originals, some merged).
    """
    if not HAS_PIL:
        raise RuntimeError("Pillow is required for two-page mode. pip install pillow")
    if not png_paths:
        return []

    spread_dir = os.path.join(output_dir, "spreads")
    os.makedirs(spread_dir, exist_ok=True)
    # Clean stale
    for old in glob.glob(os.path.join(spread_dir, "spread-*.png")):
        try:
            os.remove(old)
        except OSError:
            pass

    out = []
    n = len(png_paths)
    i = 0
    spread_idx = 0

    # First page = cover, standalone
    out.append(png_paths[0])
    i = 1
    spread_idx = 1

    # Pair up the rest
    while i < n:
        if i + 1 < n:
            # Pair pages i and i+1 (0-indexed) → these are pages (i+1) and (i+2) visually
            left = Image.open(png_paths[i])
            right = Image.open(png_paths[i + 1])
            # Match height to the taller of the two; pad if needed
            h = max(left.height, right.height)
            # Resize each preserving aspect to match h
            lw = int(left.width * h / left.height)
            rw = int(right.width * h / right.height)
            left = left.resize((lw, h), Image.LANCZOS)
            right = right.resize((rw, h), Image.LANCZOS)
            # Combine
            spread = Image.new('RGB', (lw + rw, h), 'white')
            spread.paste(left, (0, 0))
            spread.paste(right, (lw, 0))
            spread_path = os.path.join(spread_dir, f"spread-{spread_idx:03d}.png")
            spread.save(spread_path, "PNG", optimize=True)
            out.append(spread_path)
            i += 2
        else:
            # Odd one left at the end → standalone (back cover)
            out.append(png_paths[i])
            i += 1
        spread_idx += 1

    return out


def render_pptx_to_images(input_path: str, output_dir: str, dpi: int = 150,
                          two_page_mode: bool = False):
    """
    Convert .pptx or .pdf → list of PNG paths, one per displayable spread.
    Returns sorted list of absolute paths.

    Function name kept for backwards compatibility, but accepts both formats.
    Set two_page_mode=True for book-style side-by-side spreads.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(input_path)
    os.makedirs(output_dir, exist_ok=True)

    ext = os.path.splitext(input_path)[1].lower()
    if ext not in (".pptx", ".pdf", ".ppt"):
        raise ValueError(f"Unsupported file type: {ext}. Use .pptx or .pdf")

    if not _has_pdftoppm():
        raise RuntimeError("pdftoppm not found — install poppler-utils / poppler-windows")

    out_prefix = os.path.join(output_dir, "slide")
    # Clean stale PNGs from previous run
    for old in glob.glob(out_prefix + "-*.png"):
        try:
            os.remove(old)
        except OSError:
            pass

    if ext == ".pdf":
        # PDF: render directly, no intermediate step
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), input_path, out_prefix],
            check=True, capture_output=True
        )
    else:
        # PPTX / PPT: needs LibreOffice to convert to PDF first
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if soffice is None:
            raise RuntimeError(
                "LibreOffice not found — install it, or export your slides to "
                ".pdf in PowerPoint (file menu -> export -> create PDF) and pass the .pdf "
                "instead. PDF inputs do not need LibreOffice."
            )
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [soffice, "--headless", "--convert-to", "pdf",
                 "--outdir", tmp, input_path],
                check=True, capture_output=True
            )
            pdfs = glob.glob(os.path.join(tmp, "*.pdf"))
            if not pdfs:
                raise RuntimeError("LibreOffice produced no pdf")
            pdf_path = pdfs[0]
            subprocess.run(
                ["pdftoppm", "-png", "-r", str(dpi), pdf_path, out_prefix],
                check=True, capture_output=True
            )

    pngs = sorted(glob.glob(out_prefix + "-*.png"))
    if not pngs:
        raise RuntimeError(f"No PNGs produced from {input_path}")

    # Apply two-page pairing if requested
    if two_page_mode:
        pngs = _pair_pages_book(pngs, output_dir)

    return pngs


def extract_text_fallback(input_path: str):
    """Pull text from each slide (pptx) as a fallback. PDF not supported."""
    if input_path.lower().endswith(".pdf"):
        return None
    try:
        from pptx import Presentation
    except ImportError:
        return None
    prs = Presentation(input_path)
    out = []
    for slide in prs.slides:
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                texts.append(shape.text)
        out.append("\n".join(texts))
    return out
