"""Local Chinese/English OCR for raster regions in uploaded PDF pages."""

from functools import lru_cache

import pymupdf


@lru_cache(maxsize=1)
def _ocr_engine():
    # Load the bundled CPU models only when a document contains a scan.
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)


def read_image_text(page, clip=None) -> str:
    """Recognize a page or a rectangle in its displayed (rotated) coordinates."""
    region = page.rect if clip is None else pymupdf.Rect(clip) & page.rect
    if region.is_empty:
        return ""
    scale = min(3.0, 2400 / max(region.width, region.height))
    bitmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=region,
                             colorspace=pymupdf.csRGB, alpha=False)
    boxes, _ = _ocr_engine()(bitmap.tobytes("png"))
    # The detector can return separate boxes for two halves of a single sentence.
    # Join nearby boxes on the same baseline before sending text to the MT model.
    lines = []
    previous = None
    for corners, text, _ in boxes or ():
        text = text.strip()
        if not text:
            continue
        xs, ys = zip(*corners)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        height = max(1, bottom - top)
        center = (top + bottom) / 2
        if (previous and abs(center - previous[1]) < 0.4 * min(height, previous[2])
                and -height / 2 <= left - previous[0] <= height):
            gap = " " if lines[-1][-1].isascii() and text[0].isascii() else ""
            lines[-1] += gap + text
        else:
            lines.append(text)
        previous = (right, center, height)
    return "\n".join(lines)
