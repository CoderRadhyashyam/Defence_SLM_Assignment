"""Structured government PDF extraction: paragraphs, tables, multi-column order, header/footer filtering, and optional RapidOCR."""

from collections import Counter
import re
from typing import Any

import pymupdf

MIN_SELECTABLE_CHARS_PER_PAGE = 30
HEADER_ZONE_RATIO = 0.12
FOOTER_ZONE_RATIO = 0.88
DEFAULT_OCR_DPI = 150

_OCR_ENGINE: Any = None
_OCR_CHECKED: bool = False
_OCR_STATUS: str = "not_checked"


def get_ocr_engine() -> tuple[Any, str]:
    """Lazily initialize optional RapidOCR once per process without crashing if unavailable."""
    global _OCR_ENGINE, _OCR_CHECKED, _OCR_STATUS
    if _OCR_CHECKED:
        return _OCR_ENGINE, _OCR_STATUS

    _OCR_CHECKED = True
    try:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
        _OCR_STATUS = "available (RapidOCR)"
    except Exception as exc:
        _OCR_ENGINE = None
        _OCR_STATUS = f"unavailable ({exc})"
    return _OCR_ENGINE, _OCR_STATUS


def _clean_text_block(raw_text: str) -> str:
    """Normalize horizontal whitespace while preserving line breaks inside paragraphs."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    cleaned: list[str] = []
    for line in lines:
        if not line:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
        else:
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _normalize_margin_text(text: str) -> str:
    """Normalize header/footer text so varying page numbers match across pages."""
    collapsed = " ".join(text.lower().split())
    return re.sub(r"\d+", "#", collapsed)


def _rect_contains_center(
    bbox: tuple[float, float, float, float],
    table_bbox: tuple[float, float, float, float],
) -> bool:
    """Return True if a text block's center falls inside a detected table bounding box."""
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    tx0, ty0, tx1, ty1 = table_bbox
    return (tx0 - 2.0) <= cx <= (tx1 + 2.0) and (ty0 - 2.0) <= cy <= (ty1 + 2.0)


def _format_table_rows(rows: list[list[Any]]) -> str:
    """Convert extracted table rows into clean pipe-delimited Markdown rows."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        if not row:
            continue
        cells = [" ".join(str(cell or "").split()).replace("|", "/") for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return ""

    non_empty_cell_count = sum(1 for row in cleaned_rows for c in row if c)
    if non_empty_cell_count < 2:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    padded_rows = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    lines = ["[Table]"]
    header = padded_rows[0]
    lines.append("| " + " | ".join(header) + " |")
    if len(padded_rows) > 1:
        lines.append("| " + " | ".join(["---"] * max_cols) + " |")
        for row in padded_rows[1:]:
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def extract_page_tables(page: Any) -> list[dict]:
    """Extract structured tables using PyMuPDF find_tables() with safe fallback."""
    if not hasattr(page, "find_tables"):
        return []

    extracted_tables: list[dict] = []
    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", None) or []
        for tbl in tables:
            try:
                rows = tbl.extract() or []
            except Exception:
                continue
            formatted = _format_table_rows(rows)
            if not formatted:
                continue
            bbox = tuple(float(v) for v in tbl.bbox)
            extracted_tables.append(
                {
                    "bbox": bbox,
                    "x0": bbox[0],
                    "y0": bbox[1],
                    "x1": bbox[2],
                    "y1": bbox[3],
                    "text": formatted,
                    "kind": "table",
                }
            )
    except Exception:
        return []

    return extracted_tables


def _cluster_horizontal_columns(blocks: list[dict], tolerance: float = 8.0) -> list[list[dict]]:
    """Group non-full-width blocks into left-to-right column clusters if separated horizontally."""
    if len(blocks) <= 1:
        return [blocks] if blocks else []

    by_x0 = sorted(blocks, key=lambda b: (b["x0"], b["y0"]))
    columns: list[dict] = []
    for blk in by_x0:
        placed = False
        for col in columns:
            # Check horizontal interval overlap with current column span.
            if blk["x0"] <= col["max_x1"] + tolerance and blk["x1"] >= col["min_x0"] - tolerance:
                col["blocks"].append(blk)
                col["min_x0"] = min(col["min_x0"], blk["x0"])
                col["max_x1"] = max(col["max_x1"], blk["x1"])
                placed = True
                break
        if not placed:
            columns.append(
                {
                    "min_x0": blk["x0"],
                    "max_x1": blk["x1"],
                    "blocks": [blk],
                }
            )

    columns.sort(key=lambda c: c["min_x0"])
    return [sorted(c["blocks"], key=lambda b: (b["y0"], b["x0"])) for c in columns]


def sort_blocks_reading_order(blocks: list[dict], page_width: float) -> list[dict]:
    """Sort blocks in page-aware reading order supporting single and multi-column layouts."""
    if len(blocks) <= 1:
        return list(blocks)

    safe_width = max(page_width, 1.0)
    full_width_blocks: list[dict] = []
    column_blocks: list[dict] = []

    for blk in blocks:
        width = blk["x1"] - blk["x0"]
        spans_center = blk["x0"] < safe_width * 0.40 and blk["x1"] > safe_width * 0.60
        if width >= safe_width * 0.58 or (spans_center and width >= safe_width * 0.42):
            full_width_blocks.append(blk)
        else:
            column_blocks.append(blk)

    full_width_blocks.sort(key=lambda b: (b["y0"], b["x0"]))
    if not column_blocks:
        return full_width_blocks

    # Partition column blocks into vertical bands bounded by full-width elements.
    bands: list[list[dict]] = [[] for _ in range(len(full_width_blocks) + 1)]
    for blk in column_blocks:
        y_center = (blk["y0"] + blk["y1"]) * 0.5
        band_idx = 0
        for fw in full_width_blocks:
            if y_center >= fw["y0"]:
                band_idx += 1
            else:
                break
        bands[band_idx].append(blk)

    ordered: list[dict] = []
    for idx, band in enumerate(bands):
        if band:
            cols = _cluster_horizontal_columns(band)
            if len(cols) >= 2:
                for col in cols:
                    ordered.extend(col)
            else:
                ordered.extend(sorted(band, key=lambda b: (b["y0"], b["x0"])))
        if idx < len(full_width_blocks):
            ordered.append(full_width_blocks[idx])

    return ordered


def _run_ocr_on_page(page: Any, ocr_engine: Any, dpi: int = DEFAULT_OCR_DPI) -> str:
    """Render a single page image and run RapidOCR, freeing image buffers immediately."""
    import numpy as np
    from PIL import Image

    pix = page.get_pixmap(dpi=dpi)
    try:
        mode = "RGBA" if pix.alpha else "RGB"
        img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
        if mode != "RGB":
            img = img.convert("RGB")
        arr = np.array(img)
        img.close()
    finally:
        pix = None

    result, _ = ocr_engine(arr)
    del arr
    if not result:
        return ""

    # Sort OCR boxes top-to-bottom, left-to-right, and join readable lines.
    lines: list[tuple[float, float, str]] = []
    for item in result:
        if not item or len(item) < 2:
            continue
        box, text = item[0], str(item[1] or "").strip()
        if not text:
            continue
        y0 = float(box[0][1]) if box else 0.0
        x0 = float(box[0][0]) if box else 0.0
        lines.append((y0, x0, text))

    lines.sort(key=lambda t: (round(t[0] / 12.0), t[1]))
    return "\n".join(t[2] for t in lines).strip()


def detect_repeated_headers_footers(
    raw_pages: list[dict],
    total_pages: int,
) -> tuple[set[str], set[str]]:
    """Identify normalized text patterns repeated across page headers or footers."""
    if total_pages < 3:
        return set(), set()

    threshold = max(3, int(total_pages * 0.4))
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()

    for page_info in raw_pages:
        h = max(float(page_info.get("height", 1.0)), 1.0)
        seen_top: set[str] = set()
        seen_bottom: set[str] = set()

        for blk in page_info.get("blocks", []):
            norm = _normalize_margin_text(blk["text"])
            if not norm or len(norm) > 160:
                continue
            if blk["y0"] <= h * HEADER_ZONE_RATIO:
                seen_top.add(norm)
            elif blk["y1"] >= h * FOOTER_ZONE_RATIO:
                seen_bottom.add(norm)

        for item in seen_top:
            top_counts[item] += 1
        for item in seen_bottom:
            bottom_counts[item] += 1

    headers = {pat for pat, cnt in top_counts.items() if cnt >= threshold}
    footers = {pat for pat, cnt in bottom_counts.items() if cnt >= threshold}
    return headers, footers


def extract_structured_pdf(
    pdf_bytes: bytes,
    enable_ocr: bool = True,
    ocr_dpi: int = DEFAULT_OCR_DPI,
) -> tuple[list[dict], dict, str | None]:
    """Extract structured paragraphs, tables, and optional OCR text from PDF bytes.

    Returns:
        (pages, summary_meta, error_message)
    """
    summary: dict[str, Any] = {
        "total_pages": 0,
        "extracted_pages": 0,
        "scanned_pages": 0,
        "ocr_pages": 0,
        "tables_extracted": 0,
        "headers_removed": 0,
        "footers_removed": 0,
        "headers_footers_removed": 0,
        "extraction_method": "none",
        "ocr_status": "disabled" if not enable_ocr else "not_needed",
    }

    if not pdf_bytes:
        return [], summary, "Uploaded file is empty."

    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        return [], summary, "File does not appear to be a valid PDF document."

    raw_pages: list[dict] = []
    ocr_engine: Any = None
    ocr_checked_for_doc = False

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            if doc.needs_pass:
                summary["total_pages"] = len(doc)
                return [], summary, "PDF is password-protected and cannot be read."

            summary["total_pages"] = len(doc)
            if len(doc) == 0:
                return [], summary, "Uploaded PDF contains 0 pages."

            for page_idx in range(len(doc)):
                page_number = page_idx + 1
                page = doc[page_idx]
                rect = page.rect
                width = float(rect.width)
                height = float(rect.height)

                tables = extract_page_tables(page)
                table_bboxes = [t["bbox"] for t in tables]

                raw_blocks = page.get_text("blocks") or []
                text_blocks: list[dict] = []
                for blk in raw_blocks:
                    # Tuple layout: (x0, y0, x1, y1, text, block_no, block_type)
                    if len(blk) < 7 or int(blk[6]) != 0:
                        continue
                    cleaned = _clean_text_block(str(blk[4] or ""))
                    if not cleaned:
                        continue
                    bbox = (float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]))
                    if any(_rect_contains_center(bbox, tb) for tb in table_bboxes):
                        continue
                    text_blocks.append(
                        {
                            "x0": bbox[0],
                            "y0": bbox[1],
                            "x1": bbox[2],
                            "y1": bbox[3],
                            "text": cleaned,
                            "kind": "paragraph",
                        }
                    )

                selectable_chars = sum(len(b["text"]) for b in text_blocks) + sum(
                    len(t["text"]) for t in tables
                )
                image_count = len(page.get_images())
                drawing_count = len(page.get_drawings())
                is_scanned = selectable_chars < MIN_SELECTABLE_CHARS_PER_PAGE and (
                    image_count > 0 or drawing_count > 20
                )

                ocr_used = False
                if is_scanned:
                    summary["scanned_pages"] += 1
                    if enable_ocr:
                        if not ocr_checked_for_doc:
                            ocr_engine, ocr_status = get_ocr_engine()
                            summary["ocr_status"] = ocr_status
                            ocr_checked_for_doc = True
                        if ocr_engine is not None:
                            try:
                                ocr_text = _run_ocr_on_page(page, ocr_engine, dpi=ocr_dpi)
                            except Exception as exc:
                                summary["ocr_status"] = f"error ({exc})"
                                ocr_text = ""
                            if ocr_text:
                                ocr_used = True
                                summary["ocr_pages"] += 1
                                text_blocks.append(
                                    {
                                        "x0": 0.0,
                                        "y0": 0.0,
                                        "x1": width,
                                        "y1": height,
                                        "text": ocr_text,
                                        "kind": "ocr",
                                    }
                                )

                raw_pages.append(
                    {
                        "page": page_number,
                        "width": width,
                        "height": height,
                        "blocks": text_blocks,
                        "tables": tables,
                        "is_scanned": is_scanned,
                        "ocr_used": ocr_used,
                    }
                )
    except Exception as exc:
        return [], summary, f"Failed to read PDF: {exc}"

    header_patterns, footer_patterns = detect_repeated_headers_footers(
        raw_pages, summary["total_pages"]
    )

    pages: list[dict] = []
    for pdata in raw_pages:
        h = max(float(pdata["height"]), 1.0)
        kept_blocks: list[dict] = []
        page_hdr_removed = 0
        page_ftr_removed = 0

        for blk in pdata["blocks"]:
            norm = _normalize_margin_text(blk["text"])
            if blk["y0"] <= h * HEADER_ZONE_RATIO and norm in header_patterns:
                page_hdr_removed += 1
                continue
            if blk["y1"] >= h * FOOTER_ZONE_RATIO and norm in footer_patterns:
                page_ftr_removed += 1
                continue
            kept_blocks.append(blk)

        summary["headers_removed"] += page_hdr_removed
        summary["footers_removed"] += page_ftr_removed

        # Order paragraphs and tables together in page-aware multi-column reading order.
        ordered_elements = sort_blocks_reading_order(
            kept_blocks + pdata["tables"],
            pdata["width"],
        )
        merged_texts = [el["text"] for el in ordered_elements]
        page_text = "\n\n".join(t for t in merged_texts if t.strip()).strip()
        if not page_text:
            continue

        table_texts = [el["text"] for el in ordered_elements if el.get("kind") == "table"]
        paragraph_texts = [el["text"] for el in ordered_elements if el.get("kind") != "table"]
        summary["tables_extracted"] += len(table_texts)

        pages.append(
            {
                "page": pdata["page"],
                "text": page_text,
                "paragraphs": paragraph_texts,
                "tables": table_texts,
                "ocr_used": pdata["ocr_used"],
                "is_scanned": pdata["is_scanned"],
                "headers_removed": page_hdr_removed,
                "footers_removed": page_ftr_removed,
            }
        )

    summary["extracted_pages"] = len(pages)
    summary["headers_footers_removed"] = summary["headers_removed"] + summary["footers_removed"]

    if summary["ocr_pages"] > 0 and summary["ocr_pages"] == len(pages):
        summary["extraction_method"] = "rapidocr"
    elif summary["ocr_pages"] > 0:
        summary["extraction_method"] = "pymupdf+rapidocr"
    elif summary["tables_extracted"] > 0:
        summary["extraction_method"] = "pymupdf_layout_tables"
    elif pages:
        summary["extraction_method"] = "pymupdf_layout"

    if not pages:
        if summary["scanned_pages"] > 0:
            if not enable_ocr or summary["ocr_status"].startswith("unavailable"):
                return (
                    [],
                    summary,
                    f"No extractable text found: scanned PDF detected ({summary['scanned_pages']} page(s)), "
                    f"and OCR is {summary['ocr_status']}.",
                )
            return (
                [],
                summary,
                f"No extractable text found: scanned PDF detected ({summary['scanned_pages']} page(s)), "
                "but OCR extracted no readable text.",
            )
        return (
            [],
            summary,
            "No extractable text found (PDF may be blank or image-only).",
        )

    return pages, summary, None
