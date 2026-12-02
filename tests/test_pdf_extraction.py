"""Phase 2 tests: structured paragraphs, tables, columns, headers/footers, OCR, and error handling."""

import gc
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chromadb
from PIL import Image, ImageDraw
import pymupdf

import app
from src.extraction import layout_extractor
from src.extraction.layout_extractor import extract_structured_pdf
from src.extraction.pdf_ingest import compute_sha256, ingest_pdf_bytes


def build_table_pdf_bytes() -> bytes:
    """Create an in-memory PDF containing a paragraph and a drawn bordered table."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 60), "Procurement Budget Summary", fontsize=14)
        page.insert_text(
            (50, 90),
            "This paragraph introduces indigenous capital acquisition allocations.",
            fontsize=11,
        )

        # Draw a crisp 3x2 grid table for PyMuPDF find_tables().
        x_cols = [50, 260, 460]
        y_rows = [130, 160, 190, 220]
        for y in y_rows:
            page.draw_line((x_cols[0], y), (x_cols[-1], y))
        for x in x_cols:
            page.draw_line((x, y_rows[0]), (x, y_rows[-1]))

        cells = [
            ("Category", "Allocation"),
            ("Buy Indian IDDM", "Rs 500 Cr"),
            ("DRDO R&D", "Rs 250 Cr"),
        ]
        for r_idx, (c1, c2) in enumerate(cells):
            y_pos = y_rows[r_idx] + 20
            page.insert_text((60, y_pos), c1, fontsize=10)
            page.insert_text((270, y_pos), c2, fontsize=10)

        return doc.tobytes()


def build_multicolumn_pdf_bytes() -> bytes:
    """Create a PDF with a full-width title followed by two distinct columns."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text(
            (50, 50),
            "DEFENCE ACQUISITION PROCEDURE POLICY BRIEFING DOCUMENT",
            fontsize=13,
        )
        # Left column paragraphs (x0=50..240)
        page.insert_textbox(
            pymupdf.Rect(50, 110, 250, 220),
            "LEFT_COL_TOP: Acceptance of Necessity establishes operational need.",
            fontsize=10,
        )
        page.insert_textbox(
            pymupdf.Rect(50, 240, 250, 350),
            "LEFT_COL_BOTTOM: Qualitative Requirements are vetted before RFP.",
            fontsize=10,
        )
        # Right column paragraphs (x0=330..540)
        page.insert_textbox(
            pymupdf.Rect(330, 110, 540, 220),
            "RIGHT_COL_TOP: Transfer of Technology strengthens self-reliance.",
            fontsize=10,
        )
        page.insert_textbox(
            pymupdf.Rect(330, 240, 540, 350),
            "RIGHT_COL_BOTTOM: Trials verify equipment under field conditions.",
            fontsize=10,
        )
        return doc.tobytes()


def build_header_footer_pdf_bytes() -> bytes:
    """Create a 4-page PDF with repeated headers and numbered footers."""
    with pymupdf.open() as doc:
        for p in range(1, 5):
            page = doc.new_page(width=600, height=800)
            page.insert_text((60, 40), "MINISTRY OF DEFENCE ANNUAL DOSSIER", fontsize=10)
            page.insert_text(
                (60, 200),
                f"Unique substantive paragraph on page {p} about indigenous radar systems.",
                fontsize=11,
            )
            page.insert_text((240, 760), f"Confidential Draft Page {p} of 4", fontsize=10)
        return doc.tobytes()


def build_scanned_image_pdf_bytes(text_line: str = "DEFENCE PROCUREMENT OCR TEST 2026") -> bytes:
    """Render text into a raster image and embed it into a PDF with zero selectable text."""
    img = Image.new("RGB", (900, 220), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 80), text_line, fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    with pymupdf.open() as doc:
        page = doc.new_page(width=900, height=220)
        page.insert_image(pymupdf.Rect(0, 0, 900, 220), stream=img_bytes)
        return doc.tobytes()


class TestGovernmentPdfExtraction(unittest.TestCase):
    """Test Phase 2 structured extraction, OCR, error handling, and ChromaDB preservation."""

    def test_paragraph_and_table_extraction_plus_fallback(self) -> None:
        pdf_bytes = build_table_pdf_bytes()
        pages, meta, err = extract_structured_pdf(pdf_bytes)
        self.assertIsNone(err)
        self.assertEqual(len(pages), 1)
        self.assertGreaterEqual(meta["tables_extracted"], 1)
        text = pages[0]["text"]
        self.assertIn("Procurement Budget Summary", text)
        self.assertIn("Buy Indian IDDM", text)
        self.assertIn("Rs 500 Cr", text)

        # Safe fallback if find_tables raises or is unavailable: table text is NOT discarded.
        with patch.object(pymupdf.Page, "find_tables", side_effect=RuntimeError("mock table err")):
            pages_fb, meta_fb, err_fb = extract_structured_pdf(pdf_bytes)
            self.assertIsNone(err_fb)
            self.assertEqual(meta_fb["tables_extracted"], 0)
            self.assertIn("Buy Indian IDDM", pages_fb[0]["text"])
            self.assertIn("Rs 500 Cr", pages_fb[0]["text"])

    def test_multicolumn_reading_order(self) -> None:
        pdf_bytes = build_multicolumn_pdf_bytes()
        pages, _, err = extract_structured_pdf(pdf_bytes)
        self.assertIsNone(err)
        text = pages[0]["text"]
        idx_title = text.index("DEFENCE ACQUISITION PROCEDURE")
        idx_l_top = text.index("LEFT_COL_TOP")
        idx_l_bot = text.index("LEFT_COL_BOTTOM")
        idx_r_top = text.index("RIGHT_COL_TOP")
        idx_r_bot = text.index("RIGHT_COL_BOTTOM")
        self.assertLess(idx_title, idx_l_top)
        self.assertLess(idx_l_top, idx_l_bot)
        self.assertLess(idx_l_bot, idx_r_top)
        self.assertLess(idx_r_top, idx_r_bot)

    def test_repeated_header_and_footer_filtering(self) -> None:
        pdf_bytes = build_header_footer_pdf_bytes()
        pages, meta, err = extract_structured_pdf(pdf_bytes)
        self.assertIsNone(err)
        self.assertEqual(len(pages), 4)
        self.assertGreaterEqual(meta["headers_removed"], 4)
        self.assertGreaterEqual(meta["footers_removed"], 4)
        for p_idx, page in enumerate(pages, start=1):
            self.assertNotIn("MINISTRY OF DEFENCE ANNUAL DOSSIER", page["text"])
            self.assertNotIn("Confidential Draft Page", page["text"])
            self.assertIn(f"Unique substantive paragraph on page {p_idx}", page["text"])

    def test_scanned_pdf_detection_and_real_rapidocr(self) -> None:
        scanned_bytes = build_scanned_image_pdf_bytes("DEFENCE PROCUREMENT TEST 2026")
        pages, meta, err = extract_structured_pdf(scanned_bytes, enable_ocr=True)
        self.assertIsNone(err)
        self.assertEqual(meta["scanned_pages"], 1)
        self.assertEqual(meta["ocr_pages"], 1)
        self.assertTrue(pages[0]["ocr_used"])
        self.assertIn("DEFENCE", pages[0]["text"].upper())

        # Also test real scanned government PDF in data/raw if present.
        pib_path = Path("data/raw/PIB_New_Procurement_Policy_2022.pdf")
        if pib_path.is_file():
            pib_pages, pib_meta, pib_err = extract_structured_pdf(
                pib_path.read_bytes(), enable_ocr=True
            )
            self.assertIsNone(pib_err)
            self.assertGreaterEqual(pib_meta["ocr_pages"], 1)
            self.assertIn("Defence", pib_pages[0]["text"])

    def test_ocr_disabled_or_unavailable_reports_clear_status(self) -> None:
        scanned_bytes = build_scanned_image_pdf_bytes("OFFLINE OCR STATUS CHECK")
        pages, meta, err = extract_structured_pdf(scanned_bytes, enable_ocr=False)
        self.assertEqual(pages, [])
        self.assertEqual(meta["scanned_pages"], 1)
        self.assertEqual(meta["ocr_status"], "disabled")
        self.assertIn("OCR is disabled", err)

        with patch.object(
            layout_extractor,
            "get_ocr_engine",
            return_value=(None, "unavailable (rapidocr missing)"),
        ):
            pages2, meta2, err2 = extract_structured_pdf(scanned_bytes, enable_ocr=True)
            self.assertEqual(pages2, [])
            self.assertIn("unavailable", meta2["ocr_status"])
            self.assertIn("unavailable", err2)

    def test_empty_and_corrupted_pdfs(self) -> None:
        pages_empty, _, err_empty = extract_structured_pdf(b"")
        self.assertEqual(pages_empty, [])
        self.assertIn("empty", err_empty.lower())

        pages_bad, _, err_bad = extract_structured_pdf(b"%PDF-1.7\ncorrupted_binary_stream")
        self.assertEqual(pages_bad, [])
        self.assertIsNotNone(err_bad)

    def test_ingest_pdf_bytes_metadata_and_duplicate_prevention(self) -> None:
        pdf_bytes = build_table_pdf_bytes()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            client = chromadb.PersistentClient(path=str(Path(tmpdir) / "phase2_chroma"))
            collection = client.get_or_create_collection(
                name="defence_documents",
                metadata={"hnsw:space": "cosine"},
            )

            res1 = ingest_pdf_bytes(
                filename="Budget_Tables.pdf",
                pdf_bytes=pdf_bytes,
                embedding_model=app.rag_backend.embedding_model,
                collection=collection,
            )
            self.assertEqual(res1["status"], "success")
            self.assertEqual(res1["file_hash"], compute_sha256(pdf_bytes))
            self.assertGreaterEqual(res1["tables_extracted"], 1)
            self.assertGreaterEqual(res1["chunks_added"], 1)

            stored = collection.get(include=["metadatas"])
            meta = stored["metadatas"][0]
            self.assertEqual(meta["document"], "Budget_Tables.pdf")
            self.assertEqual(meta["page"], 1)
            self.assertEqual(meta["chunk_id"], 0)
            self.assertEqual(meta["file_hash"], res1["file_hash"])
            self.assertIn("extraction_method", meta)
            self.assertTrue(meta["has_tables"])

            # Duplicate upload must be skipped without adding extra vectors.
            res2 = ingest_pdf_bytes(
                filename="Budget_Tables_Dup.pdf",
                pdf_bytes=pdf_bytes,
                embedding_model=app.rag_backend.embedding_model,
                collection=collection,
            )
            self.assertEqual(res2["status"], "duplicate")
            self.assertEqual(res2["chunks_added"], 0)
            self.assertEqual(collection.count(), res1["chunks_added"])

            del collection, client
            gc.collect()


if __name__ == "__main__":
    unittest.main(verbosity=2)
