"""Tests for existing RAG retrieval and new local PDF upload/ingestion pipeline."""

from pathlib import Path
import gc
import tempfile
import unittest

import chromadb
import pymupdf

import app
from src.extraction.pdf_ingest import (
    compute_sha256,
    format_file_size,
    ingest_pdf_bytes,
)


def make_sample_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a valid in-memory PDF with the given per-page text strings."""
    with pymupdf.open() as doc:
        for txt in page_texts:
            page = doc.new_page()
            if txt:
                page.insert_text((72, 72), txt)
        return doc.tobytes()


class TestDefenceDashboard(unittest.TestCase):
    """Verify existing RAG chat retrieval and duplicate-safe PDF ingestion."""

    def test_existing_chromadb_and_retrieval_intact(self) -> None:
        kb = app.get_knowledge_base_stats.__wrapped__()
        self.assertTrue(kb["connected"])
        self.assertGreaterEqual(kb["total_vectors"], 2568)
        self.assertIn("DAP_2020_cleaned.txt", kb["doc_counts"])
        self.assertIn("MoD_Annual_Report_2024_25_cleaned.txt", kb["doc_counts"])

        chunks = app.retrieve_documents(
            "What is the purpose of Acceptance of Necessity (AoN) in DAP 2020?"
        )
        self.assertGreater(len(chunks), 0)
        for ch in chunks:
            self.assertIn("source", ch)
            self.assertIn("page", ch)
            self.assertIn("similarity", ch)
            self.assertIn("content", ch)

    def test_pdf_ingestion_duplicate_prevention_and_search(self) -> None:
        sample_pdf = make_sample_pdf_bytes(
            [
                "Page one covers iDEX Defence Innovation grants for indigenous startups.",
                "Page two explains SRIJAN indigenisation portal targets for DPSUs.",
            ]
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = str(Path(tmpdir) / "test_chroma")
            client = chromadb.PersistentClient(path=db_path)
            collection = client.get_or_create_collection(
                name="defence_documents",
                metadata={"hnsw:space": "cosine"},
            )

            # First ingestion should succeed with 2 chunks across 2 pages.
            res1 = ingest_pdf_bytes(
                filename="Sample_Defence_Note.pdf",
                pdf_bytes=sample_pdf,
                embedding_model=app.rag_backend.embedding_model,
                collection=collection,
            )
            self.assertEqual(res1["status"], "success")
            self.assertEqual(res1["total_pages"], 2)
            self.assertEqual(res1["extracted_pages"], 2)
            self.assertEqual(res1["chunks_added"], 2)
            self.assertEqual(res1["file_hash"], compute_sha256(sample_pdf))
            self.assertEqual(collection.count(), 2)

            # Re-open PersistentClient to verify permanent storage & cross-session duplicate guard.
            del collection, client
            gc.collect()
            client2 = chromadb.PersistentClient(path=db_path)
            collection2 = client2.get_collection(name="defence_documents")
            self.assertEqual(collection2.count(), 2)

            # Second ingestion of identical bytes must be blocked as duplicate.
            res2 = ingest_pdf_bytes(
                filename="Sample_Defence_Note_Copy.pdf",
                pdf_bytes=sample_pdf,
                embedding_model=app.rag_backend.embedding_model,
                collection=collection2,
            )
            self.assertEqual(res2["status"], "duplicate")
            self.assertEqual(res2["chunks_added"], 0)
            self.assertEqual(collection2.count(), 2)

            # Verify semantic search returns original filename and page 2 metadata.
            q_emb = app.rag_backend.embedding_model.encode(
                ["What is the SRIJAN indigenisation portal?"],
                normalize_embeddings=True,
            )
            hits = collection2.query(
                query_embeddings=q_emb.tolist(),
                n_results=2,
            )
            top_meta = hits["metadatas"][0][0]
            self.assertEqual(top_meta["document"], "Sample_Defence_Note.pdf")
            self.assertEqual(top_meta["page"], 2)
            del collection2, client2
            gc.collect()

    def test_pdf_error_handling_for_empty_and_non_pdf(self) -> None:
        blank_pdf = make_sample_pdf_bytes(["", ""])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            client = chromadb.PersistentClient(path=str(Path(tmpdir) / "err_chroma"))
            collection = client.get_or_create_collection(
                name="defence_documents",
                metadata={"hnsw:space": "cosine"},
            )
            res_blank = ingest_pdf_bytes(
                filename="Blank_Scan.pdf",
                pdf_bytes=blank_pdf,
                embedding_model=app.rag_backend.embedding_model,
                collection=collection,
            )
            self.assertEqual(res_blank["status"], "error")
            self.assertIn("No extractable text", res_blank["message"])

            res_txt = ingest_pdf_bytes(
                filename="notes.txt",
                pdf_bytes=b"plain text",
                embedding_model=app.rag_backend.embedding_model,
                collection=collection,
            )
            self.assertEqual(res_txt["status"], "error")
            del collection, client
            gc.collect()

    def test_format_file_size(self) -> None:
        self.assertEqual(format_file_size(512), "512 B")
        self.assertEqual(format_file_size(2048), "2.0 KB")
        self.assertEqual(format_file_size(2 * 1024 * 1024), "2.00 MB")


if __name__ == "__main__":
    unittest.main(verbosity=2)
