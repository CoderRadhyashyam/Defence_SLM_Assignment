"""Local PDF text extraction, chunking, and duplicate-safe ChromaDB ingestion."""

import hashlib
import re
from typing import Any

from src.extraction.layout_extractor import extract_structured_pdf

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 64


def compute_sha256(file_bytes: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest for duplicate PDF detection."""
    return hashlib.sha256(file_bytes).hexdigest()


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a human-readable KB or MB string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def is_hash_already_indexed(collection: Any, file_hash: str) -> bool:
    """Check whether any chunk with the same SHA-256 hash is already in ChromaDB."""
    existing = collection.get(
        where={"file_hash": file_hash},
        limit=1,
        include=[],
    )
    return bool(existing and existing.get("ids"))


def extract_pdf_pages(
    pdf_bytes: bytes,
    enable_ocr: bool = True,
) -> tuple[list[dict], int, str | None]:
    """Extract structured page-by-page text (paragraphs, tables, optional OCR).

    Preserves the backward-compatible return tuple (pages, total_pages, error_message).
    """
    pages, summary, error_msg = extract_structured_pdf(
        pdf_bytes=pdf_bytes,
        enable_ocr=enable_ocr,
    )
    return pages, int(summary["total_pages"]), error_msg


def chunk_pages(
    pages: list[dict],
    filename: str,
    file_hash: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    extraction_method: str = "pymupdf_layout",
) -> list[dict]:
    """Split extracted PDF pages into overlapping chunks with page and extraction metadata."""
    chunks: list[dict] = []
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("_") or "uploaded_pdf"
    hash_prefix = file_hash[:12]

    for page_entry in pages:
        page_num = int(page_entry["page"])
        page_text = page_entry["text"]
        ocr_used = bool(page_entry.get("ocr_used", False))
        has_tables = bool(page_entry.get("tables"))
        start = 0

        while start < len(page_text):
            end = start + chunk_size
            piece = page_text[start:end].strip()
            if piece:
                chunk_idx = len(chunks)
                chunks.append(
                    {
                        "id": f"upload_{safe_stem}_{hash_prefix}_p{page_num}_c{chunk_idx}",
                        "document": filename,
                        "page": page_num,
                        "chunk_id": chunk_idx,
                        "file_hash": file_hash,
                        "extraction_method": "rapidocr" if ocr_used else extraction_method,
                        "ocr_used": ocr_used,
                        "has_tables": has_tables,
                        "text": piece,
                    }
                )
            if end >= len(page_text):
                break
            start = end - chunk_overlap

    return chunks


def ingest_pdf_bytes(
    filename: str,
    pdf_bytes: bytes,
    embedding_model: Any,
    collection: Any,
    enable_ocr: bool = True,
) -> dict:
    """Extract, chunk, embed, and permanently store one PDF in ChromaDB.

    Existing collections and chunks are preserved; duplicates are skipped by SHA-256 hash.
    """
    result = {
        "filename": filename,
        "size_bytes": len(pdf_bytes),
        "size_label": format_file_size(len(pdf_bytes)),
        "file_hash": "",
        "status": "error",
        "total_pages": 0,
        "extracted_pages": 0,
        "chunks_added": 0,
        "extraction_method": "none",
        "tables_extracted": 0,
        "ocr_pages": 0,
        "scanned_pages": 0,
        "headers_footers_removed": 0,
        "ocr_status": "disabled" if not enable_ocr else "not_needed",
        "message": "",
    }

    if not filename.lower().endswith(".pdf"):
        result["message"] = "Unsupported file type. Only .pdf files are accepted."
        return result

    file_hash = compute_sha256(pdf_bytes)
    result["file_hash"] = file_hash

    try:
        if is_hash_already_indexed(collection, file_hash):
            result["status"] = "duplicate"
            result["message"] = (
                "Skipped: identical PDF content (matching SHA-256 hash) is already indexed in ChromaDB."
            )
            return result
    except Exception as exc:
        result["message"] = f"ChromaDB duplicate check failed: {exc}"
        return result

    pages, summary, extract_error = extract_structured_pdf(
        pdf_bytes=pdf_bytes,
        enable_ocr=enable_ocr,
    )
    result["total_pages"] = summary["total_pages"]
    result["extracted_pages"] = len(pages)
    result["extraction_method"] = summary["extraction_method"]
    result["tables_extracted"] = summary["tables_extracted"]
    result["ocr_pages"] = summary["ocr_pages"]
    result["scanned_pages"] = summary["scanned_pages"]
    result["headers_footers_removed"] = summary["headers_footers_removed"]
    result["ocr_status"] = summary["ocr_status"]

    if extract_error:
        result["message"] = extract_error
        return result

    chunks = chunk_pages(
        pages,
        filename=filename,
        file_hash=file_hash,
        extraction_method=summary["extraction_method"],
    )
    if not chunks:
        result["message"] = "No non-empty text chunks could be created from this PDF."
        return result

    try:
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[start : start + EMBED_BATCH_SIZE]
            texts = [item["text"] for item in batch]
            embeddings = embedding_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            ids = [item["id"] for item in batch]
            metadatas = [
                {
                    "document": item["document"],
                    "page": item["page"],
                    "chunk_id": item["chunk_id"],
                    "file_hash": item["file_hash"],
                    "extraction_method": item["extraction_method"],
                    "ocr_used": item["ocr_used"],
                    "has_tables": item["has_tables"],
                }
                for item in batch
            ]
            collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
            )
    except Exception as exc:
        result["message"] = f"Embedding or ChromaDB storage failed: {exc}"
        return result

    result["status"] = "success"
    result["chunks_added"] = len(chunks)
    extras = []
    if result["tables_extracted"] > 0:
        extras.append(f"{result['tables_extracted']} table(s)")
    if result["ocr_pages"] > 0:
        extras.append(f"OCR on {result['ocr_pages']} page(s)")
    if result["headers_footers_removed"] > 0:
        extras.append(f"{result['headers_footers_removed']} header/footer block(s) filtered")
    extra_str = f" ({', '.join(extras)})" if extras else ""
    result["message"] = (
        f"Indexed {len(chunks)} chunk(s) across {len(pages)}/{result['total_pages']} page(s){extra_str}."
    )
    return result
