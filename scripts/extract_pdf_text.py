"""Phase 3: Extract raw page-by-page text from defence PDFs using PyMuPDF."""

import argparse
from pathlib import Path

import pymupdf

PDF_JOBS = [
    (
        Path("data/raw/DAP_2020.pdf"),
        Path("data/processed/DAP_2020_extracted.txt"),
    ),
    (
        Path("data/raw/MoD_Annual_Report_2024_25.pdf"),
        Path("data/processed/MoD_Annual_Report_2024_25_extracted.txt"),
    ),
    (
        Path("data/raw/PIB_New_Procurement_Policy_2022.pdf"),
        Path("data/processed/PIB_New_Procurement_Policy_2022_extracted.txt"),
    ),
]


def extract_single_pdf(
    pdf_path: Path, output_path: Path, overwrite: bool = False
) -> dict:
    """Extract text page by page from one PDF and save it with [PAGE N] markers."""
    stats = {
        "pdf_path": str(pdf_path),
        "output_path": str(output_path),
        "status": "pending",
        "total_pages": 0,
        "extracted_pages": 0,
        "empty_pages": 0,
        "empty_page_numbers": [],
        "total_characters": 0,
        "errors": [],
    }

    if not pdf_path.is_file():
        stats["status"] = "error"
        stats["errors"].append(f"Input PDF not found: {pdf_path}")
        return stats

    if output_path.exists() and not overwrite:
        stats["status"] = "skipped_existing"
        return stats

    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_chunks = []

    try:
        with pymupdf.open(pdf_path) as doc:
            stats["total_pages"] = len(doc)
            if doc.needs_pass:
                stats["status"] = "error"
                stats["errors"].append("PDF is password-protected.")
                return stats

            for page_index in range(len(doc)):
                page_number = page_index + 1
                try:
                    page = doc[page_index]
                    page_text = page.get_text("text") or ""
                except Exception as exc:
                    stats["errors"].append(f"Page {page_number}: {exc}")
                    page_text = ""

                if page_text.strip():
                    stats["extracted_pages"] += 1
                    stats["total_characters"] += len(page_text)
                else:
                    stats["empty_pages"] += 1
                    stats["empty_page_numbers"].append(page_number)

                page_chunks.append(f"[PAGE {page_number}]\n{page_text.rstrip()}\n")
    except Exception as exc:
        stats["status"] = "error"
        stats["errors"].append(f"Failed to open or read PDF: {exc}")
        return stats

    output_path.write_text("\n".join(page_chunks), encoding="utf-8")
    stats["status"] = "extracted"
    return stats


def print_report(results: list[dict]) -> None:
    """Print a beginner-friendly summary report for all processed PDFs."""
    print("\n=== Phase 3: PDF Text Extraction Report ===")
    for item in results:
        print(f"\nFile: {item['pdf_path']}")
        print(f"  Output            : {item['output_path']}")
        print(f"  Status            : {item['status']}")
        if item["status"] == "skipped_existing":
            print("  Note              : Output file already exists. Skipped to avoid overwriting.")
            continue
        print(f"  Total Pages       : {item['total_pages']}")
        print(f"  Extracted Pages   : {item['extracted_pages']}")
        print(f"  Empty Pages       : {item['empty_pages']}")
        if item["empty_page_numbers"]:
            preview = item["empty_page_numbers"][:15]
            suffix = "..." if len(item["empty_page_numbers"]) > 15 else ""
            print(f"  Empty Page Nos.   : {preview}{suffix}")
        print(f"  Total Characters  : {item['total_characters']:,}")
        print(f"  Errors            : {len(item['errors'])}")
        for err in item["errors"]:
            print(f"    - {err}")


def main() -> None:
    """Parse CLI arguments and run extraction for all three defence PDFs."""
    parser = argparse.ArgumentParser(
        description="Extract page-by-page text from raw defence PDFs using PyMuPDF."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing *_extracted.txt files in data/processed/.",
    )
    args = parser.parse_args()

    results = [
        extract_single_pdf(pdf_path, out_path, overwrite=args.overwrite)
        for pdf_path, out_path in PDF_JOBS
    ]
    print_report(results)


if __name__ == "__main__":
    main()
