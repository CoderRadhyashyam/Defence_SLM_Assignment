"""Phase 4: Clean extracted defence document text and write a cleaning report."""

from datetime import datetime
from pathlib import Path
import re

# Input (extracted) and output (cleaned) file pairs.
# Original *_extracted.txt files are only read and are never overwritten.
CLEAN_JOBS = [
    (
        Path("data/processed/DAP_2020_extracted.txt"),
        Path("data/processed/DAP_2020_cleaned.txt"),
    ),
    (
        Path("data/processed/MoD_Annual_Report_2024_25_extracted.txt"),
        Path("data/processed/MoD_Annual_Report_2024_25_cleaned.txt"),
    ),
]

REPORT_PATH = Path("reports/phase4_cleaning_report.txt")

# Ordered list of safe mojibake replacements.
# Longer 3-character sequences (like â€“) must be checked before 2-character â€.
ENCODING_REPLACEMENTS = [
    ("â€“", "–"),
    ("â€”", "—"),
    ("â€˜", "‘"),
    ("â€™", "’"),
    ("â€œ", "“"),
    ("â€\x9d", "”"),
    ("â€", "”"),
    ("\u00a0", " "),  # Non-breaking space -> standard space
    ("\uf0d8", "-"),  # Wingdings bullet glyph found in MoD PDF -> hyphen
]

# Non-printing ASCII control characters (excluding \n and \t) sometimes left by PDF fonts.
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Repeated page headers confidently identified at the top of MoD Annual Report pages.
REPEATED_HEADER_LINES = {
    "annual report 2024-25",
    "ministry of defence",
}

PAGE_MARKER_RE = re.compile(r"^\[PAGE (\d+)\]$")


def fix_encoding_issues(text: str) -> tuple[str, int]:
    """Fix common encoding artifacts safely and count total replacements."""
    replacement_count = 0

    for bad, good in ENCODING_REPLACEMENTS:
        hits = text.count(bad)
        if hits > 0:
            text = text.replace(bad, good)
            replacement_count += hits

    # Replace non-printing control chars (e.g. \x03) with a space so words stay separated.
    text, ctrl_hits = CONTROL_CHAR_RE.subn(" ", text)
    replacement_count += ctrl_hits

    return text, replacement_count


def clean_page_lines(lines: list[str]) -> tuple[list[str], int]:
    """Clean one page's lines while keeping headings, tables, and page numbers."""
    cleaned_lines: list[str] = []
    removed_headers = 0
    in_top_header_zone = True

    for raw_line in lines:
        # Collapse extra spaces/tabs within a line while preserving line breaks.
        line = re.sub(r"[ \t]+", " ", raw_line).strip()

        if not line:
            # Keep at most one blank line between paragraphs to avoid big empty gaps.
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Remove only the confidently identified repeated running headers at page top.
        # Original printed page numbers right below them are intentionally preserved.
        if in_top_header_zone and line.lower() in REPEATED_HEADER_LINES:
            removed_headers += 1
            continue

        in_top_header_zone = False
        cleaned_lines.append(line)

    # Remove trailing blank line at the end of a page block.
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    return cleaned_lines, removed_headers


def clean_document_text(raw_text: str) -> tuple[str, dict]:
    """Clean text page by page while preserving every [PAGE N] marker."""
    fixed_text, encoding_replacements = fix_encoding_issues(raw_text)

    # Split document into blocks starting at each [PAGE N] line.
    page_blocks = re.split(r"(?=^\[PAGE \d+\]$)", fixed_text, flags=re.MULTILINE)
    cleaned_blocks: list[str] = []
    page_count = 0
    headers_removed = 0

    for block in page_blocks:
        if not block.strip():
            continue

        lines = block.splitlines()
        marker = lines[0].strip()
        if not PAGE_MARKER_RE.fullmatch(marker):
            continue

        page_count += 1
        body_lines, removed = clean_page_lines(lines[1:])
        headers_removed += removed

        if body_lines:
            cleaned_blocks.append(marker + "\n" + "\n".join(body_lines))
        else:
            cleaned_blocks.append(marker)

    cleaned_text = "\n\n".join(cleaned_blocks) + "\n"
    stats = {
        "page_count": page_count,
        "encoding_replacements": encoding_replacements,
        "headers_removed": headers_removed,
    }
    return cleaned_text, stats


def process_file(input_path: Path, output_path: Path) -> dict:
    """Read an extracted file, clean it safely, and write the cleaned output."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    # Safety check: never overwrite an extracted source file.
    if input_path.resolve() == output_path.resolve():
        raise ValueError(f"Refusing to overwrite input file: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    cleaned_text, stats = clean_document_text(raw_text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cleaned_text, encoding="utf-8")

    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "page_count": stats["page_count"],
        "original_chars": len(raw_text),
        "cleaned_chars": len(cleaned_text),
        "original_words": len(raw_text.split()),
        "cleaned_words": len(cleaned_text.split()),
        "encoding_replacements": stats["encoding_replacements"],
        "headers_removed": stats["headers_removed"],
    }


def format_report(results: list[dict]) -> str:
    """Build a human-readable Phase 4 cleaning report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=== Phase 4: Text Cleaning & Data Preparation Report ===",
        f"Generated At    : {timestamp}",
        f"Files Processed : {len(results)}",
        "",
    ]

    for item in results:
        lines.extend(
            [
                f"Input File             : {item['input_file']}",
                f"Output File            : {item['output_file']}",
                f"Page Count             : {item['page_count']}",
                f"Original Character Cnt : {item['original_chars']:,}",
                f"Cleaned Character Cnt  : {item['cleaned_chars']:,}",
                f"Original Word Count    : {item['original_words']:,}",
                f"Cleaned Word Count     : {item['cleaned_words']:,}",
                f"Encoding Replacements  : {item['encoding_replacements']:,}",
                f"Repeated Headers Rem.  : {item['headers_removed']:,}",
                "",
            ]
        )

    return "\n".join(lines)


def main() -> None:
    """Run Phase 4 cleaning on all configured files and save the report."""
    results: list[dict] = []

    try:
        for input_path, output_path in CLEAN_JOBS:
            results.append(process_file(input_path, output_path))

        report_text = format_report(results)
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(report_text, encoding="utf-8")

        print(report_text)
        print(f"Report saved to: {REPORT_PATH}")
    except (FileNotFoundError, ValueError, UnicodeDecodeError, OSError) as exc:
        print(f"[ERROR] Phase 4 cleaning failed: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
