"""Phase 2: Verify raw downloaded documents and source_register.csv without extracting PDF text."""

import csv
import datetime
import os
import re

RAW_DIR = os.path.join("data", "raw")
REGISTER_PATH = os.path.join("data", "source_register.csv")


def inspect_file(filepath: str) -> dict:
    """Check readability, size, actual format (PDF vs HTML), and EOF marker."""
    size_bytes = os.path.getsize(filepath)
    mod_time = datetime.datetime.fromtimestamp(os.path.getmtime(filepath))

    with open(filepath, "rb") as f:
        header = f.read(1024)
        f.seek(max(0, size_bytes - 4096))
        tail = f.read()

    if header.lstrip().startswith(b"%PDF-"):
        detected_format = "PDF"
    elif re.search(rb"<!doctype\s+html|<html", header, re.IGNORECASE):
        detected_format = "HTML"
    else:
        detected_format = "Unknown"

    return {
        "filename": os.path.basename(filepath),
        "extension": os.path.splitext(filepath)[1],
        "size_bytes": size_bytes,
        "download_date": mod_time.strftime("%Y-%m-%d"),
        "detected_format": detected_format,
        "has_eof": b"%%EOF" in tail if detected_format == "PDF" else None,
        "readable_non_empty": size_bytes > 0,
    }


def main() -> None:
    """Inspect all files in data/raw and verify they match data/source_register.csv."""
    if not os.path.isdir(RAW_DIR):
        raise FileNotFoundError(f"Missing directory: {RAW_DIR}")

    raw_files = sorted(
        f for f in os.listdir(RAW_DIR) if os.path.isfile(os.path.join(RAW_DIR, f))
    )
    print(f"Found {len(raw_files)} file(s) in {RAW_DIR}:\n")

    inspected = {}
    for fname in raw_files:
        info = inspect_file(os.path.join(RAW_DIR, fname))
        inspected[fname] = info
        print(
            f"- {info['filename']} | ext={info['extension']} | "
            f"size={info['size_bytes']:,} bytes | format={info['detected_format']} | "
            f"non_empty={info['readable_non_empty']} | has_eof={info['has_eof']} | "
            f"date={info['download_date']}"
        )

    print(f"\nChecking {REGISTER_PATH}...")
    with open(REGISTER_PATH, mode="r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    registered_names = {row["filename"]: row for row in rows}
    missing = set(inspected) - set(registered_names)
    if missing:
        raise ValueError(f"Unregistered files in data/raw: {sorted(missing)}")

    for fname, info in inspected.items():
        row = registered_names[fname]
        assert int(row["file_size_bytes"]) == info["size_bytes"], f"Size mismatch for {fname}"
        assert row["detected_format"] == info["detected_format"], f"Format mismatch for {fname}"

    print(f"Verified {len(rows)} entries in {REGISTER_PATH}. All checks passed.")


if __name__ == "__main__":
    main()
