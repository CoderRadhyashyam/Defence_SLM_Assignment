
from pathlib import Path
import json
import re

INPUT_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/chunks")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def create_chunks(text, document_name):
    chunks = []

    pages = re.split(r"\[PAGE\s+(\d+)\]", text)

    for i in range(1, len(pages), 2):
        page_number = int(pages[i])
        page_text = pages[i + 1].strip()

        if not page_text:
            continue

        start = 0

        while start < len(page_text):
            end = start + CHUNK_SIZE
            chunk_text = page_text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "document": document_name,
                    "page": page_number,
                    "chunk_id": len(chunks),
                    "text": chunk_text
                })

            if end >= len(page_text):
                break

            start = end - CHUNK_OVERLAP

    return chunks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = []

    files = list(INPUT_DIR.glob("*_cleaned.txt"))

    if not files:
        print("ERROR: No cleaned documents found!")
        return

    for file_path in files:
        print(f"\nProcessing: {file_path.name}")

        text = file_path.read_text(encoding="utf-8")

        chunks = create_chunks(text, file_path.name)

        print("Chunks created:", len(chunks))

        all_chunks.extend(chunks)

    output_file = OUTPUT_DIR / "all_chunks.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print("\n----------------------------")
    print("CHUNKING COMPLETED")
    print("----------------------------")
    print("Total documents:", len(files))
    print("Total chunks:", len(all_chunks))
    print("Output:", output_file)


if __name__ == "__main__":
    main()
