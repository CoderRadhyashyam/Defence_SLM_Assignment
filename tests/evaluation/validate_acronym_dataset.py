"""Structural validation script for the 100-item defence acronym expansion dataset."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = PROJECT_ROOT / "data" / "datasets" / "acronym_expansion_test_100.json"
CSV_PATH = PROJECT_ROOT / "data" / "datasets" / "acronym_expansion_test_100.csv"

REQUIRED_FIELDS = (
    "id",
    "acronym",
    "context",
    "expected_expansion",
    "acceptable_answers",
    "category",
    "domain",
    "source_title",
    "source_url",
    "source_page_or_section",
    "notes",
)
EXPECTED_TOTAL = 100
EXPECTED_UNAMBIGUOUS = 80
EXPECTED_AMBIGUOUS = 20


def _norm(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def validate_dataset(
    json_path: Path = JSON_PATH,
    csv_path: Path = CSV_PATH,
) -> dict:
    """Validate structure, counts, fields, duplicates, and JSON/CSV parity.

    Note: Structural checks do NOT certify factual accuracy against external sources;
    content/source verification is a separate governance audit.
    """
    errors: list[str] = []

    if not json_path.is_file():
        errors.append(f"Missing JSON file: {json_path}")
        return {"passed": False, "errors": errors}
    if not csv_path.is_file():
        errors.append(f"Missing CSV file: {csv_path}")
        return {"passed": False, "errors": errors}

    with json_path.open("r", encoding="utf-8") as f:
        json_records = json.load(f)
    if not isinstance(json_records, list):
        errors.append("JSON root must be a list of test-case objects.")
        return {"passed": False, "errors": errors}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        csv_fieldnames = tuple(reader.fieldnames or ())
        csv_records = list(reader)

    if csv_fieldnames != REQUIRED_FIELDS:
        errors.append(
            f"CSV header mismatch: expected {REQUIRED_FIELDS}, got {csv_fieldnames}"
        )

    if len(json_records) != EXPECTED_TOTAL:
        errors.append(
            f"JSON record count is {len(json_records)}, expected {EXPECTED_TOTAL}."
        )
    if len(csv_records) != EXPECTED_TOTAL:
        errors.append(
            f"CSV record count is {len(csv_records)}, expected {EXPECTED_TOTAL}."
        )

    seen_ids: set[str] = set()
    seen_contexts: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    categories: Counter[str] = Counter()
    unambig_acrs: set[str] = set()
    ambig_acrs: set[str] = set()

    for idx, rec in enumerate(json_records, start=1):
        rid = rec.get("id", f"<row {idx}>")

        # 1. Presence & non-blank checks for all required fields
        missing_keys = [k for k in REQUIRED_FIELDS if k not in rec]
        if missing_keys:
            errors.append(f"{rid}: missing keys {missing_keys}")
            continue

        for key in REQUIRED_FIELDS:
            val = rec[key]
            if key == "acceptable_answers":
                if not isinstance(val, list) or not val or any(not str(x).strip() for x in val):
                    errors.append(f"{rid}: acceptable_answers must be a non-empty list of strings.")
            else:
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"{rid}: field '{key}' is blank or non-string.")

        # 2. Unique IDs & duplicate checks
        if rec["id"] in seen_ids:
            errors.append(f"Duplicate ID: {rec['id']}")
        seen_ids.add(rec["id"])

        ctx_key = _norm(rec["context"])
        if ctx_key in seen_contexts:
            errors.append(f"{rid}: duplicate context sentence.")
        seen_contexts.add(ctx_key)

        pair_key = (_norm(rec["acronym"]), _norm(rec["expected_expansion"]))
        if pair_key in seen_pairs:
            errors.append(f"{rid}: duplicate (acronym, expected_expansion) pair {pair_key}.")
        seen_pairs.add(pair_key)

        # 3. Context hygiene: acronym present, answer not leaked verbatim
        if rec["acronym"] not in rec["context"]:
            errors.append(f"{rid}: acronym '{rec['acronym']}' not found in context.")
        if _norm(rec["expected_expansion"]) in _norm(rec["context"]):
            errors.append(f"{rid}: expected_expansion leaks verbatim inside context.")

        # 4. Category distribution & non-overlap
        cat = rec["category"].strip()
        if cat not in ("unambiguous", "ambiguous"):
            errors.append(f"{rid}: invalid category '{cat}'.")
        categories[cat] += 1
        if cat == "unambiguous":
            unambig_acrs.add(rec["acronym"])
        elif cat == "ambiguous":
            ambig_acrs.add(rec["acronym"])

        # 5. Source reference & acceptable_answers membership
        if not (
            rec["source_title"].strip()
            and rec["source_url"].strip()
            and rec["source_page_or_section"].strip()
        ):
            errors.append(f"{rid}: incomplete source reference metadata.")
        acc_norm = {_norm(a) for a in rec["acceptable_answers"]}
        if _norm(rec["expected_expansion"]) not in acc_norm:
            errors.append(f"{rid}: expected_expansion missing from acceptable_answers.")

    if categories["unambiguous"] != EXPECTED_UNAMBIGUOUS:
        errors.append(
            f"Unambiguous count is {categories['unambiguous']}, expected {EXPECTED_UNAMBIGUOUS}."
        )
    if categories["ambiguous"] != EXPECTED_AMBIGUOUS:
        errors.append(
            f"Ambiguous count is {categories['ambiguous']}, expected {EXPECTED_AMBIGUOUS}."
        )
    overlap = unambig_acrs & ambig_acrs
    if overlap:
        errors.append(f"Acronyms appear in both unambiguous and ambiguous categories: {sorted(overlap)}")

    # 6. JSON <-> CSV exact parity check
    if len(json_records) == len(csv_records):
        for idx, (jrec, crec) in enumerate(zip(json_records, csv_records), start=1):
            for key in REQUIRED_FIELDS:
                jval = " | ".join(jrec[key]) if key == "acceptable_answers" else str(jrec[key])
                cval = str(crec.get(key, ""))
                if jval != cval:
                    errors.append(f"Row {idx} ({jrec.get('id')}): JSON/CSV mismatch on field '{key}'.")

    summary = {
        "passed": len(errors) == 0,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "total_json_records": len(json_records),
        "total_csv_records": len(csv_records),
        "unique_ids": len(seen_ids),
        "unique_acronyms": len({r["acronym"] for r in json_records}),
        "unambiguous_cases": categories["unambiguous"],
        "ambiguous_cases": categories["ambiguous"],
        "ambiguous_unique_acronyms": len(ambig_acrs),
        "source_documents": sorted({r["source_title"] for r in json_records}),
        "errors": errors,
    }
    return summary


class TestAcronymDatasetValidation(unittest.TestCase):
    """Unittest wrapper verifying the 100-item acronym expansion dataset."""

    def test_dataset_structure_and_parity(self) -> None:
        report = validate_dataset()
        self.assertTrue(report["passed"], msg=f"Validation errors: {report['errors']}")
        self.assertEqual(report["total_json_records"], EXPECTED_TOTAL)
        self.assertEqual(report["total_csv_records"], EXPECTED_TOTAL)
        self.assertEqual(report["unambiguous_cases"], EXPECTED_UNAMBIGUOUS)
        self.assertEqual(report["ambiguous_cases"], EXPECTED_AMBIGUOUS)


def main() -> int:
    report = validate_dataset()
    print("=== 100-Item Defence Acronym Dataset Structural Validation ===")
    print(f"JSON File               : {report.get('json_path')}")
    print(f"CSV File                : {report.get('csv_path')}")
    print(f"JSON Records            : {report.get('total_json_records')}")
    print(f"CSV Records             : {report.get('total_csv_records')}")
    print(f"Unique IDs              : {report.get('unique_ids')}")
    print(f"Unique Acronyms         : {report.get('unique_acronyms')}")
    print(f"Unambiguous Cases       : {report.get('unambiguous_cases')}")
    print(f"Ambiguous Cases         : {report.get('ambiguous_cases')} ({report.get('ambiguous_unique_acronyms')} colliding acronyms)")
    print(f"Source Titles Cited     : {len(report.get('source_documents', []))}")
    for title in report.get("source_documents", []):
        print(f"  - {title}")
    print(f"Structural Status       : {'PASS' if report['passed'] else 'FAIL'}")
    print(
        "Verification Boundary   : Structural validation checks schema, completeness, 80/20 distribution, "
        "no duplicates, and JSON/CSV parity only; factual accuracy requires independent source review."
    )
    if report["errors"]:
        print("\nErrors:")
        for err in report["errors"]:
            print(f"  - {err}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
