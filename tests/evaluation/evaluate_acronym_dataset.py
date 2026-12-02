"""Evaluate the existing Defence RAG system (Ollama llama3.2:1b + ChromaDB) on the 100-item acronym dataset."""

import argparse
from datetime import datetime
import csv
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generation import (  # noqa: E402
    COLLECTION_NAME,
    DB_PATH,
    MODEL_NAME,
    OLLAMA_URL,
    TOP_K,
    generate_answer,
    retrieve_documents,
)

DATASET_PATH = PROJECT_ROOT / "data" / "datasets" / "acronym_expansion_test_100.json"
RESULTS_JSON_PATH = PROJECT_ROOT / "reports" / "acronym_evaluation_results.json"
RESULTS_CSV_PATH = PROJECT_ROOT / "reports" / "acronym_evaluation_results.csv"
REPORT_MD_PATH = PROJECT_ROOT / "reports" / "acronym_evaluation_report.md"


def normalize_text(text: str) -> str:
    """Case-insensitive, whitespace-normalized comparison string."""
    return " ".join(str(text or "").strip().lower().split())


def check_ollama_available() -> dict:
    """Verify local Ollama is reachable and MODEL_NAME is pulled before evaluating."""
    base_url = OLLAMA_URL.rsplit("/api/", 1)[0]
    tags_url = f"{base_url}/api/tags"
    req = urllib.request.Request(tags_url, method="GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    models = [m.get("name", "") for m in payload.get("models", [])]
    ready = any(m == MODEL_NAME or m.startswith(MODEL_NAME) for m in models)
    return {"connected": True, "model_ready": ready, "models": models}


def build_test_query(acronym: str, context: str) -> str:
    """Build a realistic user query supplying both the acronym and its context."""
    return f"Expand the defence acronym {acronym} based on this context: {context}"


def extract_direct_answer(raw_response: str) -> str:
    """Deterministically extract the Direct Answer line from the 4-part RAG template."""
    if not raw_response or not raw_response.strip():
        return ""

    lines = [line.strip() for line in raw_response.splitlines() if line.strip()]
    if not lines:
        return ""

    # Locate section 1 header if present (e.g., '1. Direct Answer' or '**1. Direct Answer**')
    start_idx = 0
    for idx, line in enumerate(lines):
        clean_hdr = re.sub(r"[*_`:]+", "", line).strip().lower()
        if clean_hdr in ("1. direct answer", "1 direct answer", "direct answer"):
            start_idx = idx + 1
            break
        m_inline = re.match(
            r"^(?:\*{0,2})?(?:1\.\s*)?direct\s*answer\s*[:\-]\s*(.+)$",
            line,
            flags=re.IGNORECASE,
        )
        if m_inline:
            candidate = m_inline.group(1).strip().strip("*`").rstrip(".")
            return " ".join(candidate.split())

    collected: list[str] = []
    for line in lines[start_idx:]:
        clean_line = re.sub(r"[*_`]+", "", line).strip()
        low = clean_line.lower()
        if re.match(r"^(?:2\.\s*)?(?:detailed explanation|important points|sources)\b", low):
            break
        if start_idx == 0 and len(collected) >= 1:
            break
        clean_line = re.sub(r"^(?:1\.\s*|[-*•]\s*)", "", clean_line).strip()
        if clean_line:
            collected.append(clean_line)
            if not low.endswith((":", "-")):
                break

    text = " ".join(collected).strip()
    return text.rstrip(".").strip()


def strip_common_boilerplate(direct_answer: str, acronym: str) -> str:
    """Strip common conversational wrapper phrasing around an acronym expansion."""
    if not direct_answer:
        return ""
    s = direct_answer.strip()
    esc = re.escape(acronym)
    patterns = [
        rf"^(?:the\s+)?(?:defence\s+)?acronym\s+[\"']?{esc}[\"']?\s+(?:stands\s+for|means|refers\s+to|expands\s+to|is)\s+",
        rf"^[\"']?{esc}[\"']?\s+(?:stands\s+for|means|refers\s+to|expands\s+to|is)\s+",
        rf"^(?:in\s+this\s+context,?\s+)?(?:the\s+)?(?:exact\s+)?full\s+(?:form|expansion)\s+(?:of\s+[\"']?{esc}[\"']?\s+)?is\s+",
    ]
    for pat in patterns:
        s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
    # Remove trailing parenthetical acronym echo like "Ministry of Defence (MoD)"
    s = re.sub(rf"\s*\(\s*{esc}\s*\)$", "", s, flags=re.IGNORECASE).strip()
    return s.strip("\"'`.").strip()


def is_error_or_empty(raw_response: str) -> bool:
    """Return True if inference failed, errored, or returned empty text."""
    s = (raw_response or "").strip()
    if not s:
        return True
    if s.startswith("Ollama connection error:") or s.startswith("Generation error:"):
        return True
    if s == "No response generated.":
        return True
    return False


def evaluate_case(item: dict) -> dict:
    """Run one dataset record through retrieve_documents() + generate_answer()."""
    query = build_test_query(item["acronym"], item["context"])

    t0 = time.perf_counter()
    retrieved = retrieve_documents(query)
    raw_answer = generate_answer(query, retrieved)
    elapsed_sec = round(time.perf_counter() - t0, 3)

    failed = is_error_or_empty(raw_answer)
    direct_answer = "" if failed else extract_direct_answer(raw_answer)
    stripped_phrase = "" if failed else strip_common_boilerplate(direct_answer, item["acronym"])

    accepted_raw_list = [item["expected_expansion"]] + list(item.get("acceptable_answers") or [])
    accepted_norms = {normalize_text(x) for x in accepted_raw_list if normalize_text(x)}

    raw_exact = (not failed) and (normalize_text(raw_answer) in accepted_norms)
    direct_exact = (not failed) and (normalize_text(direct_answer) in accepted_norms)
    phrase_exact = (not failed) and (normalize_text(stripped_phrase) in accepted_norms)

    raw_norm = normalize_text(raw_answer)
    contains_expected = (not failed) and any(
        re.search(rf"(?<!\w){re.escape(acc)}(?!\w)", raw_norm) is not None
        for acc in accepted_norms
    )
    model_stated_missing = (not failed) and any(
        cue in raw_norm
        for cue in (
            "not mentioned",
            "not provided",
            "not found in the",
            "missing from the",
            "does not contain",
            "cannot be determined",
        )
    )

    if failed:
        outcome = "error_or_empty"
    elif raw_exact:
        outcome = "correct_raw_exact"
    elif direct_exact:
        outcome = "correct_direct_exact"
    elif phrase_exact:
        outcome = "correct_phrase_exact"
    else:
        outcome = "incorrect"

    return {
        "id": item["id"],
        "acronym": item["acronym"],
        "category": item["category"],
        "domain": item["domain"],
        "context": item["context"],
        "expected_expansion": item["expected_expansion"],
        "acceptable_answers": item["acceptable_answers"],
        "query_sent": query,
        "retrieved_sources": retrieved,
        "retrieved_summary": " | ".join(
            f"{c['source']} (p.{c['page']}, sim={c['similarity']})" for c in retrieved
        ),
        "raw_answer": raw_answer,
        "extracted_direct_answer": direct_answer,
        "extracted_phrase": stripped_phrase,
        "raw_exact_match": raw_exact,
        "direct_answer_exact_match": direct_exact,
        "phrase_exact_match": phrase_exact,
        "contains_expected_expansion": contains_expected,
        "model_stated_missing": model_stated_missing,
        "error_or_empty": failed,
        "outcome": outcome,
        "latency_seconds": elapsed_sec,
        "source_title": item["source_title"],
        "source_page_or_section": item["source_page_or_section"],
    }


def compute_metrics(results: list[dict]) -> dict:
    """Compute strict exact-match and diagnostic evaluation metrics."""
    def stats_for(subset: list[dict], match_field: str) -> dict:
        total = len(subset)
        correct = sum(1 for r in subset if r[match_field])
        failed = sum(1 for r in subset if r["error_or_empty"])
        incorrect = total - correct - failed
        acc = round((correct / total) * 100.0, 2) if total else 0.0
        return {
            "total": total,
            "correct": correct,
            "incorrect": incorrect,
            "empty_or_failed": failed,
            "accuracy_pct": acc,
        }

    unambig = [r for r in results if r["category"] == "unambiguous"]
    ambig = [r for r in results if r["category"] == "ambiguous"]
    latencies = [r["latency_seconds"] for r in results if r["latency_seconds"] > 0]

    return {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": MODEL_NAME,
        "ollama_url": OLLAMA_URL,
        "chromadb_path": DB_PATH,
        "collection_name": COLLECTION_NAME,
        "top_k": TOP_K,
        "dataset_path": str(DATASET_PATH),
        "total_cases": len(results),
        "strict_raw_exact_match": {
            "overall": stats_for(results, "raw_exact_match"),
            "unambiguous": stats_for(unambig, "raw_exact_match"),
            "ambiguous": stats_for(ambig, "raw_exact_match"),
        },
        "direct_answer_exact_match": {
            "overall": stats_for(results, "direct_answer_exact_match"),
            "unambiguous": stats_for(unambig, "direct_answer_exact_match"),
            "ambiguous": stats_for(ambig, "direct_answer_exact_match"),
        },
        "phrase_exact_match": {
            "overall": stats_for(results, "phrase_exact_match"),
            "unambiguous": stats_for(unambig, "phrase_exact_match"),
            "ambiguous": stats_for(ambig, "phrase_exact_match"),
        },
        "diagnostic_containment": {
            "overall": stats_for(results, "contains_expected_expansion"),
            "unambiguous": stats_for(unambig, "contains_expected_expansion"),
            "ambiguous": stats_for(ambig, "contains_expected_expansion"),
        },
        "model_stated_missing_count": sum(1 for r in results if r["model_stated_missing"]),
        "total_latency_seconds": round(sum(latencies), 2),
        "mean_latency_seconds": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "min_latency_seconds": round(min(latencies), 3) if latencies else 0.0,
        "max_latency_seconds": round(max(latencies), 3) if latencies else 0.0,
    }


def save_outputs(results: list[dict], metrics: dict) -> None:
    """Save JSON results, CSV results, and Markdown evaluation report."""
    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2, ensure_ascii=False)

    csv_fields = [
        "id",
        "acronym",
        "category",
        "domain",
        "expected_expansion",
        "acceptable_answers",
        "extracted_direct_answer",
        "extracted_phrase",
        "raw_exact_match",
        "direct_answer_exact_match",
        "phrase_exact_match",
        "contains_expected_expansion",
        "model_stated_missing",
        "error_or_empty",
        "outcome",
        "latency_seconds",
        "retrieved_summary",
        "raw_answer",
    ]
    with RESULTS_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in results:
            row = {k: r[k] for k in csv_fields}
            row["acceptable_answers"] = " | ".join(r["acceptable_answers"])
            writer.writerow(row)

    raw_m = metrics["strict_raw_exact_match"]
    da_m = metrics["direct_answer_exact_match"]
    ph_m = metrics["phrase_exact_match"]
    diag_m = metrics["diagnostic_containment"]

    correct_examples = [r for r in results if r["phrase_exact_match"]][:5]
    failure_examples = [r for r in results if not r["phrase_exact_match"]][:10]
    ambig_results = [r for r in results if r["category"] == "ambiguous"]

    lines = [
        "# Defence SLM Acronym Expansion Evaluation Report",
        "",
        f"- **Evaluated At:** {metrics['evaluated_at']}",
        f"- **Model:** `{metrics['model_name']}` via `{metrics['ollama_url']}`",
        f"- **Retriever:** `ChromaDB` (`{metrics['collection_name']}`, `TOP_K={metrics['top_k']}`, `all-MiniLM-L6-v2`)",
        f"- **Dataset:** `{DATASET_PATH.relative_to(PROJECT_ROOT)}` (`{metrics['total_cases']}` cases: `80` unambiguous, `20` ambiguous)",
        f"- **Runtime Timing:** Total `{metrics['total_latency_seconds']}s` | Mean `{metrics['mean_latency_seconds']}s` | Min `{metrics['min_latency_seconds']}s` | Max `{metrics['max_latency_seconds']}s`",
        "",
        "---",
        "",
        "## 1. Exact-Match Accuracy Summary",
        "",
        "| Metric Definition | Overall (100) | Unambiguous (80) | Ambiguous (20) | Correct / Incorrect / Failed |",
        "|---|---:|---:|---:|---|",
        (
            f"| **Strict Raw Full-Output Exact Match** | **{raw_m['overall']['accuracy_pct']}%** | "
            f"{raw_m['unambiguous']['accuracy_pct']}% | {raw_m['ambiguous']['accuracy_pct']}% | "
            f"{raw_m['overall']['correct']} / {raw_m['overall']['incorrect']} / {raw_m['overall']['empty_or_failed']} |"
        ),
        (
            f"| **Direct Answer Line Exact Match** | **{da_m['overall']['accuracy_pct']}%** | "
            f"{da_m['unambiguous']['accuracy_pct']}% | {da_m['ambiguous']['accuracy_pct']}% | "
            f"{da_m['overall']['correct']} / {da_m['overall']['incorrect']} / {da_m['overall']['empty_or_failed']} |"
        ),
        (
            f"| **Phrase Exact Match (Prefix Stripped)** | **{ph_m['overall']['accuracy_pct']}%** | "
            f"{ph_m['unambiguous']['accuracy_pct']}% | {ph_m['ambiguous']['accuracy_pct']}% | "
            f"{ph_m['overall']['correct']} / {ph_m['overall']['incorrect']} / {ph_m['overall']['empty_or_failed']} |"
        ),
        (
            f"| *Diagnostic: Whole-Phrase Containment* | *{diag_m['overall']['accuracy_pct']}%* | "
            f"*{diag_m['unambiguous']['accuracy_pct']}%* | *{diag_m['ambiguous']['accuracy_pct']}%* | "
            f"*{diag_m['overall']['correct']} / {diag_m['overall']['incorrect']} / {diag_m['overall']['empty_or_failed']}* |"
        ),
        "",
        f"- **Responses where model explicitly stated information was missing:** `{metrics['model_stated_missing_count']}` / `{metrics['total_cases']}`",
        "",
        "---",
        "",
        "## 2. Ambiguous Pair Breakdown (20 Cases)",
        "",
        "| ID | Acronym | Expected Expansion | Extracted Direct Answer | Phrase Match | In Output | Retrieved Top Source |",
        "|---|---|---|---|---|---|---|",
    ]

    for r in ambig_results:
        top_src = r["retrieved_sources"][0]["source"] + f" p.{r['retrieved_sources'][0]['page']}" if r["retrieved_sources"] else "None"
        da_disp = r["extracted_direct_answer"].replace("|", "/").replace("\n", " ")[:70]
        lines.append(
            f"| {r['id']} | `{r['acronym']}` | {r['expected_expansion']} | {da_disp} | "
            f"{'PASS' if r['phrase_exact_match'] else 'FAIL'} | {'Yes' if r['contains_expected_expansion'] else 'No'} | {top_src} |"
        )

    lines.extend(["", "---", "", "## 3. Sample Correct Predictions", ""])
    if correct_examples:
        for r in correct_examples:
            lines.append(
                f"- **{r['id']} (`{r['acronym']}`, {r['category']}):** Expected `{r['expected_expansion']}` | "
                f"Extracted `{r['extracted_phrase']}` | Latency `{r['latency_seconds']}s` | Sources: {r['retrieved_summary']}"
            )
    else:
        lines.append("- None passed strict phrase exact match.")

    lines.extend(["", "---", "", "## 4. Sample Failure Cases", ""])
    for r in failure_examples:
        snippet = " ".join(r["raw_answer"].split())[:220]
        lines.append(
            f"- **{r['id']} (`{r['acronym']}`, {r['category']}):** Expected `{r['expected_expansion']}` | "
            f"Extracted `{r['extracted_direct_answer']}` | Retrieved: `{r['retrieved_summary']}` | "
            f"Output: `{snippet}`"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Observed Architectural Limitations",
            "",
            "1. **Fixed 4-Section RAG Prompt (`src/generation.py`):** `generate_answer()` enforces a structured Q&A template (`1. Direct Answer`, `2. Detailed Explanation`, `3. Important Points`, `4. Sources`), causing raw full-output exact match to drop near 0% and encouraging conversational framing (`\"<ACR> stands for ...\"`).",
            "2. **Duplicate Source Copies in `data/chroma_db`:** Both cleaned `.txt` files (`DAP_2020_cleaned.txt`, `MoD_Annual_Report_2024_25_cleaned.txt`) and uploaded `.pdf.pdf` copies share `defence_documents`. With `TOP_K = 3`, identical pages frequently occupy 2 of 3 retrieval slots, squeezing out diverse definition chunks.",
            "3. **No Dedicated Acronym Disambiguation / Abbreviation Index:** Retrieval embeds the user's context sentence cleanly, but if the exact definition sentence is not retrieved in the Top-3 chunks, `llama3.2:1b` (`Q8_0`) cannot fall back to a structured acronym table and either refuses per grounding rules or echoes the acronym/guessed term.",
        ]
    )

    with REPORT_MD_PATH.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate existing Ollama llama3.2:1b + ChromaDB RAG pipeline on 100-item acronym dataset."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit for smoke testing (0 runs all 100 cases).",
    )
    args = parser.parse_args()

    try:
        ollama = check_ollama_available()
    except Exception as exc:
        print(f"[ERROR] Local Ollama unavailable at {OLLAMA_URL}: {exc}")
        return 1

    if not ollama["model_ready"]:
        print(f"[ERROR] Configured model '{MODEL_NAME}' not pulled in Ollama. Found: {ollama['models']}")
        return 1

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.limit and args.limit > 0:
        dataset = dataset[: args.limit]

    print(f"Starting evaluation on {len(dataset)} test case(s) with {MODEL_NAME} (TOP_K={TOP_K})...")
    results: list[dict] = []
    for idx, item in enumerate(dataset, start=1):
        res = evaluate_case(item)
        results.append(res)
        if idx % 10 == 0 or idx == len(dataset):
            corr_da = sum(1 for r in results if r["direct_answer_exact_match"])
            corr_ph = sum(1 for r in results if r["phrase_exact_match"])
            corr_diag = sum(1 for r in results if r["contains_expected_expansion"])
            print(
                f"[{idx:3d}/{len(dataset)}] last={res['id']} ({res['acronym']}, {res['latency_seconds']:.2f}s) "
                f"| direct_exact={corr_da}/{idx} | phrase_exact={corr_ph}/{idx} | contained={corr_diag}/{idx}",
                flush=True,
            )

    metrics = compute_metrics(results)
    if args.limit == 0 or args.limit >= 100:
        save_outputs(results, metrics)
        print(f"\nSaved: {RESULTS_JSON_PATH}")
        print(f"Saved: {RESULTS_CSV_PATH}")
        print(f"Saved: {REPORT_MD_PATH}")

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
