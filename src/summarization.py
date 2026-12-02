"""Map-Reduce PDF summarization over ChromaDB chunks using local Ollama (llama3.2:1b).

Supports full-chunk Map-Reduce for small PDFs and adaptive extractive segment
distillation for large PDFs (e.g. 200+ pages on 8 GB CPU-only machines) to provide
a fast, page-grounded whole-document overview while keeping memory usage low.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Callable
import urllib.error
import urllib.request

import chromadb

# Existing project configuration (read-only reuse; never modifies ChromaDB records).
DB_PATH = "data/chroma_db"
COLLECTION_NAME = "defence_documents"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:1b"

SUMMARY_FORMATS = ("2 Lines", "5 Lines", "Detailed")
_FORMAT_ALIASES = {
    "2 lines": "2 Lines",
    "2_lines": "2 Lines",
    "2-lines": "2 Lines",
    "5 lines": "5 Lines",
    "5_lines": "5 Lines",
    "5-lines": "5 Lines",
    "detailed": "Detailed",
}

MAX_BATCH_CHARS = 3200
NUM_CTX = 2048
OLLAMA_TIMEOUT_SECONDS = 120
OLLAMA_KEEP_ALIVE = "5m"

SEGMENT_BUDGET_BY_FORMAT = {
    "2 Lines": 8,
    "5 Lines": 8,
    "Detailed": 12,
}
MAP_NUM_PREDICT = 140
INTERMEDIATE_REDUCE_NUM_PREDICT = 200
FINAL_NUM_PREDICT_BY_FORMAT = {
    "2 Lines": 90,
    "5 Lines": 380,
    "Detailed": 450,
}

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "will", "shall", "would", "could", "should", "may",
        "can", "not", "into", "such", "also", "been", "being", "which", "their",
        "there", "these", "those", "under", "over", "upon", "than", "then", "only",
        "page", "government", "india", "ministry", "defence",
    }
)


class OllamaConnectionError(RuntimeError):
    """Raised when the local Ollama server is unreachable or returns an error."""


def normalize_summary_format(summary_format: str) -> str:
    """Validate and normalize the requested summary format."""
    if not isinstance(summary_format, str) or not summary_format.strip():
        raise ValueError(
            f"Summary format must be one of: {', '.join(SUMMARY_FORMATS)}."
        )
    key = summary_format.strip().lower()
    if key in _FORMAT_ALIASES:
        return _FORMAT_ALIASES[key]
    raise ValueError(
        f"Unsupported summary format '{summary_format}'. "
        f"Choose one of: {', '.join(SUMMARY_FORMATS)}."
    )


def _get_collection(
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
) -> Any:
    """Open an existing ChromaDB collection in read-only fashion without creating/modifying data."""
    path_obj = Path(db_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"ChromaDB directory not found at '{db_path}'.")

    client = chromadb.PersistentClient(path=str(path_obj))
    return client.get_collection(name=collection_name)


def list_uploaded_pdfs(
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
    collection: Any = None,
) -> list[dict]:
    """List uploaded PDFs that have a file_hash stored in ChromaDB metadata."""
    col = collection if collection is not None else _get_collection(db_path, collection_name)
    data = col.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    grouped: dict[str, dict] = {}
    for meta in metadatas:
        if not meta or not meta.get("file_hash"):
            continue
        fhash = str(meta["file_hash"])
        doc_name = str(meta.get("document", "Unknown PDF"))
        page = int(meta.get("page", 0) or 0)

        if fhash not in grouped:
            grouped[fhash] = {
                "document": doc_name,
                "file_hash": fhash,
                "chunk_count": 0,
                "pages": set(),
            }
        grouped[fhash]["chunk_count"] += 1
        if page > 0:
            grouped[fhash]["pages"].add(page)

    results = []
    for entry in grouped.values():
        results.append(
            {
                "document": entry["document"],
                "file_hash": entry["file_hash"],
                "chunk_count": entry["chunk_count"],
                "page_count": len(entry["pages"]),
            }
        )
    results.sort(key=lambda item: item["document"].lower())
    return results


def fetch_pdf_chunks(
    file_hash: str,
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
    collection: Any = None,
) -> list[dict]:
    """Fetch ALL ChromaDB chunks for a PDF by file_hash and sort by (page, chunk_id)."""
    if not isinstance(file_hash, str) or not file_hash.strip():
        raise ValueError("A non-empty 'file_hash' is required to fetch PDF chunks.")

    clean_hash = file_hash.strip()
    col = collection if collection is not None else _get_collection(db_path, collection_name)
    raw = col.get(
        where={"file_hash": clean_hash},
        include=["documents", "metadatas"],
    )

    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []

    chunks: list[dict] = []
    for text, meta in zip(documents, metadatas):
        meta = meta or {}
        text_str = (text or "").strip()
        try:
            page_num = int(meta.get("page", 0))
        except (TypeError, ValueError):
            page_num = 0
        try:
            chunk_id = int(meta.get("chunk_id", 0))
        except (TypeError, ValueError):
            chunk_id = 0

        chunks.append(
            {
                "document": str(meta.get("document", "Unknown PDF")),
                "page": page_num,
                "chunk_id": chunk_id,
                "file_hash": str(meta.get("file_hash", clean_hash)),
                "text": text_str,
            }
        )

    chunks.sort(key=lambda item: (item["page"], item["chunk_id"]))
    return chunks


def _format_page_span(pages: list[int]) -> str:
    """Format a sorted list of page numbers into a concise readable label."""
    valid_pages = sorted({p for p in pages if p > 0})
    if not valid_pages:
        return "Pages N/A"
    if len(valid_pages) == 1:
        return f"Page {valid_pages[0]}"
    if valid_pages[-1] - valid_pages[0] + 1 == len(valid_pages) or len(valid_pages) > 4:
        return f"Pages {valid_pages[0]}-{valid_pages[-1]}"
    return "Pages " + ", ".join(str(p) for p in valid_pages)


def _batch_chunks(
    chunks: list[dict],
    max_batch_chars: int = MAX_BATCH_CHARS,
) -> list[dict]:
    """Group sorted chunks into context-safe batches while keeping [Page N] markers."""
    batches: list[dict] = []
    current_parts: list[str] = []
    current_pages: list[int] = []
    current_len = 0

    for chunk in chunks:
        text = chunk["text"]
        if not text:
            continue
        page_num = chunk["page"]
        tagged_block = f"[Page {page_num}]\n{text}"

        # Safety cap if a single chunk ever exceeds max_batch_chars.
        if len(tagged_block) > max_batch_chars:
            tagged_block = tagged_block[:max_batch_chars].rstrip()

        if current_parts and (current_len + len(tagged_block) + 2 > max_batch_chars):
            batches.append(
                {
                    "text": "\n\n".join(current_parts),
                    "pages": sorted(set(current_pages)),
                    "page_span": _format_page_span(current_pages),
                }
            )
            current_parts = []
            current_pages = []
            current_len = 0

        current_parts.append(tagged_block)
        if page_num > 0:
            current_pages.append(page_num)
        current_len += len(tagged_block) + 2

    if current_parts:
        batches.append(
            {
                "text": "\n\n".join(current_parts),
                "pages": sorted(set(current_pages)),
                "page_span": _format_page_span(current_pages),
            }
        )

    return batches


def _batch_text_blocks(
    blocks: list[str],
    max_batch_chars: int = MAX_BATCH_CHARS,
) -> list[str]:
    """Group intermediate summary blocks so reduce calls always fit inside NUM_CTX."""
    grouped: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in blocks:
        clean = block.strip()
        if not clean:
            continue
        if len(clean) > max_batch_chars:
            clean = clean[:max_batch_chars].rstrip()

        if current and (current_len + len(clean) + 2 > max_batch_chars):
            grouped.append("\n\n".join(current))
            current = []
            current_len = 0

        current.append(clean)
        current_len += len(clean) + 2

    if current:
        grouped.append("\n\n".join(current))

    return grouped


def _score_chunk_salience(text: str, segment_tf: Counter[str]) -> float:
    """Score a chunk using pure-Python lexical richness and structural cues."""
    tokens = re.findall(r"[a-zA-Z]{3,}", text.lower())
    content_tokens = [t for t in tokens if t not in _STOPWORDS]
    if not content_tokens:
        return 0.1

    unique_tokens = set(content_tokens)
    tf_score = sum(min(segment_tf[t], 4) for t in unique_tokens) / max(len(content_tokens), 1)
    diversity = len(unique_tokens) / max(len(content_tokens), 1)
    acronym_bonus = min(len(re.findall(r"\b[A-Z]{2,8}\b", text)), 6) * 0.12

    # Lightly penalize table-of-contents dot-leader noise.
    dot_leaders = text.count("....")
    toc_penalty = 0.5 if dot_leaders >= 2 else 0.0
    return max(0.05, tf_score * 0.6 + diversity * 1.4 + acronym_bonus - toc_penalty)


def _distill_large_pdf_batches(
    chunks: list[dict],
    target_segments: int,
    max_batch_chars: int = MAX_BATCH_CHARS,
) -> list[dict]:
    """Partition a large PDF into ordered contiguous segments and select top chunks.

    Note: Extractive distillation creates a concise, bounded overview across the full
    page span for CPU-bound 8 GB RAM systems and may omit fine-grained minor details.
    """
    total = len(chunks)
    segment_count = max(1, min(target_segments, total))
    batches: list[dict] = []

    for seg_idx in range(segment_count):
        start_idx = (seg_idx * total) // segment_count
        end_idx = ((seg_idx + 1) * total) // segment_count
        seg_chunks = chunks[start_idx:end_idx]
        if not seg_chunks:
            continue

        all_seg_pages = sorted({int(c["page"]) for c in seg_chunks if int(c["page"]) > 0})
        seg_tokens = Counter(
            t
            for c in seg_chunks
            for t in re.findall(r"[a-zA-Z]{3,}", c["text"].lower())
            if t not in _STOPWORDS
        )

        scored: list[tuple[float, int, dict]] = []
        for pos, ch in enumerate(seg_chunks):
            score = _score_chunk_salience(ch["text"], seg_tokens)
            # Slightly boost opening chunk of each segment to preserve section context.
            if pos == 0:
                score += 0.25
            scored.append((score, pos, ch))

        scored.sort(key=lambda item: (-item[0], item[1]))

        selected_with_pos: list[tuple[int, dict]] = []
        used_chars = 0
        for _, pos, ch in scored:
            block = f"[Page {ch['page']}]\n{ch['text']}"
            if len(block) > max_batch_chars:
                block = block[:max_batch_chars].rstrip()
            needed = len(block) + (2 if selected_with_pos else 0)
            if selected_with_pos and (used_chars + needed > max_batch_chars):
                continue
            selected_with_pos.append((pos, {"page": ch["page"], "block": block}))
            used_chars += needed
            if used_chars >= max_batch_chars - 250:
                break

        # Restore strict document order (page, chunk_id / original position).
        selected_with_pos.sort(key=lambda item: item[0])
        ordered_blocks = [item[1]["block"] for item in selected_with_pos]

        batches.append(
            {
                "text": "\n\n".join(ordered_blocks),
                "pages": all_seg_pages,
                "page_span": _format_page_span(all_seg_pages),
            }
        )

    return batches


def call_ollama(
    prompt: str,
    model_name: str = MODEL_NAME,
    ollama_url: str = OLLAMA_URL,
    timeout: int = OLLAMA_TIMEOUT_SECONDS,
    num_predict: int | None = None,
    keep_alive: str = OLLAMA_KEEP_ALIVE,
    fail_on_truncate: bool = False,
) -> str:
    """Send a prompt to the local Ollama /api/generate endpoint and return text."""
    options: dict[str, Any] = {
        "temperature": 0.1,
        "num_ctx": NUM_CTX,
    }
    if num_predict is not None:
        options["num_predict"] = int(num_predict)

    payload: dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": options,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        ollama_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status_code = getattr(response, "status", 200)
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise OllamaConnectionError(
            f"Ollama HTTP error {exc.code}: {detail or exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise OllamaConnectionError(
            f"Local Ollama request timed out after {timeout}s at {ollama_url}."
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        if "timed out" in str(exc).lower():
            raise OllamaConnectionError(
                f"Local Ollama request timed out after {timeout}s at {ollama_url}."
            ) from exc
        raise OllamaConnectionError(
            f"Could not connect to local Ollama at {ollama_url}: {exc}"
        ) from exc

    if status_code >= 400:
        raise OllamaConnectionError(f"Ollama returned unexpected HTTP status {status_code}.")

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise OllamaConnectionError(f"Invalid JSON response from Ollama: {exc}") from exc

    if parsed.get("error"):
        raise OllamaConnectionError(f"Ollama error: {parsed['error']}")

    if fail_on_truncate:
        done_flag = parsed.get("done", True)
        done_reason = str(parsed.get("done_reason") or "").strip().lower()
        if done_flag is False or done_reason == "length":
            raise OllamaConnectionError(
                "Final summary generation was truncated by Ollama token limit "
                f"(done={done_flag}, done_reason='{done_reason or 'unknown'}')."
            )

    text = str(parsed.get("response", "")).strip()
    if not text:
        raise OllamaConnectionError("Ollama returned an empty response.")
    return text


def build_map_prompt(batch_text: str, document_name: str, page_span: str) -> str:
    """Construct a source-grounded Map prompt that preserves page references."""
    return (
        "You are summarizing part of an Indian defence/policy PDF document.\n"
        f"Document: {document_name} ({page_span})\n\n"
        "STRICT RULES:\n"
        "1. Use ONLY facts present in the excerpt below.\n"
        "2. Do NOT invent numbers, names, policies, or assumptions.\n"
        "3. Preserve page references like [Page X] next to key facts.\n"
        "4. Write 3 to 5 concise bullet points capturing the core information.\n\n"
        f"DOCUMENT EXCERPT:\n{batch_text}\n\n"
        "CONCISE FACTUAL SUMMARY WITH PAGE REFERENCES:"
    )


def build_reduce_prompt(
    combined_summaries: str,
    document_name: str,
    summary_format: str,
    page_range_label: str,
    is_intermediate_reduce: bool = False,
) -> str:
    """Construct a Reduce prompt for intermediate condensation or the final summary."""
    if is_intermediate_reduce:
        return (
            "You are merging partial summaries of an Indian defence/policy PDF.\n"
            f"Document: {document_name} ({page_range_label})\n\n"
            "STRICT RULES:\n"
            "1. Use ONLY facts found in the partial summaries below.\n"
            "2. Do NOT invent or assume any information.\n"
            "3. Preserve all important [Page X] references.\n"
            "4. Condense into 5 to 7 concise, non-redundant bullet points.\n\n"
            f"PARTIAL SUMMARIES:\n{combined_summaries}\n\n"
            "MERGED FACTUAL SUMMARY:"
        )

    format_rules = {
        "2 Lines": (
            "FORMAT REQUIREMENT (2 Lines):\n"
            "- Output EXACTLY 2 concise lines (2 short sentences on separate lines).\n"
            "- Summarize the main purpose and most important takeaway of the document.\n"
            "- Include relevant page citations such as (Page X) or (Pages X-Y)."
        ),
        "5 Lines": (
            "FORMAT REQUIREMENT (5 Lines):\n"
            "- Output EXACTLY five (5) concise, complete numbered points (1. through 5.).\n"
            "- Write each point as one complete sentence (roughly 15-25 words) ending with a period.\n"
            "- Include page references such as (Page X) on each point wherever available.\n"
            "- Complete all 5 numbered points cleanly without cutting off mid-sentence."
        ),
        "Detailed": (
            "FORMAT REQUIREMENT (Detailed):\n"
            "- Provide a clear, structured detailed summary with short headings and bullet points.\n"
            "- Cover document purpose, key provisions/policies, organizations/roles, and major figures.\n"
            "- Preserve page references like [Page X] or (Page X) throughout."
        ),
    }[summary_format]

    return (
        "You are producing the final summary of an Indian defence/policy PDF document.\n"
        f"Document: {document_name} ({page_range_label})\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. Rely ONLY on the facts present in the intermediate summaries below.\n"
        "2. Do NOT fabricate facts, numbers, or external knowledge.\n"
        "3. If information is missing or unclear, state only what is supported.\n"
        "4. Preserve page citations wherever possible.\n\n"
        f"{format_rules}\n\n"
        f"INTERMEDIATE SUMMARIES:\n{combined_summaries}\n\n"
        "FINAL SUMMARY:"
    )


def _postprocess_line_format(text: str, summary_format: str) -> str:
    """Gently normalize line formatting for 2 Lines / 5 Lines without altering facts."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if summary_format == "2 Lines" and len(lines) > 2:
        # Join extra lines into 2 clean lines only if the model added blank-wrapped sentences.
        return "\n".join([lines[0], " ".join(lines[1:])])
    if summary_format == "5 Lines":
        numbered = [l for l in lines if re.match(r"^(\d+[\.\)]|[-*])\s+", l)]
        if len(numbered) >= 5:
            return "\n".join(numbered[:5])
    return text.strip()


_TRAILING_CONNECTOR_RE = re.compile(
    r"(?:,|;|:|-|\b(?:including|such as|and|or|with|for|of|to|in|by|the|a|an))\s*$",
    re.IGNORECASE,
)


def _validate_final_summary(text: str, summary_format: str) -> None:
    """Reject visibly incomplete or truncated final summaries instead of returning partial text."""
    clean = text.strip()
    if not clean:
        raise OllamaConnectionError("Final summary output is empty.")

    if summary_format == "5 Lines":
        lines = [line.strip() for line in clean.splitlines() if line.strip()]
        numbered = [l for l in lines if re.match(r"^(\d+[\.\)]|[-*])\s+", l)]
        if len(numbered) < 5:
            raise OllamaConnectionError(
                f"Final 5-line summary is incomplete (expected 5 numbered points, received {len(numbered)})."
            )
        for idx, line in enumerate(numbered[:5], start=1):
            if _TRAILING_CONNECTOR_RE.search(line) or not re.search(r'[.!?)\]"0-9]$', line):
                raise OllamaConnectionError(
                    f"Final 5-line summary appears truncated on point {idx}."
                )


def summarize_pdf(
    file_hash: str,
    summary_format: str = "5 Lines",
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
    model_name: str = MODEL_NAME,
    ollama_url: str = OLLAMA_URL,
    collection: Any = None,
    llm_fn: Callable[[str], str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Summarize an uploaded PDF stored in ChromaDB using Map-Reduce and local Ollama.

    Args:
        file_hash: SHA-256 hash identifying the uploaded PDF in ChromaDB metadata.
        summary_format: One of "2 Lines", "5 Lines", or "Detailed".
        db_path: Path to existing persistent ChromaDB directory.
        collection_name: Existing ChromaDB collection name.
        model_name: Local Ollama model name (default: "llama3.2:1b").
        ollama_url: Local Ollama /api/generate endpoint URL.
        collection: Optional pre-opened ChromaDB collection (for reuse/testing).
        llm_fn: Optional callable(prompt) -> str (for testing; defaults to call_ollama).
        progress_callback: Optional callback(completed_steps, total_steps, status_message).

    Returns:
        Dictionary containing status, metadata, intermediate summaries, and final summary.
    """
    base_result: dict[str, Any] = {
        "status": "error",
        "file_hash": file_hash,
        "document": "",
        "summary_format": summary_format,
        "total_chunks": 0,
        "total_pages": 0,
        "pages_covered": [],
        "intermediate_summaries": [],
        "final_summary": "",
        "error": None,
    }

    try:
        normalized_format = normalize_summary_format(summary_format)
        base_result["summary_format"] = normalized_format
    except ValueError as exc:
        base_result["error"] = str(exc)
        return base_result

    try:
        chunks = fetch_pdf_chunks(
            file_hash=file_hash,
            db_path=db_path,
            collection_name=collection_name,
            collection=collection,
        )
    except (ValueError, FileNotFoundError, Exception) as exc:
        base_result["error"] = f"Failed to load chunks from ChromaDB: {exc}"
        return base_result

    if not chunks:
        base_result["error"] = (
            f"No chunks found in ChromaDB for file_hash '{file_hash}'."
        )
        return base_result

    document_name = chunks[0]["document"]
    base_result["document"] = document_name

    non_empty_chunks = [c for c in chunks if c["text"].strip()]
    if not non_empty_chunks:
        base_result["error"] = (
            f"Document '{document_name}' has no non-empty text chunks to summarize."
        )
        return base_result

    pages_covered = sorted({c["page"] for c in non_empty_chunks if c["page"] > 0})
    base_result["total_chunks"] = len(non_empty_chunks)
    base_result["total_pages"] = len(pages_covered)
    base_result["pages_covered"] = pages_covered

    batches = _batch_chunks(non_empty_chunks, max_batch_chars=MAX_BATCH_CHARS)
    if not batches:
        base_result["error"] = (
            f"Document '{document_name}' produced zero non-empty text batches."
        )
        return base_result

    segment_budget = SEGMENT_BUDGET_BY_FORMAT[normalized_format]
    used_distillation = len(batches) > segment_budget
    if used_distillation:
        batches = _distill_large_pdf_batches(
            non_empty_chunks,
            target_segments=segment_budget,
            max_batch_chars=MAX_BATCH_CHARS,
        )

    def _invoke_stage(
        prompt_text: str,
        num_predict: int,
        fail_on_truncate: bool = False,
    ) -> str:
        if llm_fn is not None:
            out = str(llm_fn(prompt_text) or "").strip()
            if not out:
                raise OllamaConnectionError("Summarization model returned an empty response.")
            return out
        return call_ollama(
            prompt=prompt_text,
            model_name=model_name,
            ollama_url=ollama_url,
            num_predict=num_predict,
            fail_on_truncate=fail_on_truncate,
        )

    total_steps = len(batches) + 1
    intermediate_summaries: list[str] = []
    mode_label = "Segment" if used_distillation else "Batch"

    try:
        # MAP STAGE: Summarize each sorted batch/segment while preserving [Page X] tags.
        for idx, batch in enumerate(batches, start=1):
            if progress_callback:
                progress_callback(
                    idx - 1,
                    total_steps,
                    f"Map stage: {mode_label} {idx}/{len(batches)} ({batch['page_span']})",
                )
            map_prompt = build_map_prompt(
                batch_text=batch["text"],
                document_name=document_name,
                page_span=batch["page_span"],
            )
            partial = _invoke_stage(map_prompt, MAP_NUM_PREDICT)
            intermediate_summaries.append(f"[{batch['page_span']}]\n{partial}")

        # HIERARCHICAL REDUCE (only if intermediate summaries exceed context budget).
        page_range_label = _format_page_span(pages_covered)
        reduce_inputs = list(intermediate_summaries)

        while sum(len(item) + 2 for item in reduce_inputs) > MAX_BATCH_CHARS and len(reduce_inputs) > 1:
            grouped = _batch_text_blocks(reduce_inputs, max_batch_chars=MAX_BATCH_CHARS)
            condensed: list[str] = []
            for group_idx, group_text in enumerate(grouped, start=1):
                if progress_callback:
                    progress_callback(
                        len(batches),
                        total_steps,
                        f"Reduce stage: merging group {group_idx}/{len(grouped)}...",
                    )
                mid_prompt = build_reduce_prompt(
                    combined_summaries=group_text,
                    document_name=document_name,
                    summary_format=normalized_format,
                    page_range_label=page_range_label,
                    is_intermediate_reduce=True,
                )
                condensed.append(_invoke_stage(mid_prompt, INTERMEDIATE_REDUCE_NUM_PREDICT))
            reduce_inputs = condensed

        # FINAL REDUCE STAGE: Combine into requested output format.
        if progress_callback:
            progress_callback(
                len(batches),
                total_steps,
                f"Reduce stage: generating final {normalized_format} summary...",
            )

        final_prompt = build_reduce_prompt(
            combined_summaries="\n\n".join(reduce_inputs),
            document_name=document_name,
            summary_format=normalized_format,
            page_range_label=page_range_label,
            is_intermediate_reduce=False,
        )
        raw_final = _invoke_stage(
            final_prompt,
            FINAL_NUM_PREDICT_BY_FORMAT[normalized_format],
            fail_on_truncate=True,
        )
        final_summary = _postprocess_line_format(raw_final, normalized_format)
        _validate_final_summary(final_summary, normalized_format)

        if progress_callback:
            progress_callback(total_steps, total_steps, "Summary complete.")

        base_result["status"] = "success"
        base_result["intermediate_summaries"] = intermediate_summaries
        base_result["final_summary"] = final_summary
        return base_result

    except OllamaConnectionError as exc:
        base_result["intermediate_summaries"] = intermediate_summaries
        base_result["error"] = str(exc)
        return base_result
    except Exception as exc:
        base_result["intermediate_summaries"] = intermediate_summaries
        base_result["error"] = f"Unexpected summarization error: {exc}"
        return base_result


def summarize_indexed_pdf(
    file_hash: str,
    summary_format: str = "5 Lines",
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
    model_name: str = MODEL_NAME,
    ollama_url: str = OLLAMA_URL,
    collection: Any = None,
    llm_fn: Callable[[str], str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Summarize an indexed PDF in ChromaDB by file_hash using Map-Reduce and Ollama."""
    return summarize_pdf(
        file_hash=file_hash,
        summary_format=summary_format,
        db_path=db_path,
        collection_name=collection_name,
        model_name=model_name,
        ollama_url=ollama_url,
        collection=collection,
        llm_fn=llm_fn,
        progress_callback=progress_callback,
    )


def main() -> None:
    """CLI utility to inspect uploaded PDFs or run map-reduce summarization."""
    parser = argparse.ArgumentParser(
        description="Summarize an uploaded PDF from ChromaDB using local Ollama."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List uploaded PDFs with file_hash available in ChromaDB.",
    )
    parser.add_argument(
        "--hash",
        dest="file_hash",
        help="SHA-256 file_hash of the uploaded PDF to summarize.",
    )
    parser.add_argument(
        "--format",
        dest="summary_format",
        default="5 Lines",
        help="Summary format: '2 Lines', '5 Lines', or 'Detailed'.",
    )
    args = parser.parse_args()

    if args.list:
        pdfs = list_uploaded_pdfs()
        if not pdfs:
            print("No uploaded PDFs with file_hash found in ChromaDB.")
            return
        for item in pdfs:
            print(
                f"- {item['document']} | chunks={item['chunk_count']} | "
                f"pages={item['page_count']} | hash={item['file_hash']}"
            )
        return

    if not args.file_hash:
        parser.print_help()
        return

    result = summarize_pdf(
        file_hash=args.file_hash,
        summary_format=args.summary_format,
    )
    if result["status"] != "success":
        print(f"[ERROR] {result['error']}")
        raise SystemExit(1)

    print(
        f"=== Summary ({result['summary_format']}) for {result['document']} "
        f"({result['total_pages']} pages, {result['total_chunks']} chunks) ===\n"
    )
    print(result["final_summary"])


if __name__ == "__main__":
    main()
