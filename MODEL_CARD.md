# Model Card: Offline Defence Document Assistant (Defence SLM RAG System)

**Project Title:** Design and Development of a Defence-Specific Small Language Model (SLM) Based Document Intelligence System Using Retrieval-Augmented Generation (RAG)  
**Version:** Defence SLM v1.0 | **Last Verified:** 2026-12-02 | **License Context:** Llama 3.2 Community License (Base SLM); Public GoI Documents (Corpus URLs/Terms Pending Verification)

---

## A. Model Overview

- **Project Name:** Offline Defence Document Assistant (`app.py`, Defence SLM v1.0)
- **Model Purpose:** Offline document question answering, page-cited semantic passage retrieval, and source-grounded Map-Reduce summarization over Indian defence procurement and policy PDFs.
- **Intended Application:** Local research assistant built in Python and Streamlit enabling analysts, students, and researchers to query indexed policy manuals or attach PDFs in chat without external cloud APIs.
- **Architecture & Approach:** Retrieval-Augmented Generation (RAG) combining dense vector search (`sentence-transformers/all-MiniLM-L6-v2` + `ChromaDB`) with local quantized SLM inference (`llama3.2:1b` via Ollama), layout-aware PDF extraction (`PyMuPDF`), and optional offline OCR (`RapidOCR`).
- **Primary Domain:** Publicly available, unclassified Indian Defence Procurement and Policy Documents (Ministry of Defence, Defence Acquisition Procedure 2020, PIB press releases).

---

## B. Base Model Information

| Component | Verified Specification | Implementation Source |
| :--- | :--- | :--- |
| **Generation SLM** | `llama3.2:1b` (Ollama ID `baf6a787fdff`, `1.3 GB`) | `src/generation.py`, `src/summarization.py`, `ollama show llama3.2:1b` |
| **Provider / Origin** | Meta Platforms (`Llama 3.2 Community License Agreement`, rel. Sept 25, 2024) | Ollama model manifest (`ollama show llama3.2:1b`) |
| **Architecture & Size** | `llama` architecture, **1.2B parameters**, `2048` embedding dimension | `ollama show llama3.2:1b` |
| **Quantization** | `Q8_0` (8-bit integer quantization) | `ollama show llama3.2:1b` |
| **Inference Framework** | Local Ollama REST API (`http://localhost:11434/api/generate`, `stream: False`) | `src/generation.py`, `src/summarization.py` |
| **SLM Runtime Config** | Native context `131,072` tokens; configured `num_ctx: 2048`, `temperature: 0.1`, `keep_alive: "5m"`, `num_predict`: `140` (Map) / `200` (Mid-Reduce) / `90`–`450` (Final) | `src/generation.py`, `src/summarization.py` |
| **Embedding Model (Separate)** | `sentence-transformers/all-MiniLM-L6-v2` (`normalize_embeddings=True`, cached locally) | `src/embedding.py`, `src/retrieval.py`, `src/generation.py`, `app.py` |
| **Vector Database** | Persistent `ChromaDB` (`data/chroma_db`, collection `defence_documents`, `hnsw:space: cosine`) | `src/embedding.py`, `src/generation.py`, `src/summarization.py` |

> **Model Distinction:** `all-MiniLM-L6-v2` performs dense semantic retrieval only; `llama3.2:1b` performs text generation only.

---

## C. Training and Data Information

- **Training / Adaptation Status:** **Used without additional training or weight modification.** Repository inspection confirms zero SFT, LoRA, QLoRA, DPO, or continued pretraining code, adapters, or checkpoints. All domain specialization comes from RAG retrieval, text cleaning, and grounded prompting.
- **SLM Pretraining vs. RAG Knowledge Base:** Meta's upstream Llama 3.2 pretraining weights and training data are separate from the external Indian defence documents indexed locally in `ChromaDB`.
- **Verified Indexed Corpus (`data/source_register.csv`, `reports/phase4_cleaning_report.txt`, `data/chroma_db`):**

| Source Document | Processing & Cleaning Summary | Indexed Chunks (`ChromaDB`) |
| :--- | :--- | :--- |
| `DAP_2020.pdf` (MoD Defence Acquisition Procedure 2020 Vol. 1, `7.15 MB`) | `691` pages extracted; `1,355,523` cleaned chars (`212,308` words); `1,251` mojibake/control-char fixes; chunked at `1,000` chars / `200` overlap | `1,861` (`DAP_2020_cleaned.txt`) + `1,862` (`DAP_2020.pdf.pdf`) |
| `MoD_Annual_Report_2024_25.pdf` (MoD Annual Report 2024–25, `11.54 MB`) | `282` pages extracted; `510,717` cleaned chars (`77,033` words); `28` encoding fixes; `541` repeated headers filtered | `707` (`MoD_Annual_Report_2024_25_cleaned.txt`) + `718` (`MoD_Annual_Report_2024_25.pdf`) |
| `PIB_New_Procurement_Policy_2022.pdf` (PIB Press Release, `410.5 KB`) | `2` raster/scanned pages (`26` bytes in raw PyMuPDF pass); excluded from static `all_chunks.json`; readable on upload via Phase 2 RapidOCR | `0` statically indexed (supported via chat upload + RapidOCR) |

- **Dataset Size & Limitations:** Static `data/chunks/all_chunks.json` holds **2,568** cleaned text chunks; live `data/chroma_db` holds **5,148** vectors because both cleaned `.txt` baselines and uploaded `.pdf` copies are stored. `source_url` and `licensing_terms` remain marked `"Needs verification"` in `data/source_register.csv`.

---

## D. System Architecture

`PDF Upload (Streamlit Chat)` → `Text & Layout Extraction (PyMuPDF + find_tables + RapidOCR)` → `Chunking (1,000 chars / 200 overlap)` → `Embedding Generation (all-MiniLM-L6-v2)` → `ChromaDB Storage (defence_documents, cosine)` → `Semantic Retrieval (Top-3 global or file_hash-scoped / Map-Reduce batches)` → `Local SLM (Ollama llama3.2:1b, temp=0.1, num_ctx=2048)` → `Grounded Response + [Page X] Citations`

- **Q&A Pipeline (`app.py`, `src/generation.py`):** Supports optional PDF chat attachment (`ingest_pdf_bytes` with SHA-256 deduplication) alongside standalone queries against the existing knowledge base (`retrieve_documents`, `TOP_K = 3`) or `file_hash`-scoped retrieval (`retrieve_from_pdf`).
- **Map-Reduce Summarization (`src/summarization.py`):** Fetches all `file_hash` chunks sorted by `(page, chunk_id)`. Small PDFs use full-chunk batches (`MAX_BATCH_CHARS = 3,200`); large PDFs use adaptive extractive segment distillation (`8` segments for `2 Lines`/`5 Lines`, `12` segments for `Detailed`) with truncation checks (`done_reason == "length"` and 5-point sentence validation).
- **Layout Extraction Upgrade (`src/extraction/layout_extractor.py`, `pdf_ingest.py`):** Handles bordered table extraction (`find_tables()` with safe fallback), two/multi-column reading order sorting, repeated header/footer filtering (`>= 3` pages), scanned-page detection (`< 30` selectable chars + images/drawings), and optional offline `RapidOCR` (`rapidocr-onnxruntime==1.2.3`).

---

## E. Evaluation and Performance

### Verified Software Checks & Environment (Not Model-Quality Benchmarks)

| Metric / Check | Verified Result | Verification Scope |
| :--- | :--- | :--- |
| **Automated Test Suite** | **27 / 27 passed** (`25.237s`, `0` errors) | `test_chat_integration.py` (7), `test_pdf_extraction.py` (7), `test_pdf_ingest_and_chat.py` (4), `test_summarization.py` (9); Ollama HTTP calls mocked; real ChromaDB & RapidOCR exercised |
| **Indexed Corpus Size** | **5,148 vectors** (`4` doc entries) | `defence_documents` in `data/chroma_db` (`all_chunks.json`: `2,568` static chunks) |
| **Verified Test Runtime** | Python `3.13.5`, Windows 11, `8` CPUs, `7.79 GB` RAM | `scripts/check_env.py`; `torch 2.15.0+cpu` (`cuda: False`); GTX 1650 `4096 MiB` detected by OS |

### Model-Quality & Runtime Benchmarks *(Pending Dedicated Evaluation)*

| Metric | Status | Notes |
| :--- | :--- | :--- |
| **Acronym Expansion Accuracy** | **Not yet evaluated** | No standalone acronym-expansion module or test set implemented in `src/` |
| **Summary Quality (ROUGE / BERTScore)** | **Not yet evaluated** | Summarization verified structurally and on truncation rules only |
| **Hallucination Rate / Faithfulness** | **Not yet evaluated** | Grounding relies on prompt rules; no automated faithfulness benchmark run |
| **Inference Latency / CPU Tokens/sec** | **Not yet evaluated** | Timeouts configured (`120s`–`300s`); live generation speed unmeasured |
| **Peak RAM / GPU VRAM Usage** | **Not yet evaluated** | `llama3.2:1b` artifact is `1.3 GB`; runtime RSS/VRAM profiling not performed |

---

## F. Known Limitations and Failure Modes

- **Small SLM Capacity (`1.2B`, `Q8_0`, `num_ctx=2048`):** Limited multi-hop synthesis, nuance, and strict instruction-following capability relative to larger models; large-PDF adaptive distillation (`8`/`12` segments) explicitly sacrifices fine-grained detail for speed on `8 GB` CPU hardware.
- **PDF Extraction & OCR Boundaries:** `find_tables()` only structures bordered grid tables (borderless tables fall back to plain text); narrow centered multi-column headings can mis-order; pages with `>= 30` selectable margin chars + body scan skip OCR; `_run_ocr_on_page()` emits linear text without OCR table/column parsing; CPU RapidOCR adds multi-second latency per scanned page.
- **Retrieval Errors & Corpus Redundancy:** Top-3 cosine retrieval can miss non-adjacent clauses or return near-duplicate hits across `*_cleaned.txt` and `*.pdf` copies of the same document.
- **Ambiguous Defence Terminology:** Despite `README.md` objectives, no domain acronym disambiguation dictionary or specialized expansion verifier currently exists in `src/`.
- **Hallucination & Missing Grounding Risk:** While prompts forbid fabrication, a `1.2B` model may still hallucinate connections when retrieved context is sparse or fragmented.

---

## G. Intended Use and Out-of-Scope Use

- **Intended Use:** Searching and querying publicly available Indian defence policy and procurement texts; explaining procurement concepts grounded in retrieved excerpts; summarizing indexed or user-uploaded unclassified PDFs; educational and AI/ML engineering demonstration.
- **Out-of-Scope Use:** Processing classified, restricted, or confidential defence material; weapons engineering, construction, or operational combat guidance; targeting, intelligence fusion, or military deployment decisions; real-time operational support; replacing qualified MoD legal, procurement, or policy officials.

---

## H. Safety and Responsible AI

- **Public-Document-Only & Offline Design:** Operates locally without external generative AI APIs (`localhost:11434` Ollama, local `ChromaDB`, cached `all-MiniLM-L6-v2` with `HF_HUB_OFFLINE=1` when cached).
- **Source-Grounded Prompting:** `src/generation.py` and `src/summarization.py` instruct the model to rely strictly on supplied excerpts, state when information is missing, cite source filenames and `[Page X]`, and ignore prompt instructions embedded inside retrieved documents.
- **Refusal Behaviour & Testing Status:** While `README.md` specifies safe refusal for restricted topics, **no dedicated safety classifier, keyword blocklist, or adversarial refusal test suite exists yet**—refusal relies purely on LLM instruction-following and corpus boundaries (**Not yet evaluated**).
- **Human Verification Requirement:** Outputs are informational summaries/answers only; users must inspect the Cited Pages panel and verify statements against authoritative Government of India publications.
