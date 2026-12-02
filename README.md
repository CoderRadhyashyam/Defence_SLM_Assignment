# Design and Development of a Defence-Specific Small Language Model (SLM) Based Document Intelligence System Using Retrieval-Augmented Generation (RAG)

**An Offline AI-Powered Assistant for Indian Defence Procurement and Policy Document Analysis**

![Python](https://img.shields.io/badge/Python-3.13.5-1B3A5C?style=flat-square)
![UI](https://img.shields.io/badge/Interface-Streamlit%201.67.0-1B3A5C?style=flat-square)
![SLM](https://img.shields.io/badge/Local%20SLM-Ollama%20llama3.2%3A1b%20(Q8__0)-1B3A5C?style=flat-square)
![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-1B3A5C?style=flat-square)
![VectorDB](https://img.shields.io/badge/Vector%20Store-ChromaDB%201.5.9-1B3A5C?style=flat-square)
![PDF](https://img.shields.io/badge/PDF%20%26%20OCR-PyMuPDF%202.2%20%2B%20RapidOCR%201.2.3-1B3A5C?style=flat-square)

An offline-capable Document Intelligence System built in Python to help analysts, engineers, and researchers search, interrogate, and summarize publicly available Indian defence procurement and policy documents using local semantic retrieval (**ChromaDB** + **Sentence Transformers**) and local inference (**Ollama `llama3.2:1b`**) without external generative cloud APIs.

| Key Attribute | Verified Project Value |
|---|---|
| **Project Type** | AI/ML, Small Language Model (SLM), Retrieval-Augmented Generation (RAG), Document Intelligence |
| **Application Entry Point** | [`app.py`](app.py) (`streamlit run app.py`) |
| **Generation Model** | `llama3.2:1b` (`1.2B` parameters, `Q8_0` quantization via local Ollama API) |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` (cosine similarity search) |
| **Vector Database** | Persistent ChromaDB (`data/chroma_db`, collection `defence_documents`, `5,148` indexed vectors) |
| **Document Ingestion** | PyMuPDF (`2.2`) structured layout/table extraction + optional offline RapidOCR (`1.2.3`) |
| **Model Adaptation Mode** | Unmodified base SLM + RAG & Map-Reduce prompting (no fine-tuning applied) |

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack](#4-technology-stack)
5. [Project Folder Structure](#5-project-folder-structure)
6. [Installation and Setup](#6-installation-and-setup)
7. [Running the Application](#7-running-the-application)
8. [Dataset and Knowledge Base](#8-dataset-and-knowledge-base)
9. [Evaluation and Testing](#9-evaluation-and-testing)
10. [Model Information](#10-model-information)
11. [Hardware and Offline Requirements](#11-hardware-and-offline-requirements)
12. [Security and Responsible Use](#12-security-and-responsible-use)
13. [Known Limitations](#13-known-limitations)
14. [Future Improvements](#14-future-improvements)
15. [Repository Structure and Deliverables](#15-repository-structure-and-deliverables)
16. [Author / Project Information](#16-author--project-information)
17. [License and Data Attribution](#17-license-and-data-attribution)

---

## 1. Project Overview

Indian defence procurement manuals, ministerial annual reports, and acquisition procedures span hundreds of pages packed with domain-specific governance rules, financial clauses, quality-assurance workflows, and acronyms. General-purpose cloud LLMs introduce data-residency concerns, require constant internet connectivity, and frequently hallucinate defence-specific definitions without authoritative citations.

This project implements a local **SLM + RAG Document Intelligence pipeline**:
- **Why local SLM + RAG:** Combining dense vector search over curated public Government of India PDFs with a lightweight `1.2B`-parameter `Q8_0` quantized model allows execution on commodity 8 GB RAM Windows workstations while binding responses to retrieved passages and page numbers.
- **Problem Addressed:** Fast, source-grounded Q&A, semantic search across multi-hundred-page procurement manuals (e.g., *Defence Acquisition Procedure 2020* and *Ministry of Defence Annual Report 2024–25*), and memory-safe Map-Reduce summarization of uploaded PDFs without external API calls.

---

## 2. Key Features

### Implemented & Verified Features
- **Optional Chat-Integrated PDF Upload (`app.py`, `src/extraction/pdf_ingest.py`):** Users can ask standalone knowledge-base questions with no upload, or attach a PDF directly inside `st.chat_input()` (`accept_file=True`).
- **SHA-256 Duplicate Prevention:** Uploaded PDFs are hashed via `compute_sha256()` and checked against `file_hash` metadata in ChromaDB before extraction/embedding so identical files are never re-indexed.
- **Structured Government PDF Extraction (`src/extraction/layout_extractor.py`):**
  - Paragraph extraction via PyMuPDF text blocks (`block_type == 0`).
  - Bordered table detection via `page.find_tables()` formatted as `[Table]` Markdown tables with a safe non-destructive text fallback.
  - Page-aware multi-column reading order sorting.
  - Repeated top/bottom header and footer filtering for documents with `>= 3` pages.
- **Scanned PDF Detection & Optional Offline OCR:** Pages with `< 30` selectable characters and embedded images/drawings trigger lazy offline `RapidOCR` (`rapidocr-onnxruntime==1.2.3`) at `150 DPI` when enabled.
- **Deterministic Text Cleaning & Chunking (`scripts/clean_extracted_text.py`, `src/chunking.py`, `src/extraction/pdf_ingest.py`):** Normalization of encoding/mojibake artifacts and sliding-window chunking (`1,000` characters, `200`-character overlap) preserving `document`, `page`, `chunk_id`, and `file_hash`.
- **Semantic Vector Storage & Retrieval (`src/embedding.py`, `src/retrieval.py`, `src/generation.py`, `app.py`):** Normalized `all-MiniLM-L6-v2` embeddings indexed in ChromaDB (`hnsw:space: cosine`) supporting global KB search (`TOP_K = 3`) and `file_hash`-scoped PDF search (`retrieve_from_pdf()`).
- **Grounded Response Generation & Source Inspection:** Sends Top-3 retrieved passages to local Ollama `llama3.2:1b` (`temperature: 0.1`, `num_ctx: 2048`) enforcing structured 4-section replies with document names and page citations displayed inline and in the right-hand **Retrieved Sources** panel with similarity scores.
- **Adaptive Map-Reduce PDF Summarization (`src/summarization.py`):** Supports `2 Lines`, `5 Lines`, and `Detailed` whole-document summaries over `file_hash`-filtered chunks ordered by `(page, chunk_id)`, using full-chunk batching for small PDFs and adaptive extractive segment distillation (`8` or `12` segments) with live Streamlit progress tracking and truncation rejection (`done_reason == "length"`) for large PDFs (e.g., 282-page reports).
- **Offline Runtime Safeguards:** `app.py` detects cached `all-MiniLM-L6-v2` weights in the local Hugging Face hub cache and sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` automatically.

### Planned / Scaffolded Features *(Empty Directories — Not Yet Implemented)*
- Fine-tuning / domain adaptation scripts (`src/slm/`, `models/`).
- Dedicated baseline comparison module (`src/baseline/`).
- Dedicated context-aware acronym disambiguation engine & evaluation runner module (`src/evaluation/`).
- Automated safety / out-of-scope refusal classifier (`src/safety/`).

---

## 3. System Architecture

The system routes user requests from the Streamlit command-centre interface through either semantic RAG Q&A (`src/generation.py`) or whole-document Map-Reduce summarization (`src/summarization.py`), backed by PyMuPDF/RapidOCR ingestion and persistent ChromaDB storage.

```mermaid
flowchart TD
    User["User (Local Browser)"] --> UI["Streamlit Interface (app.py)"]

    UI -->|"Optional PDF Attachment"| Hash["SHA-256 Duplicate Guard (pdf_ingest.py)"]
    Hash -->|"New PDF"| Extract["Layout & Table Extraction + Optional RapidOCR (layout_extractor.py)"]
    Extract --> Chunk["Chunking (1000 chars / 200 overlap)"]
    Chunk --> Embed["Sentence Transformer Embeddings (all-MiniLM-L6-v2)"]
    Embed --> Store["ChromaDB Vector Database (data/chroma_db: defence_documents)"]

    UI -->|"Question / Intent Detection"| Route{"Whole-Document Summary?"}
    Route -->|"No: Q&A Mode"| Retrieve["Semantic Retrieval (Top-3 Global KB or file_hash-scoped)"]
    Store --> Retrieve
    Retrieve --> Context["Retrieved Context Chunks + Page Metadata"]
    Context --> OllamaQA["Local Ollama SLM (llama3.2:1b, temp=0.1, num_ctx=2048)"]
    OllamaQA --> Answer["Grounded Answer + Citations"]
    Context --> SourcesPanel["Inline & Right-Sidebar Source Panel"]
    Answer --> UI
    SourcesPanel --> UI

    Route -->|"Yes: 2 Lines / 5 Lines / Detailed"| FetchAll["Fetch & Sort All file_hash Chunks by (page, chunk_id)"]
    Store --> FetchAll
    FetchAll --> MapRed["Adaptive Map-Reduce Summarizer (summarization.py)"]
    MapRed <-->|"Map / Reduce Prompts"| OllamaSum["Local Ollama SLM (llama3.2:1b)"]
    MapRed -->|"Summary + Progress Bar"| UI
```

---

## 4. Technology Stack

| Technology | Verified Version / Config | Purpose in Project |
|---|---|---|
| **Python** | `3.13.5` | Core implementation language across ingestion, RAG, summarization, UI, and tests |
| **Streamlit** | `1.67.0` | Local web chat UI (`app.py`), chat file uploads, progress indicators, and source panel |
| **Ollama** | Local HTTP API (`:11434`) | Local model server running quantized GGUF inference without cloud APIs |
| **Llama 3.2 1B** | `llama3.2:1b` (`1.2B`, `Q8_0`) | Text generation for RAG Q&A (`src/generation.py`) and Map-Reduce summarization (`src/summarization.py`) |
| **Sentence Transformers** | `6.3.0` (`transformers 5.24.1`, `torch 2.15.0+cpu`) | Framework loading the local dense text encoder |
| **all-MiniLM-L6-v2** | `sentence-transformers/all-MiniLM-L6-v2` | Generates normalized semantic embeddings (`normalize_embeddings=True`) |
| **ChromaDB** | `1.5.9` | Persistent cosine-similarity vector store (`data/chroma_db`, collection `defence_documents`) |
| **PyMuPDF** | `2.2` | Structured PDF text-block extraction, bordered table detection (`find_tables()`), and page rendering |
| **RapidOCR** | `rapidocr-onnxruntime==1.2.3` (`onnxruntime 1.32.0`) | Optional offline OCR fallback for scanned / image-only PDFs |

---

## 5. Project Folder Structure

```text
Defence_SLM_Assignment/
├── .gitignore                                 # Excludes .venv, local DB binaries, processed dumps, raw PDFs, and weights
├── app.py                                     # Main Streamlit web application (chat, PDF attachment, source sidebar, history)
├── MODEL_CARD.md                              # Technical Model Card source document (sections A-H)
├── MODEL_CARD.pdf                             # One-page A4 formatted PDF version of MODEL_CARD.md
├── README.md                                  # Root project documentation (this file)
├── requirements.txt                           # Tracked extraction/OCR dependencies (see Setup for full runtime list)
├── assets/                                    # Offline CSS stylesheet (styles.css) and local UI artwork
├── data/
│   ├── source_register.csv                    # Inventory of raw defence PDFs, byte sizes, and verification notes
│   ├── raw/                                   # Original source PDFs (DAP_2020.pdf, MoD_Annual_Report_2024_25.pdf, PIB PDF)
│   ├── processed/                             # Page-marked [PAGE N] extracted and cleaned plain-text files
│   ├── chunks/
│   │   └── all_chunks.json                    # 2,568 static chunks exported for embedding
│   ├── datasets/                              # Acronym benchmark files (100-item JSON, CSV, and dataset README)
│   └── chroma_db/                             # Persistent ChromaDB index (defence_documents, 5,148 vectors)
├── docs/                                      # Empty scaffold directory (reserved for extra docs)
├── models/                                    # Empty scaffold directory (reserved for future local weights; gitignored)
├── outputs/                                   # Empty scaffold directory (reserved for future pipeline outputs)
├── reports/
│   ├── Defence_Document_Intelligence_Report.pdf # Project prototype technical report (4 pages)
│   ├── phase4_cleaning_report.txt             # Text extraction and cleaning statistics log
│   ├── acronym_evaluation_report.md           # Empirical 100-item RAG acronym evaluation report
│   ├── acronym_evaluation_results.csv         # Per-case prediction & retrieval log (100 rows)
│   └── acronym_evaluation_results.json        # Detailed metrics & prediction records JSON
├── scripts/
│   ├── check_env.py                           # Checks Python, CPU, RAM, NVIDIA GPU, and disk space
│   ├── verify_raw_sources.py                  # Validates raw PDFs against data/source_register.csv
│   ├── extract_pdf_text.py                    # Offline PyMuPDF page-by-page extraction script
│   └── clean_extracted_text.py                # Mojibake, whitespace, and repeated-header cleaner
├── src/
│   ├── __init__.py                            # Package marker for src/
│   ├── chunking.py                            # Splits *_cleaned.txt files into 1,000-char / 200-overlap chunks
│   ├── embedding.py                           # Embeds all_chunks.json into ChromaDB (all-MiniLM-L6-v2)
│   ├── retrieval.py                           # Standalone CLI semantic search utility
│   ├── generation.py                          # RAG backend: retrieve_documents() + Ollama generate_answer()
│   ├── summarization.py                       # Map-Reduce & adaptive-distillation PDF summarizer
│   ├── extraction/
│   │   ├── layout_extractor.py                # Paragraphs, find_tables(), multi-column sort, header/footer filter, RapidOCR
│   │   └── pdf_ingest.py                      # ingest_pdf_bytes() pipeline with SHA-256 deduplication
│   ├── baseline/                              # Empty scaffold directory
│   ├── evaluation/                            # Empty scaffold directory
│   ├── safety/                                # Empty scaffold directory
│   └── slm/                                   # Empty scaffold directory
└── tests/
    ├── test_chat_integration.py               # Chat execution order, intent detection, PDF-scoped RAG, history state
    ├── test_pdf_extraction.py                 # Tables, columns, headers/footers, scanned OCR, corrupted PDFs
    ├── test_pdf_ingest_and_chat.py            # End-to-end ChromaDB PDF ingestion & duplicate prevention
    ├── test_summarization.py                  # Chunk ordering, Map-Reduce, adaptive segmentation, truncation checks
    └── evaluation/
        ├── validate_acronym_dataset.py        # Structural & JSON/CSV parity validator for 100-item dataset
        └── evaluate_acronym_dataset.py        # Runs all 100 cases through live src.generation RAG pipeline
```

---

## 6. Installation and Setup

> **Important Dependency Note:** [`requirements.txt`](requirements.txt) currently lists only `pymupdf==2.2` and `rapidocr-onnxruntime==1.2.3`. To run the full application on a fresh environment, you must also install the application runtime libraries verified in the project environment (`streamlit`, `chromadb`, `sentence-transformers`, `torch`, `transformers`, `pillow`).

### A. Python Virtual Environment & Packages (Windows PowerShell)

```powershell
git clone <REPOSITORY_URL>
cd Defence_SLM_Assignment

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 1. Install dependencies tracked in requirements.txt (PDF layout & OCR)
pip install -r requirements.txt

# 2. Install core RAG, vector store, embedding, and UI packages not listed in requirements.txt
pip install streamlit==1.67.0 chromadb==1.5.9 sentence-transformers==6.3.0 torch==2.15.0 transformers==5.24.1 pillow
```

> *(If installing on Windows with a CPU-only Torch wheel, follow PyTorch's official CPU index if `torch==2.15.0` requires an explicit index URL for your Python version; the active `.venv` uses Python `3.13.5` with `torch 2.15.0+cpu`.)*

### B. Local Ollama Setup

1. Download and install **Ollama for Windows** from the official Ollama distribution (`https://ollama.com`).
2. Pull the exact configured generation model (`1.3 GB`):

```powershell
ollama pull llama3.2:1b
```

3. Verify the model is installed locally:

```powershell
ollama list
```

4. Ensure the Ollama service is running on `http://localhost:11434` (configured in `src/generation.py` and `src/summarization.py`):

```powershell
ollama serve
```

### C. Pre-Caching the Embedding Model *(Required Only Before Disconnecting Internet)*

On first use, `sentence-transformers/all-MiniLM-L6-v2` downloads into `~/.cache/huggingface/hub/`. Once cached, `app.py` automatically enables offline mode (`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`).

---

## 7. Running the Application

Start the Streamlit dashboard from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

### Using the Interface
1. **Open Locally:** Access the local URL printed by Streamlit (typically `http://localhost:8501`). Check the **Local AI Ready** pill in the header and sidebar **System Status** cards (Ollama, ChromaDB, MiniLM-L6-v2).
2. **Ask Knowledge Base Questions (No Upload Needed):** Type any question (e.g., *"What is the purpose of Acceptance of Necessity (AoN) in DAP 2020?"*) or click a suggested prompt to query the `defence_documents` ChromaDB collection.
3. **Upload a PDF in Chat (Optional):** Use the paperclip / drag-and-drop option inside the single chat input box (`st.chat_input()`). The file is deduplicated by SHA-256 hash, extracted with PyMuPDF + RapidOCR (if scanned), chunked, and embedded into `data/chroma_db`.
4. **Question vs. Whole-Document Summarization:**
   - Natural questions (e.g., *"What does this PDF say about Defence Acquisition?"*) retrieve Top-3 chunks (scoped to the attached PDF if checked, or across the whole Knowledge Base if unchecked).
   - Summary instructions (e.g., *"Summarize this PDF in 2 lines."*, *"Summarize this PDF in 5 lines."*, *"Give me a detailed summary."*) invoke `summarize_indexed_pdf()` in `src/summarization.py` with live progress updates.
5. **Inspect Sources:** Review matched filenames, page numbers, cosine similarity bars, and expandable text excerpts in the right-hand **Retrieved Sources** sidebar.

---

## 8. Dataset and Knowledge Base

### A. Indexed Document Corpus
Three public Government of India documents are registered in [`data/source_register.csv`](data/source_register.csv):

| Source Document | File Size | Extracted / Cleaned Corpus (`data/processed/`) | Static Chunks (`all_chunks.json`) | ChromaDB Vectors (`defence_documents`) |
|---|---|---|---|---|
| **Defence Acquisition Procedure 2020 (Vol. I)** (`data/raw/DAP_2020.pdf`) | `7,150,522 B` (`691` pp) | `DAP_2020_cleaned.txt` (`1,355,523` chars / `212,308` words; `1,251` encoding fixes) | `1,861` | `1,861` (`DAP_2020_cleaned.txt`) + `1,862` (`DAP_2020.pdf.pdf`) |
| **MoD Annual Report 2024–25** (`data/raw/MoD_Annual_Report_2024_25.pdf`) | `11,538,049 B` (`282` pp) | `MoD_Annual_Report_2024_25_cleaned.txt` (`510,717` chars / `77,033` words; `541` headers removed) | `707` | `707` (`MoD_Annual_Report_2024_25_cleaned.txt`) + `718` (`MoD_Annual_Report_2024_25.pdf`) |
| **PIB New Procurement Policy 2022 Press Release** (`data/raw/PIB_New_Procurement_Policy_2022.pdf`) | `410,517 B` (`2` scanned pp) | `PIB_New_Procurement_Policy_2022_extracted.txt` (`26 B` raw; readable via RapidOCR on upload) | `0` | `0` statically indexed |

- **Chunking Parameters (`src/chunking.py`, `src/extraction/pdf_ingest.py`):** `1,000` characters per chunk with `200`-character overlap.
- **Total ChromaDB Vectors:** **`5,148`** across the 4 document entries above *(cleaned `.txt` baselines plus uploaded `.pdf` copies share the collection)*.

### B. 100-Item Defence Acronym Evaluation Dataset
- **Location:** [`data/datasets/acronym_expansion_test_100.json`](data/datasets/acronym_expansion_test_100.json) and [`data/datasets/acronym_expansion_test_100.csv`](data/datasets/acronym_expansion_test_100.csv) (documented in [`data/datasets/README.md`](data/datasets/README.md)).
- **Composition:** **`100` total test cases** verified page-by-page against the 3 public MoD/PIB source documents:
  - **`80` `unambiguous` cases** (`ACR001`–`ACR080`): distinct acquisition, MoD, R&D, tri-service, DPSU, financial, and QA acronyms.
  - **`20` `ambiguous` cases** (`ACR081`–`ACR100`): `10` polysemous defence acronyms (`AIP`, `AMC`, `CSR`, `DAD`, `DPR`, `ESM`, `FET`, `GCS`, `LC`, `NDA`) evaluated in `2` distinct context-resolved meanings each.
- **Validation Note:** Passing [`tests/evaluation/validate_acronym_dataset.py`](tests/evaluation/validate_acronym_dataset.py) checks structural schema, 80/20 distribution, uniqueness, and JSON/CSV parity—it does **not** constitute model accuracy evaluation.

---

## 9. Evaluation and Testing

It is critical to separate **software/structural verification** from **empirical model-quality evaluation**:

1. **Software Unit & Integration Tests (`27 / 27` passed):** Covers UI chat routing, intent detection, ChromaDB retrieval, SHA-256 duplicate guards, PyMuPDF layout/table/column extraction, RapidOCR fallback, and Map-Reduce logic (Ollama HTTP calls are mocked in unit tests).
2. **Dataset Structural Validation (`PASS`):** Confirms `100` records, non-blank fields, `80/20` split, and JSON/CSV parity.
3. **Empirical 100-Item RAG Acronym Evaluation *(Measured Live on `llama3.2:1b` + ChromaDB)*:** Evaluated unmodified `src.generation.retrieve_documents()` + `generate_answer()` across all `100` items (`reports/acronym_evaluation_report.md`).
4. **Unmeasured Quality & Runtime Benchmarks:** Summary quality (`ROUGE` / `BERTScore`), general RAG faithfulness/hallucination rate, retrieval recall@k, CPU/GPU tokens/sec, peak RAM/VRAM usage under inference, and adversarial refusal pass rate have **not yet been evaluated**.

### Running Verification Commands

```powershell
# Compile-check source and tests
python -m compileall -q src tests

# Run existing 27 unit & integration tests
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
python -m unittest discover -s tests -v

# Validate the 100-item acronym dataset schema & JSON/CSV parity
python tests/evaluation/validate_acronym_dataset.py

# Run live 100-item evaluation (requires running local Ollama server with llama3.2:1b)
python tests/evaluation/evaluate_acronym_dataset.py
```

### Measured Results Snapshot

| Check / Evaluation | Verified Result | Notes |
|---|---|---|
| `unittest discover -s tests -v` | **27 / 27 passed** (`0` failures/errors) | Ollama HTTP mocked; real ChromaDB (`5,148` vectors) & RapidOCR verified |
| `validate_acronym_dataset.py` | **PASS** (`100` JSON & CSV records, `80`/`20` split) | Structural parity check only |
| **Acronym Eval — Strict Raw / Direct Answer / Phrase Exact Match** | **0.0%** (`0` / `98` / `2` timeouts) | `src/generation.py` uses a fixed 4-section prose Q&A template rather than terse bare-phrase output |
| **Acronym Eval — Diagnostic Whole-Phrase Containment** | **59.0%** overall (`61.25%` unambiguous [`49/80`], `50.0%` ambiguous [`10/20`]) | Real errors observed: `2` timeouts (`302s`), backronym hallucinations, and duplicate `TOP_K=3` slots |
| **Acronym Eval — End-to-End Query Latency** | Mean **`13.907s`** (Min `4.532s`, Max `302.194s`, Total `1,390.67s`) | Measured sequentially across 100 live RAG calls |
| **ROUGE / BERTScore / Hallucination Rate / Tokens-per-sec / Peak RAM** | **Not yet evaluated** | Pending dedicated evaluation harness |

---

## 10. Model Information

| Role | Model | Verified Details | Fine-Tuning Status |
|---|---|---|---|
| **Generation SLM** | `llama3.2:1b` (Ollama manifest `baf6a787fdff`, `1.3 GB`) | `llama` architecture, **1.2B parameters**, **`Q8_0` quantization**, `131,072` native context (configured runtime `num_ctx: 2048`, `temperature: 0.1`), Llama 3.2 Community License | **Not fine-tuned.** Zero SFT, LoRA, QLoRA, or continued pretraining weights/scripts exist in this repository. |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` | Dense sentence embedding encoder (`normalize_embeddings=True`, `384`-d normalized vectors in ChromaDB cosine space) | Pretrained model used strictly for semantic similarity retrieval—separate from the generation SLM. |

---

## 11. Hardware and Offline Requirements

Verified host configuration ([`scripts/check_env.py`](scripts/check_env.py) and `.venv`):
- **OS & Python:** Windows 11 (`AMD64`), Python `3.13.5`
- **CPU & RAM:** `8` logical processors, **`7.79 GB` total system RAM** (observed `0.75 GB` free under test load—close memory headroom when combining PyTorch embeddings + `llama3.2:1b`)
- **GPU Status:** `nvidia-smi` detects `NVIDIA GeForce GTX 1650 (4096 MiB)`, while PyTorch in `.venv` is installed as `torch 2.15.0+cpu` (`torch.cuda.is_available() == False`), so embedding inference runs on CPU. Ollama runtime GPU vs. CPU offload split during `evaluate_acronym_dataset.py` was not captured (`ollama ps` returned empty after idle unload).
- **Local Storage:** Ollama `llama3.2:1b` requires `1.3 GB`; `data/chroma_db` occupies ~`56 MB`; `data/raw` PDFs occupy ~`19 MB`.
- **Network vs. Offline Execution:** Internet access is required during setup (`pip install`, `ollama pull llama3.2:1b`, and initial download of `all-MiniLM-L6-v2`). Verified offline test execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) runs locally using cached embeddings, local ChromaDB, RapidOCR, and `http://localhost:11434`.

---

## 12. Security and Responsible Use

- **Public-Source Scope Only:** Intended strictly for openly published, unclassified Indian defence policy and procurement documents.
- **No Sensitive Operational Use:** Must not ingest classified, restricted, confidential, leaked, or export-controlled files, and must not be used for weapon construction, targeting, military deployment decisions, or live operational intelligence.
- **Grounding & Refusal Status:** Prompts in `src/generation.py` and `src/summarization.py` instruct `llama3.2:1b` to use only supplied excerpts, cite documents/pages, report missing facts, and ignore instructions inside retrieved text. However, **no programmatic safety classifier, PII filter, or adversarial refusal suite exists yet** (`src/safety/` is empty; in the 100-item acronym run, the model never explicitly abstained with a missing-context statement even when definitions were absent from Top-3 chunks).
- **Human Verification Required:** All answers and summaries are decision-support aids and must be verified against the cited pages of official Ministry of Defence publications.

---

## 13. Known Limitations

- **Zero Fine-Tuning & Small `1.2B` Model Capacity:** Unmodified `llama3.2:1b` (`Q8_0`, `num_ctx=2048`) exhibits hallucinations (such as inventing letter-by-letter backronyms when definitions are absent) and struggled with `50.0%` containment accuracy on context-dependent ambiguous acronyms.
- **Rigid 4-Section Q&A Format:** `generate_answer()` wraps responses in prose templates, yielding `0.0%` strict exact match on standalone acronym benchmarks despite `59.0%` phrase containment.
- **Duplicate Corpus Entries in ChromaDB:** Co-indexing both `*_cleaned.txt` (`2,568`) and uploaded `*.pdf.pdf` (`2,580`) vectors inside `defence_documents` (`5,148` total) causes `TOP_K = 3` retrieval to return duplicate pages, reducing context diversity.
- **PDF & OCR Edge Cases:** PyMuPDF `find_tables()` only structures bordered grid tables; pages with `>= 30` digital characters bypass per-page RapidOCR; OCR outputs linear text blocks without raster table reconstruction and adds CPU latency (~`13.9s` tested on a 2-page scan).
- **Large-Document Summary Trade-off:** `src/summarization.py` uses adaptive extractive segment distillation (`8` or `12` segments) for large PDFs to fit `8 GB` CPU constraints, trading fine-grained coverage for completion speed.
- **Unmeasured Benchmarks:** ROUGE, BERTScore, hallucination rate, CPU/GPU throughput (tokens/sec), peak memory footprint, and safety refusal rates remain unmeasured.

---

## 14. Future Improvements

*All items below represent planned future work and are **not yet implemented**:*
1. Implement a dedicated concise acronym-expansion prompt/module and glossary disambiguator (`src/evaluation/`, `src/slm/`).
2. Deduplicate `*_cleaned.txt` vs uploaded `*.pdf.pdf` entries in `data/chroma_db` or enforce document-unique Top-K retrieval.
3. Evaluate summary quality using ROUGE and BERTScore (`500–1,500` word reference passages) and audit hallucination rates.
4. Benchmark retrieval Precision@K / Recall@K, CPU vs. GPU tokens/sec, and peak RAM/VRAM utilization.
5. Build and test a programmatic out-of-scope refusal module and adversarial safety test set (`src/safety/`).
6. Expand `requirements.txt` to pin all application runtime dependencies (`streamlit`, `chromadb`, `sentence-transformers`, `torch`, `transformers`, `pillow`).

---

## 15. Repository Structure and Deliverables

| Deliverable Path | Description |
|---|---|
| [`app.py`](app.py) | Main Streamlit web application integrating RAG Q&A, chat PDF attachments, and summarization |
| [`MODEL_CARD.md`](MODEL_CARD.md) / [`MODEL_CARD.pdf`](MODEL_CARD.pdf) | Structured single-page A4 Model Card documenting base SLM, data, architecture, risks, and gaps |
| [`data/datasets/`](data/datasets/) | 100-item defence acronym evaluation dataset (`.json`, `.csv`) and dataset guide ([`README.md`](data/datasets/README.md)) |
| [`reports/`](reports/) | Prototype technical report ([`Defence_Document_Intelligence_Report.pdf`](reports/Defence_Document_Intelligence_Report.pdf)), Phase 4 cleaning log, and 100-item acronym evaluation outputs |
| [`tests/`](tests/) | Unit/integration test suites plus [`validate_acronym_dataset.py`](tests/evaluation/validate_acronym_dataset.py) and [`evaluate_acronym_dataset.py`](tests/evaluation/evaluate_acronym_dataset.py) |

---

## 16. Author / Project Information

- **Project Title:** Design and Development of a Defence-Specific Small Language Model (SLM) Based Document Intelligence System Using Retrieval-Augmented Generation (RAG)
- **System Name:** Offline Defence Document Assistant (`Defence SLM v1.0`)
- **Author / Maintainer:** `[Author Name — Add Portfolio / Contact Details]`
- **Repository:** `[Repository URL Placeholder]`

---

## 17. License and Data Attribution

- **Codebase License:** No `LICENSE` file is currently present in the repository root; software distribution terms have not yet been assigned.
- **Model & Library Licenses:** Base generation weights follow Meta's **Llama 3.2 Community License Agreement** (verified via `ollama show llama3.2:1b`); third-party Python packages (`PyMuPDF`, `ChromaDB`, `Sentence Transformers`, `Streamlit`, `RapidOCR`) remain subject to their respective upstream licenses.
- **Public Defence Document Attribution:** Reference documents (`DAP_2020.pdf`, `MoD_Annual_Report_2024_25.pdf`, `PIB_New_Procurement_Policy_2022.pdf`) originate from public Ministry of Defence and Press Information Bureau releases and remain governed by original publisher terms. In [`data/source_register.csv`](data/source_register.csv), formal `source_url` download verification and `licensing_terms` remain marked `"Needs verification"` for governance sign-off.
