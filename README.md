# Offline Defence Document Assistant Using Small Language Models (SLM)

An offline, locally running AI assistant designed for publicly available, unclassified Indian defence procurement and policy documents.

## Core Objectives

1. **Context-Aware Acronym Expansion**
   - Identify defence-related acronyms in a given sentence.
   - Expand each acronym based on surrounding context with a concise one-line explanation.
   - Handle ambiguous acronyms safely and avoid guessing when context is unclear.

2. **Source-Grounded Defence Document Summarisation**
   - Extract text from uploaded PDF documents using PyMuPDF.
   - Generate concise summaries strictly under **120 words** using only facts present in the source document.

## Safety & Offline Principles

- Processes only publicly available, unclassified defence procurement and policy documents.
- Runs locally without paid or cloud-based generative AI APIs.
- Includes safe refusal handling for out-of-scope or restricted defence topics.

## Project Status

- **Phase 1:** Environment setup and project folder structure (in progress / verification).
