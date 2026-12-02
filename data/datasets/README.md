# Defence Acronym Expansion Evaluation Dataset (100 Items)

**Project:** Design and Development of a Defence-Specific Small Language Model (SLM) Based Document Intelligence System Using Retrieval-Augmented Generation (RAG)

---

## 1. Purpose

This benchmark dataset evaluates whether an SLM/RAG system (`llama3.2:1b` + `all-MiniLM-L6-v2` + `ChromaDB`) can accurately identify and expand Indian defence acronyms from surrounding sentence context without guessing or confusing polysemous terms.

---

## 2. Dataset Summary & Category Distribution

| Category | Label | Count | Notes |
|---|---|---:|---|
| Unambiguous defence acronyms | `unambiguous` | 80 | Distinct procurement, R&D, MoD, tri-service, DPSU, and quality-assurance acronyms (`ACR001`–`ACR080`) |
| Context-dependent / ambiguous acronyms | `ambiguous` | 20 | 10 polysemous acronyms × 2 distinct context-resolved meanings each (`ACR081`–`ACR100`) |
| **Total** | — | **100** | Stored identically in JSON and CSV |

### Polysemous Ambiguous Pairs Included (`ACR081`–`ACR100`)
- `AIP`: *Air Independent Propulsion* vs. *Annual Indigenisation Plan*
- `AMC`: *Annual Maintenance Contract* vs. *Army Medical Corps*
- `CSR`: *Corporate Social Responsibility* vs. *Coastal Surveillance Radar*
- `DAD`: *Defence Accounts Department* vs. *Directorate of Aerospace Design*
- `DPR`: *Detailed Project Report* vs. *Directorate of Public Relations*
- `ESM`: *Electronic Support Measures* vs. *Ex-Servicemen*
- `FET`: *Field Evaluation Trials* vs. *Female Engagement Teams*
- `GCS`: *Green Channel Scheme* vs. *Ground Control Station*
- `LC`: *Letter of Credit* vs. *Line of Control*
- `NDA`: *Non-Disclosure Agreement* vs. *National Defence Academy*

---

## 3. Files in This Directory

- `acronym_expansion_test_100.json` — Primary structured JSON array (`100` objects).
- `acronym_expansion_test_100.csv` — Matching UTF-8 CSV table (`100` data rows + header; `acceptable_answers` serialized with ` | ` separator).
- `README.md` — Dataset documentation and evaluation guide.

---

## 4. Field Schema

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique test case identifier (`ACR001` through `ACR100`). |
| `acronym` | string | Target acronym appearing inside `context`. |
| `context` | string | Original, concise context sentence (does not contain the full expansion verbatim). |
| `expected_expansion` | string | Canonical source-verified expansion. |
| `acceptable_answers` | list[string] *(JSON)* / pipe-delimited string *(CSV)* | Canonical `expected_expansion` plus strictly equivalent official spelling/punctuation variants verified in the corpus (e.g., `&` vs. `and`, British/American spelling). |
| `category` | string | Either `unambiguous` (80) or `ambiguous` (20). |
| `domain` | string | Defence functional area (e.g., Defence Acquisition Procedure, Indian Ministry of Defence, Defence R&D). |
| `source_title` | string | Official Government of India / MoD document title. |
| `source_url` | string | Public MoD/DDP/PIB URL (`PIB PRID 1813159` printed on raw PDF; MoD/DDP portal links flagged for optional live URL verification). |
| `source_page_or_section` | string | Exact `[PAGE N]` / chapter reference in the verified corpus. |
| `notes` | string | Context clues and disambiguation explanation (for `ambiguous` cases) or domain scope note. |

---

## 5. Sources & Usage / Licensing Considerations

All expansions and page citations were verified against three publicly available Government of India documents stored locally in `data/raw/` and `data/processed/`:
1. **Ministry of Defence — Defence Acquisition Procedure 2020 (Vol. I)** (`data/raw/DAP_2020.pdf` / `data/processed/DAP_2020_cleaned.txt`, 691 pages; portal reference: `https://www.ddpmod.gov.in/sites/default/files/DAP2020.pdf`).
2. **Ministry of Defence — Annual Report 2024–25** (`data/raw/MoD_Annual_Report_2024_25.pdf` / `data/processed/MoD_Annual_Report_2024_25_cleaned.txt`, 282 pages; portal reference: `https://mod.gov.in/annual-report`).
3. **Press Information Bureau (PIB) — New Procurement Policy 2022 Press Release (PRID 1813159)** (`data/raw/PIB_New_Procurement_Policy_2022.pdf`, 2 scanned pages OCR-verified; source URL printed on page 2: `https://www.pib.gov.in/PressReleasePage.aspx?PRID=1813159`).

**Usage & Safety Notes:**
- Only unclassified, publicly available documents are referenced. No operational deployment, targeting, personnel, or classified data is included.
- Licensing terms and direct live URLs in `data/source_register.csv` remain noted for manual governance sign-off where applicable.

---

## 6. How to Use for Evaluation

1. Load `data/datasets/acronym_expansion_test_100.json`.
2. For each record, pass `context` and `acronym` to the model/RAG pipeline under evaluation.
3. Normalize both predicted expansion and reference strings (`expected_expansion` and each item in `acceptable_answers`) via lowercase trimming and internal whitespace collapsing (`" ".join(s.lower().split())`).
4. Score:
   - **Correct prediction:** normalized prediction matches any normalized string in `acceptable_answers`.
   - **Missing / empty prediction:** empty string or refusal when context clearly disambiguates the term.
   - **Incorrect prediction:** non-empty prediction failing normalized exact match.
5. Report overall accuracy (`correct / 100`), unambiguous accuracy (`correct_unambig / 80`), and ambiguous accuracy (`correct_ambig / 20`) separately.

---

## 7. Validation & Limitations

- Run structural verification anytime with:
  ```bash
  python tests/evaluation/validate_acronym_dataset.py
  ```
- **Limitations:**
  - Exact-match string normalization does not award partial credit for paraphrased explanations or extra commentary unless post-processed.
  - Because `DAP 2020` and `MoD Annual Report 2024–25` are already indexed in `data/chroma_db`, context sentences were written as original non-verbatim prompts (`context` does not copy document paragraphs or reveal the answer) to prevent trivial string leakage, though underlying acronym definitions exist in the RAG index.
  - No model evaluation scores are claimed in this dataset package; evaluation must be executed separately.
