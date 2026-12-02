# Defence SLM Acronym Expansion Evaluation Report

- **Evaluated At:** 2026-12-02 21:00:43
- **Model:** `llama3.2:1b` via `http://localhost:11434/api/generate`
- **Retriever:** `ChromaDB` (`defence_documents`, `TOP_K=3`, `all-MiniLM-L6-v2`)
- **Dataset:** `data\datasets\acronym_expansion_test_100.json` (`100` cases: `80` unambiguous, `20` ambiguous)
- **Runtime Timing:** Total `1390.67s` | Mean `13.907s` | Min `4.532s` | Max `302.194s`

---

## 1. Exact-Match Accuracy Summary

| Metric Definition | Overall (100) | Unambiguous (80) | Ambiguous (20) | Correct / Incorrect / Failed |
|---|---:|---:|---:|---|
| **Strict Raw Full-Output Exact Match** | **0.0%** | 0.0% | 0.0% | 0 / 98 / 2 |
| **Direct Answer Line Exact Match** | **0.0%** | 0.0% | 0.0% | 0 / 98 / 2 |
| **Phrase Exact Match (Prefix Stripped)** | **0.0%** | 0.0% | 0.0% | 0 / 98 / 2 |
| *Diagnostic: Whole-Phrase Containment* | *59.0%* | *61.25%* | *50.0%* | *59 / 39 / 2* |

- **Responses where model explicitly stated information was missing:** `0` / `100`

---

## 2. Ambiguous Pair Breakdown (20 Cases)

| ID | Acronym | Expected Expansion | Extracted Direct Answer | Phrase Match | In Output | Retrieved Top Source |
|---|---|---|---|---|---|---|
| ACR081 | `AIP` | Air Independent Propulsion | Expanded Defence Acronym AIP: | FAIL | Yes | MoD_Annual_Report_2024_25.pdf p.250 |
| ACR082 | `AIP` | Annual Indigenisation Plan | Based on the provided context, the expanded defence acronym AIP stands | FAIL | No | DAP_2020_cleaned.txt p.10 |
| ACR083 | `AMC` | Annual Maintenance Contract | Expanded Defence Acronym: AMC | FAIL | No | DAP_2020_cleaned.txt p.151 |
| ACR084 | `AMC` | Army Medical Corps | The Armed Forces Medical Corps (AMC) is a branch of the Armed Forces M | FAIL | No | MoD_Annual_Report_2024_25_cleaned.txt p.45 |
| ACR085 | `CSR` | Corporate Social Responsibility | Expanded Defence Acronym CSR: Demonstrating Commitment to Surrounding  | FAIL | Yes | MoD_Annual_Report_2024_25.pdf p.119 |
| ACR086 | `CSR` | Coastal Surveillance Radar | Based on the provided context, the defence acronym CSR can be expanded | FAIL | Yes | MoD_Annual_Report_2024_25.pdf p.239 |
| ACR087 | `DAD` | Defence Accounts Department | Expanded Defence Acronym DAD | FAIL | No | MoD_Annual_Report_2024_25.pdf p.86 |
| ACR088 | `DAD` | Directorate of Aerospace Design | Based on the provided context, the Defence Acronym DAD can be expanded | FAIL | No | MoD_Annual_Report_2024_25.pdf p.199 |
| ACR089 | `DPR` | Detailed Project Report | Based on the provided Defence Acquisition Procedure (DAP) documents, I | FAIL | No | DAP_2020_cleaned.txt p.10 |
| ACR090 | `DPR` | Directorate of Public Relations | Expanded Defence Acronym DPR | FAIL | No | MoD_Annual_Report_2024_25.pdf p.70 |
| ACR091 | `ESM` | Electronic Support Measures | Expanded Defence Acronym ESM | FAIL | No | MoD_Annual_Report_2024_25_cleaned.txt p.239 |
| ACR092 | `ESM` | Ex-Servicemen | Based on the provided context, the Defence acronym ESM can be expanded | FAIL | Yes | MoD_Annual_Report_2024_25.pdf p.265 |
| ACR093 | `FET` | Field Evaluation Trials | Expanded Defence Acronym FET | FAIL | No | DAP_2020.pdf.pdf p.535 |
| ACR094 | `FET` | Female Engagement Teams | The FET acronym in the context of the United Nations peacekeeping miss | FAIL | Yes | MoD_Annual_Report_2024_25.pdf p.272 |
| ACR095 | `GCS` | Green Channel Scheme | Expanded Defence Acronym GCS | FAIL | No | MoD_Annual_Report_2024_25.pdf p.122 |
| ACR096 | `GCS` | Ground Control Station | The Defence Acronym GCS stands for Ground Control System. Based on the | FAIL | Yes | MoD_Annual_Report_2024_25.pdf p.235 |
| ACR097 | `LC` | Letter of Credit | Based on the provided context, the Defence Acronym LC stands for: | FAIL | Yes | DAP_2020_cleaned.txt p.438 |
| ACR098 | `LC` | Line of Control | The Line of Control (LC) is the border region between India and Pakist | FAIL | Yes | MoD_Annual_Report_2024_25.pdf p.133 |
| ACR099 | `NDA` | Non-Disclosure Agreement | Expanded Defence Acronym NDA | FAIL | Yes | DAP_2020_cleaned.txt p.16 |
| ACR100 | `NDA` | National Defence Academy |  | FAIL | Yes | MoD_Annual_Report_2024_25_cleaned.txt p.77 |

---

## 3. Sample Correct Predictions

- None passed strict phrase exact match.

---

## 4. Sample Failure Cases

- **ACR001 (`MoD`, unambiguous):** Expected `Ministry of Defence` | Extracted `The Defence Acquisition Procedure (DAP) 2020, as outlined in the provided context, is a framework for the acquisition of defence-related goods and services by the Indian Armed Forces. The MoD (Ministry of Defence) plays a crucial role in this process, overseeing and approving capital acquisition proposals across the Indian Armed Forces` | Retrieved: `DAP_2020_cleaned.txt (p.12, sim=0.6485) | DAP_2020.pdf.pdf (p.12, sim=0.6485) | DAP_2020.pdf.pdf (p.2, sim=0.6329)` | Output: `**1. Direct Answer** The Defence Acquisition Procedure (DAP) 2020, as outlined in the provided context, is a framework for the acquisition of defence-related goods and services by the Indian Armed Forces. The MoD (Minist`
- **ACR002 (`DoD`, unambiguous):** Expected `Department of Defence` | Extracted `` | Retrieved: `MoD_Annual_Report_2024_25.pdf (p.6, sim=0.4964) | MoD_Annual_Report_2024_25.pdf (p.125, sim=0.4933) | MoD_Annual_Report_2024_25_cleaned.txt (p.6, sim=0.4929)` | Output: `Generation error: timed out`
- **ACR003 (`DDP`, unambiguous):** Expected `Department of Defence Production` | Extracted `Based on the provided context, the Defence Document Research Assistant will expand the defence acronym DDP as follows:` | Retrieved: `MoD_Annual_Report_2024_25.pdf (p.126, sim=0.5991) | MoD_Annual_Report_2024_25_cleaned.txt (p.7, sim=0.5957) | MoD_Annual_Report_2024_25_cleaned.txt (p.126, sim=0.5951)` | Output: `Based on the provided context, the Defence Document Research Assistant will expand the defence acronym DDP as follows: D - Domestic Manufacturing D - Domestic Production P - Production D - Drives Therefore, the expanded `
- **ACR004 (`DMA`, unambiguous):** Expected `Department of Military Affairs` | Extracted `Expanded Defence Acronym DMA:` | Retrieved: `MoD_Annual_Report_2024_25.pdf (p.132, sim=0.6376) | MoD_Annual_Report_2024_25_cleaned.txt (p.131, sim=0.6308) | MoD_Annual_Report_2024_25.pdf (p.131, sim=0.6247)` | Output: `**Expanded Defence Acronym DMA:** The Defence Acronym DMA is created to foster jointness in training, staffing, and postings among the three Services, the Department of Military Affairs (DMA). The DMA is headed by the Ch`
- **ACR005 (`DESW`, unambiguous):** Expected `Department of Ex-Servicemen Welfare` | Extracted `` | Retrieved: `MoD_Annual_Report_2024_25_cleaned.txt (p.8, sim=0.6702) | MoD_Annual_Report_2024_25.pdf (p.8, sim=0.6543) | MoD_Annual_Report_2024_25_cleaned.txt (p.261, sim=0.5311)` | Output: `**Important Points** The Defence Acquisition Research and Development Organisation (DARDO) is headed by a Secretary and deals with all defence-related matters, including procurement, research, and development. The Depart`
- **ACR006 (`DDR&D`, unambiguous):** Expected `Department of Defence Research and Development` | Extracted `` | Retrieved: `MoD_Annual_Report_2024_25_cleaned.txt (p.7, sim=0.6179) | MoD_Annual_Report_2024_25.pdf (p.7, sim=0.5985) | MoD_Annual_Report_2024_25.pdf (p.227, sim=0.5414)` | Output: `**Important Points** 1. The Defence Research and Development (DDR&D) department is headed by a Secretary, who is also the Chairman of DRDO. 2. DDR&D is responsible for directing strategic research in defence laboratories`
- **ACR007 (`SHQ`, unambiguous):** Expected `Service Headquarters` | Extracted `Based on the provided Defence documents, the expanded defence acronym SHQ can be defined as follows:` | Retrieved: `DAP_2020_cleaned.txt (p.34, sim=0.6218) | DAP_2020.pdf.pdf (p.34, sim=0.6218) | DAP_2020_cleaned.txt (p.520, sim=0.5945)` | Output: `Based on the provided Defence documents, the expanded defence acronym SHQ can be defined as follows: S - Subscribing to renowned defence equipment databases/specialist tools/consulting services available in the market to`
- **ACR008 (`CDS`, unambiguous):** Expected `Chief of Defence Staff` | Extracted `Expanded Defence Acronym CDS` | Retrieved: `MoD_Annual_Report_2024_25.pdf (p.131, sim=0.6208) | MoD_Annual_Report_2024_25.pdf (p.219, sim=0.6007) | MoD_Annual_Report_2024_25_cleaned.txt (p.131, sim=0.59)` | Output: `**Expanded Defence Acronym CDS** Based on the provided context, the Defence Acronym CDS can be expanded as follows: C - Chief of Defence Staff (CDS): The head of the Department of Military Affairs (DMA) and the permanent`
- **ACR009 (`COAS`, unambiguous):** Expected `Chief of the Army Staff` | Extracted `The Chief of Army Staff (COAS) during an operational readiness review in Manipur interacted with infantry formations and inspected border security arrangements` | Retrieved: `MoD_Annual_Report_2024_25.pdf (p.134, sim=0.6422) | MoD_Annual_Report_2024_25_cleaned.txt (p.134, sim=0.6312) | MoD_Annual_Report_2024_25.pdf (p.133, sim=0.5839)` | Output: `Based on the provided context, the COAS (Chief of Army Staff) during an operational readiness review in Manipur interacted with infantry formations and inspected border security arrangements. 1. Direct Answer: The Chief `
- **ACR010 (`CNS`, unambiguous):** Expected `Chief of the Naval Staff` | Extracted `The Chief of the Navy Staff (CNS) is responsible for strengthening maritime cooperation in the Bay of Bengal. To achieve this, the CNS conducted an official naval visit to Bangladesh in June 2024` | Retrieved: `MoD_Annual_Report_2024_25_cleaned.txt (p.92, sim=0.5584) | MoD_Annual_Report_2024_25.pdf (p.92, sim=0.5566) | MoD_Annual_Report_2024_25.pdf (p.94, sim=0.4889)` | Output: `**Important Points** 1. The Chief of the Navy Staff (CNS) is the highest-ranking military officer in the Indian Navy. 2. The CNS is responsible for the overall direction and control of the Indian Navy. 3. The CNS plays a`

---

## 5. Observed Architectural Limitations

1. **Fixed 4-Section RAG Prompt (`src/generation.py`):** `generate_answer()` enforces a structured Q&A template (`1. Direct Answer`, `2. Detailed Explanation`, `3. Important Points`, `4. Sources`), causing raw full-output exact match to drop near 0% and encouraging conversational framing (`"<ACR> stands for ..."`).
2. **Duplicate Source Copies in `data/chroma_db`:** Both cleaned `.txt` files (`DAP_2020_cleaned.txt`, `MoD_Annual_Report_2024_25_cleaned.txt`) and uploaded `.pdf.pdf` copies share `defence_documents`. With `TOP_K = 3`, identical pages frequently occupy 2 of 3 retrieval slots, squeezing out diverse definition chunks.
3. **No Dedicated Acronym Disambiguation / Abbreviation Index:** Retrieval embeds the user's context sentence cleanly, but if the exact definition sentence is not retrieved in the Top-3 chunks, `llama3.2:1b` (`Q8_0`) cannot fall back to a structured acronym table and either refuses per grounding rules or echoes the acronym/guessed term.
