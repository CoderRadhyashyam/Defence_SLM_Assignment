"""Unit and integration checks for src/summarization.py (read-only on data/chroma_db)."""

import io
import json
import re
import unittest
from unittest.mock import patch

import chromadb

from src.summarization import (
    FINAL_NUM_PREDICT_BY_FORMAT,
    NUM_CTX,
    OLLAMA_KEEP_ALIVE,
    OllamaConnectionError,
    call_ollama,
    fetch_pdf_chunks,
    list_uploaded_pdfs,
    summarize_indexed_pdf,
    summarize_pdf,
)


class TestSummarization(unittest.TestCase):
    """Verify ChromaDB chunk fetching, sorting, error handling, and Map-Reduce logic."""

    def test_read_only_real_chromadb_fetch_and_sort(self) -> None:
        pdfs = list_uploaded_pdfs()
        self.assertGreaterEqual(len(pdfs), 1)
        target = pdfs[0]

        chunks = fetch_pdf_chunks(target["file_hash"])
        self.assertEqual(len(chunks), target["chunk_count"])
        for i in range(len(chunks) - 1):
            self.assertLessEqual(
                (chunks[i]["page"], chunks[i]["chunk_id"]),
                (chunks[i + 1]["page"], chunks[i + 1]["chunk_id"]),
            )

    def test_error_handling_missing_chunks_and_bad_format(self) -> None:
        res_missing = summarize_pdf("nonexistent_hash_000", "5 Lines")
        self.assertEqual(res_missing["status"], "error")
        self.assertIn("No chunks found", res_missing["error"])

        pdfs = list_uploaded_pdfs()
        res_fmt = summarize_pdf(pdfs[0]["file_hash"], "10 Lines")
        self.assertEqual(res_fmt["status"], "error")
        self.assertIn("Unsupported summary format", res_fmt["error"])

    def test_ollama_connection_error(self) -> None:
        with self.assertRaises(OllamaConnectionError):
            call_ollama(
                "Test prompt",
                ollama_url="http://127.0.0.1:59999/api/generate",
                timeout=1,
            )

    def test_map_reduce_all_formats_and_page_ordering(self) -> None:
        ec = chromadb.EphemeralClient()
        ecol = ec.get_or_create_collection("test_sum")
        ecol.add(
            ids=["c3", "c1", "c2"],
            embeddings=[[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]],
            documents=[
                "Page 3 covers trials and testing.",
                "Page 1 defines Acceptance of Necessity (AoN).",
                "Page 2 covers Request for Proposal (RFP).",
            ],
            metadatas=[
                {"document": "TestDoc.pdf", "page": 3, "chunk_id": 2, "file_hash": "abc123"},
                {"document": "TestDoc.pdf", "page": 1, "chunk_id": 0, "file_hash": "abc123"},
                {"document": "TestDoc.pdf", "page": 2, "chunk_id": 1, "file_hash": "abc123"},
            ],
        )

        seen_prompts: list[str] = []

        def stub_llm(prompt: str) -> str:
            seen_prompts.append(prompt)
            if "CONCISE FACTUAL SUMMARY" in prompt:
                return "- AoN defined [Page 1].\n- RFP issued [Page 2].\n- Trials done [Page 3]."
            if "FORMAT REQUIREMENT (2 Lines)" in prompt:
                return "Line one covers AoN and RFP (Pages 1-2).\nLine two covers trials (Page 3)."
            if "FORMAT REQUIREMENT (5 Lines)" in prompt:
                return (
                    "1. AoN defined (Page 1).\n"
                    "2. RFP issued (Page 2).\n"
                    "3. Trials completed (Page 3).\n"
                    "4. Grounded in source text (Pages 1-3).\n"
                    "5. Summary concludes procurement flow (Page 3)."
                )
            return "## Detailed Summary\n- AoN [Page 1], RFP [Page 2], Trials [Page 3]."

        for fmt in ("2 Lines", "5 Lines", "Detailed"):
            seen_prompts.clear()
            res = summarize_pdf("abc123", summary_format=fmt, collection=ecol, llm_fn=stub_llm)
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["document"], "TestDoc.pdf")
            self.assertEqual(res["total_chunks"], 3)
            self.assertEqual(res["total_pages"], 3)
            self.assertGreaterEqual(len(res["intermediate_summaries"]), 1)
            # Confirm chunks were sorted Page 1 -> Page 2 -> Page 3 in map prompt.
            map_prompt = seen_prompts[0]
            self.assertLess(map_prompt.index("[Page 1]"), map_prompt.index("[Page 2]"))
            self.assertLess(map_prompt.index("[Page 2]"), map_prompt.index("[Page 3]"))

    def test_empty_chunks_handled_gracefully(self) -> None:
        ec = chromadb.EphemeralClient()
        ecol = ec.get_or_create_collection("test_empty")
        ecol.add(
            ids=["e1"],
            embeddings=[[0.1, 0.0]],
            documents=["   "],
            metadatas=[{"document": "Empty.pdf", "page": 1, "chunk_id": 0, "file_hash": "empty1"}],
        )
        res = summarize_pdf("empty1", summary_format="2 Lines", collection=ecol)
        self.assertEqual(res["status"], "error")
        self.assertIn("no non-empty text chunks", res["error"])

    def test_large_pdf_adaptive_segmentation_and_progress_callback(self) -> None:
        ec = chromadb.EphemeralClient()
        ecol = ec.get_or_create_collection("test_large_282")

        # Simulate a 282-page PDF (2 chunks per page = 564 chunks) across pages 1..282.
        ids, docs, metas, embs = [], [], [], []
        for page in range(1, 283):
            for c_idx in range(2):
                cid = (page - 1) * 2 + c_idx
                ids.append(f"lg_{cid}")
                docs.append(
                    f"Defence Policy Section {page} item {c_idx}: indigenous procurement "
                    f"DRDO acquisition budget milestone {page * 10 + c_idx}. " * 6
                )
                metas.append(
                    {
                        "document": "Large_282.pdf",
                        "page": page,
                        "chunk_id": cid,
                        "file_hash": "hash282",
                    }
                )
                embs.append([0.1, 0.0])

        ecol.add(ids=ids, embeddings=embs, documents=docs, metadatas=metas)

        for fmt, expected_segments in (("2 Lines", 8), ("5 Lines", 8), ("Detailed", 12)):
            prompts: list[str] = []
            progress_events: list[tuple[int, int, str]] = []

            def stub_llm(prompt: str) -> str:
                prompts.append(prompt)
                if "CONCISE FACTUAL SUMMARY" in prompt:
                    pages = re.findall(r"\[Page (\d+)\]", prompt)
                    first_p = pages[0] if pages else "1"
                    return f"- Key point from [Page {first_p}]."
                if fmt == "2 Lines":
                    return "Line 1 overview (Page 1).\nLine 2 conclusion (Page 282)."
                if fmt == "5 Lines":
                    return "\n".join(f"{i}. Point {i} (Page {i * 50})." for i in range(1, 6))
                return "## Detailed\n- Covers Pages 1 to 282."

            res = summarize_indexed_pdf(
                file_hash="hash282",
                summary_format=fmt,
                collection=ecol,
                llm_fn=stub_llm,
                progress_callback=lambda c, t, m: progress_events.append((c, t, m)),
            )
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["total_pages"], 282)
            self.assertEqual(len(res["intermediate_summaries"]), expected_segments)
            # expected_segments Map calls + 1 Reduce call
            self.assertEqual(len(prompts), expected_segments + 1)

            # Verify full document span represented (starts at Page 1, ends at Page 282).
            self.assertIn("Pages 1-", res["intermediate_summaries"][0])
            self.assertIn("-282]", res["intermediate_summaries"][-1])

            # Verify strict ascending [Page X] order inside every Map prompt.
            for map_prompt in prompts[:-1]:
                cited_pages = [int(p) for p in re.findall(r"\[Page (\d+)\]", map_prompt)]
                self.assertEqual(cited_pages, sorted(cited_pages))

            # Verify progress_callback reached completion cleanly.
            self.assertEqual(progress_events[0][0], 0)
            self.assertEqual(progress_events[-1][0], expected_segments + 1)
            self.assertEqual(progress_events[-1][1], expected_segments + 1)

    def test_ollama_mid_run_failure_does_not_return_incomplete_summary(self) -> None:
        ec = chromadb.EphemeralClient()
        ecol = ec.get_or_create_collection("test_fail_mid")
        ids, docs, metas, embs = [], [], [], []
        for page in range(1, 31):
            ids.append(f"f_{page}")
            docs.append(f"Page {page} procurement compliance clause details. " * 12)
            metas.append(
                {"document": "FailMid.pdf", "page": page, "chunk_id": page, "file_hash": "failmid"}
            )
            embs.append([0.1, 0.0])
        ecol.add(ids=ids, embeddings=embs, documents=docs, metadatas=metas)

        call_count = 0

        def flaky_llm(_prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 3:
                raise OllamaConnectionError("Local Ollama request timed out after 120s.")
            return "- Partial summary point [Page 1]."

        res = summarize_indexed_pdf(
            file_hash="failmid",
            summary_format="5 Lines",
            collection=ecol,
            llm_fn=flaky_llm,
        )
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["final_summary"], "")
        self.assertIn("timed out", res["error"])

    def test_call_ollama_payload_options_and_timeout_handling(self) -> None:
        captured: dict = {}

        class FakeResp:
            status = 200

            def read(self) -> bytes:
                return json.dumps({"response": "Concise answer."}).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=None):
            captured["timeout"] = timeout
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return FakeResp()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = call_ollama("Summarize", num_predict=140)

        self.assertEqual(out, "Concise answer.")
        self.assertEqual(captured["body"]["keep_alive"], OLLAMA_KEEP_ALIVE)
        self.assertEqual(captured["body"]["options"]["num_ctx"], NUM_CTX)
        self.assertEqual(captured["body"]["options"]["num_predict"], 140)

        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(OllamaConnectionError) as ctx:
                call_ollama("Summarize", timeout=15)
            self.assertIn("timed out after 15s", str(ctx.exception))

    def test_five_line_token_budget_and_truncation_detection(self) -> None:
        self.assertEqual(NUM_CTX, 2048)
        self.assertEqual(FINAL_NUM_PREDICT_BY_FORMAT["2 Lines"], 90)
        self.assertGreaterEqual(FINAL_NUM_PREDICT_BY_FORMAT["5 Lines"], 350)
        self.assertLessEqual(FINAL_NUM_PREDICT_BY_FORMAT["5 Lines"], 400)
        self.assertEqual(FINAL_NUM_PREDICT_BY_FORMAT["Detailed"], 450)

        class TruncatedResp:
            status = 200

            def read(self) -> bytes:
                return json.dumps(
                    {
                        "response": "1. First point.\n2. Second point.\n3. Third point.",
                        "done": True,
                        "done_reason": "length",
                    }
                ).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch("urllib.request.urlopen", return_value=TruncatedResp()):
            with self.assertRaises(OllamaConnectionError) as ctx:
                call_ollama("Summarize", num_predict=380, fail_on_truncate=True)
            self.assertIn("done_reason='length'", str(ctx.exception))

        # Verify incomplete 5-line text (e.g. cut off at point 4) is rejected cleanly.
        ec = chromadb.EphemeralClient()
        ecol = ec.get_or_create_collection("test_trunc_5lines")
        ecol.add(
            ids=["t1"],
            embeddings=[[0.1, 0.0]],
            documents=["MoD integrated autonomous navigation and procurement reforms."],
            metadatas=[{"document": "MoD.pdf", "page": 1, "chunk_id": 0, "file_hash": "trunc5"}],
        )

        def truncated_llm(prompt: str) -> str:
            if "CONCISE FACTUAL SUMMARY" in prompt:
                return "- Point [Page 1]."
            return (
                "1. Point one complete (Page 1).\n"
                "2. Point two complete (Page 2).\n"
                "3. Point three complete (Page 3).\n"
                "4. The MoD successfully integrated an autonomous navigation stack, including"
            )

        res = summarize_indexed_pdf(
            file_hash="trunc5",
            summary_format="5 Lines",
            collection=ecol,
            llm_fn=truncated_llm,
        )
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["final_summary"], "")
        self.assertIn("incomplete", res["error"].lower())

        def mid_sentence_point5_llm(prompt: str) -> str:
            if "CONCISE FACTUAL SUMMARY" in prompt:
                return "- Point [Page 1]."
            return (
                "1. Point one complete (Page 1).\n"
                "2. Point two complete (Page 2).\n"
                "3. Point three complete (Page 3).\n"
                "4. Point four complete (Page 4).\n"
                "5. The MoD also approved joint procurement initiatives, including"
            )

        res2 = summarize_indexed_pdf(
            file_hash="trunc5",
            summary_format="5 Lines",
            collection=ecol,
            llm_fn=mid_sentence_point5_llm,
        )
        self.assertEqual(res2["status"], "error")
        self.assertEqual(res2["final_summary"], "")
        self.assertIn("truncated", res2["error"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
