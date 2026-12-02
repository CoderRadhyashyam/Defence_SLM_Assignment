"""Tests for reorganized app.py chat execution order, intent routing, and PDF/RAG flows."""

from types import SimpleNamespace
import unittest

import streamlit as st

import app
from src.summarization import summarize_indexed_pdf


class TestReorganizedApp(unittest.TestCase):
    """Verify clean function separation, execution order, and RAG/summary routing."""

    def test_detect_summary_intent_examples(self) -> None:
        self.assertEqual(app.detect_summary_intent("Summarize this PDF in 2 lines."), "2 Lines")
        self.assertEqual(app.detect_summary_intent("Summarize this PDF in 5 lines."), "5 Lines")
        self.assertEqual(app.detect_summary_intent("Give me a detailed summary."), "Detailed")
        self.assertEqual(
            app.detect_summary_intent("Explain the important topics in this document."),
            "Detailed",
        )
        self.assertIsNone(
            app.detect_summary_intent("What does this PDF say about Defence Acquisition?")
        )
        self.assertIsNone(
            app.detect_summary_intent("What is the purpose of Acceptance of Necessity (AoN)?")
        )

    def test_extract_chat_submission_handles_none_str_and_object(self) -> None:
        self.assertEqual(app.extract_chat_submission(None), ("", []))
        self.assertEqual(app.extract_chat_submission("  hello  "), ("hello", []))
        fake_val = SimpleNamespace(text="  summarize  ", files=["file_obj"])
        self.assertEqual(app.extract_chat_submission(fake_val), ("summarize", ["file_obj"]))

    def test_no_pdf_rag_works_independently(self) -> None:
        chunks = app.retrieve_documents("What is Acceptance of Necessity (AoN)?")
        self.assertGreater(len(chunks), 0)
        for ch in chunks:
            self.assertIn("source", ch)
            self.assertIn("page", ch)
            self.assertIn("similarity", ch)
            self.assertIn("content", ch)

    def test_pdf_scoped_retrieval_and_summarization_alias(self) -> None:
        kb = app.get_knowledge_base_stats.__wrapped__()
        self.assertTrue(kb["connected"])
        target_hash = "988393e9426bf773b3d5d7a07af88fb562791649c04a439214defca0c6cd17d7"
        chunks = app.retrieve_from_pdf(
            "What is Acceptance of Necessity?",
            file_hash=target_hash,
        )
        self.assertGreater(len(chunks), 0)
        for ch in chunks:
            self.assertEqual(ch["source"], "DAP_2020.pdf.pdf")
            self.assertIsInstance(ch["page"], int)
            self.assertIn("similarity", ch)

        self.assertEqual(app.retrieve_from_pdf("question", "nonexistent_hash"), [])
        self.assertTrue(callable(summarize_indexed_pdf))

    def test_summary_without_attached_pdf_explains_requirement(self) -> None:
        answer, meta = app.generate_summary_reply(
            attached=None,
            summary_format="2 Lines",
            ollama_status={"connected": True, "model_ready": True},
        )
        self.assertIsNone(meta)
        self.assertIn("attach a PDF", answer)

    def test_process_chat_turn_appends_user_message_once(self) -> None:
        st.session_state.clear()
        app.init_session_state()

        app.process_chat_turn(
            prompt="Summarize this PDF in 2 lines.",
            attached_info=None,
            attachment_error=None,
            attached_filename=None,
            ollama_status={"connected": False, "model_ready": False},
        )
        user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
        assistant_msgs = [m for m in st.session_state.messages if m["role"] == "assistant"]
        self.assertEqual(len(user_msgs), 1)
        self.assertEqual(len(assistant_msgs), 1)
        self.assertIn("attach a PDF", assistant_msgs[0]["content"])

    def test_chat_history_preserves_and_restores_attached_pdf(self) -> None:
        st.session_state.clear()
        app.init_session_state()

        # Session 1 with an attached PDF
        sid_one = st.session_state.current_session_id
        pdf_one = {"filename": "DocOne.pdf", "file_hash": "hash_one", "size_label": "10.0 KB"}
        st.session_state.attached_pdf = pdf_one
        st.session_state.scope_to_attached_pdf = True
        st.session_state.messages = [{"role": "user", "content": "Hello DocOne"}]
        app.save_current_session()

        # Start Session 2 (new chat clears attached_pdf)
        app.start_new_chat()
        self.assertIsNone(st.session_state.attached_pdf)
        self.assertNotEqual(st.session_state.current_session_id, sid_one)

        # Restore Session 1 from chat_sessions
        sess = st.session_state.chat_sessions[sid_one]
        st.session_state.current_session_id = sid_one
        st.session_state.messages = list(sess["messages"])
        st.session_state.attached_pdf = sess.get("attached_pdf")
        st.session_state.scope_to_attached_pdf = sess.get("scope_to_attached_pdf", True)

        self.assertEqual(st.session_state.attached_pdf, pdf_one)
        self.assertTrue(st.session_state.scope_to_attached_pdf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
