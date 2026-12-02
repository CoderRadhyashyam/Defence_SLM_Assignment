"""Indian Defence AI Command Centre frontend for the Offline Defence Document Assistant."""

import base64
from datetime import datetime
import html
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request
import uuid

# Enable offline Hugging Face mode when the local embedding cache already exists
# so startup does not stall waiting on network retries.
_HF_CACHE = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
)
if _HF_CACHE.exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import streamlit as st

st.set_page_config(
    page_title="Offline Defence Document Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

import src.generation as rag_backend
from src.extraction.pdf_ingest import ingest_pdf_bytes
from src.generation import generate_answer, retrieve_documents
from src.summarization import summarize_indexed_pdf

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

SUGGESTED_QUESTIONS = [
    "What is the purpose of Acceptance of Necessity (AoN) in DAP 2020?",
    "What does Buy (Indian-IDDM) mean under Defence Acquisition Procedure 2020?",
    "What are the major functions of DRDO mentioned in the MoD Annual Report 2024-25?",
    "What is the role of Quality Assurance (QA) agencies during procurement in DAP 2020?",
]

# Inline crisp SVGs (100% offline, zero external dependencies)
ICON_CHECK_GREEN = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10" fill="#2A5B37" stroke="#62B35B" stroke-width="1.5"/>'
    '<path d="M7.5 12.2L10.6 15.2L16.5 9.2" stroke="#EAF7E8" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)
ICON_WARN_GOLD = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10" fill="#4D3D1A" stroke="#D6B56D" stroke-width="1.5"/>'
    '<path d="M12 7.5V13" stroke="#F8E7BA" stroke-width="2" stroke-linecap="round"/>'
    '<circle cx="12" cy="16.2" r="1.1" fill="#F8E7BA"/>'
    "</svg>"
)
ICON_ERR_RED = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10" fill="#4E1F24" stroke="#C95858" stroke-width="1.5"/>'
    '<path d="M9 9L15 15M15 9L9 15" stroke="#FAD4D4" stroke-width="2" stroke-linecap="round"/>'
    "</svg>"
)
ICON_INFO_BLUE = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10" fill="#1C4670" stroke="#63A4E8" stroke-width="1.5"/>'
    '<path d="M12 11V16" stroke="#E4F1FF" stroke-width="2" stroke-linecap="round"/>'
    '<circle cx="12" cy="7.8" r="1.1" fill="#E4F1FF"/>'
    "</svg>"
)
ICON_PULSE = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M3 12H7L10 5L14 19L17 12H21" stroke="#76C26D" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)
ICON_KB = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M6 3H14L19 8V20C19 20.6 18.6 21 18 21H6C5.4 21 5 20.6 5 20V4C5 3.4 5.4 3 6 3Z" fill="#527A45" fill-opacity="0.35" stroke="#85C779" stroke-width="1.6"/>'
    '<path d="M8.5 11.5H15.5M8.5 15H15.5M8.5 18H13" stroke="#D9F0D5" stroke-width="1.5" stroke-linecap="round"/>'
    "</svg>"
)
ICON_LLM = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<rect x="5" y="5" width="14" height="14" rx="3" fill="#527A45" fill-opacity="0.3" stroke="#85C779" stroke-width="1.6"/>'
    '<circle cx="9.5" cy="10" r="1.4" fill="#D9F0D5"/>'
    '<circle cx="14.5" cy="10" r="1.4" fill="#D9F0D5"/>'
    '<path d="M9 14.5C10 15.5 14 15.5 15 14.5" stroke="#D6B56D" stroke-width="1.6" stroke-linecap="round"/>'
    '<path d="M12 2V5M12 19V22M2 12H5M19 12H22" stroke="#85C779" stroke-width="1.5" stroke-linecap="round"/>'
    "</svg>"
)
ICON_RAG = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M12 2.5L20 5.8V11.8C20 16.8 16.5 20.6 12 22C7.5 20.6 4 16.8 4 11.8V5.8L12 2.5Z" fill="#527A45" fill-opacity="0.35" stroke="#85C779" stroke-width="1.6"/>'
    '<path d="M8.8 12.2L11 14.4L15.4 9.8" stroke="#E8F6E6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)
ICON_DOC = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M6 3H14L19 8V20C19 20.6 18.6 21 18 21H6C5.4 21 5 20.6 5 20V4C5 3.4 5.4 3 6 3Z" fill="#2A4D73" stroke="#8EBCE8" stroke-width="1.6"/>'
    '<path d="M8.5 12H15.5M8.5 15.5H13.5" stroke="#DCEAF7" stroke-width="1.5" stroke-linecap="round"/>'
    "</svg>"
)
ICON_USER = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<circle cx="12" cy="8.5" r="3.5" fill="#E3E6FF"/>'
    '<path d="M5.5 19.5C6.5 16 9 14.5 12 14.5C15 14.5 17.5 16 18.5 19.5" stroke="#E3E6FF" stroke-width="2" stroke-linecap="round"/>'
    "</svg>"
)
ICON_BOT = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<rect x="4" y="6" width="16" height="13" rx="3" fill="#1C4670" stroke="#87C97B" stroke-width="1.7"/>'
    '<circle cx="9.2" cy="11.5" r="1.3" fill="#E7F6E5"/>'
    '<circle cx="14.8" cy="11.5" r="1.3" fill="#E7F6E5"/>'
    '<path d="M9.5 15.2H14.5" stroke="#D6B56D" stroke-width="1.7" stroke-linecap="round"/>'
    '<path d="M12 3V6" stroke="#87C97B" stroke-width="1.7" stroke-linecap="round"/>'
    "</svg>"
)
ICON_SHIELD_FALLBACK = (
    '<svg width="42" height="46" viewBox="0 0 38 42" fill="none" aria-hidden="true">'
    '<path d="M19 2L34 8V20.5C34 29.8 27.6 37.3 19 40C10.4 37.3 4 29.8 4 20.5V8L19 2Z" fill="#10273F" stroke="#D6B56D" stroke-width="2.2"/>'
    '<path d="M14.5 21L17.6 24.1L24 17.5" stroke="#D6B56D" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


@st.cache_data(show_spinner=False)
def load_asset_data_uri(filename: str, mime_type: str) -> str:
    """Read a local image asset as a base64 data URI for reliable offline rendering."""
    path = ASSETS_DIR / filename
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def inject_defence_theme() -> None:
    """Load local CSS from assets/styles.css and inject local base64 background imagery."""
    css_path = ASSETS_DIR / "styles.css"
    css_text = css_path.read_text(encoding="utf-8") if css_path.is_file() else ""

    header_bg = load_asset_data_uri("header_ops_bg.jpg", "image/jpeg")
    welcome_bg = load_asset_data_uri("welcome_banner_bg.jpg", "image/jpeg")
    sidebar_bg = load_asset_data_uri("sidebar_silhouette.jpg", "image/jpeg")

    css_text = (
        css_text.replace("{{HEADER_BG}}", header_bg)
        .replace("{{WELCOME_BG}}", welcome_bg)
        .replace("{{SIDEBAR_BG}}", sidebar_bg)
    )
    st.markdown(f"<style>\n{css_text}\n</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize chat session state structures safely."""
    defaults: dict[str, Any] = {
        "current_session_id": str(uuid.uuid4())[:8],
        "messages": [],
        "active_sources": [],
        "active_query": "",
        "chat_sessions": {},
        "pending_prompt": None,
        "expand_sources_default": False,
        "show_sim_bars": True,
        "attached_pdf": None,
        "scope_to_attached_pdf": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def current_time_label() -> str:
    """Return a clean 12-hour timestamp string such as 8:54 PM."""
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def save_current_session() -> None:
    """Store the active conversation in session chat history when non-empty."""
    if not st.session_state.messages:
        return
    first_user_msg = next(
        (m["content"] for m in st.session_state.messages if m["role"] == "user"),
        "Defence Query",
    )
    title = first_user_msg[:40] + ("..." if len(first_user_msg) > 40 else "")
    st.session_state.chat_sessions[st.session_state.current_session_id] = {
        "title": title,
        "updated_at": current_time_label(),
        "messages": list(st.session_state.messages),
        "sources": list(st.session_state.active_sources),
        "query": st.session_state.active_query,
        "attached_pdf": st.session_state.attached_pdf,
        "scope_to_attached_pdf": st.session_state.scope_to_attached_pdf,
    }


def start_new_chat() -> None:
    """Save the current session if needed and open a clean new chat."""
    save_current_session()
    st.session_state.current_session_id = str(uuid.uuid4())[:8]
    st.session_state.messages = []
    st.session_state.active_sources = []
    st.session_state.active_query = ""
    st.session_state.pending_prompt = None
    st.session_state.attached_pdf = None
    st.session_state.scope_to_attached_pdf = True


def clear_active_chat() -> None:
    """Clear the active conversation, attached PDF, retrieved sources, and history entry."""
    sid = st.session_state.current_session_id
    st.session_state.chat_sessions.pop(sid, None)
    st.session_state.messages = []
    st.session_state.active_sources = []
    st.session_state.active_query = ""
    st.session_state.pending_prompt = None
    st.session_state.attached_pdf = None
    st.session_state.scope_to_attached_pdf = True


@st.cache_data(show_spinner=False)
def get_knowledge_base_stats() -> dict:
    """Query genuine document counts and vector totals directly from ChromaDB."""
    try:
        total_vectors = rag_backend.collection.count()
        meta_result = rag_backend.collection.get(include=["metadatas"])
        doc_counts: dict[str, int] = {}
        for meta in meta_result.get("metadatas") or []:
            doc_name = str((meta or {}).get("document", "Unknown"))
            doc_counts[doc_name] = doc_counts.get(doc_name, 0) + 1
        return {
            "connected": True,
            "collection_name": rag_backend.COLLECTION_NAME,
            "total_vectors": total_vectors,
            "doc_counts": dict(sorted(doc_counts.items())),
            "error": None,
        }
    except Exception as exc:
        return {
            "connected": False,
            "collection_name": getattr(rag_backend, "COLLECTION_NAME", "Unknown"),
            "total_vectors": 0,
            "doc_counts": {},
            "error": str(exc),
        }


def check_ollama_status() -> dict:
    """Check local Ollama reachability and whether Llama 3.2 1B is available."""
    base_url = rag_backend.OLLAMA_URL.rsplit("/api/", 1)[0]
    tags_url = f"{base_url}/api/tags"
    target_model = rag_backend.MODEL_NAME

    try:
        req = urllib.request.Request(tags_url, method="GET")
        with urllib.request.urlopen(req, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = [item.get("name", "") for item in payload.get("models", [])]
        model_ready = any(
            name == target_model or name.startswith(target_model) for name in models
        )
        return {
            "connected": True,
            "model_ready": model_ready,
            "models": models,
            "error": None,
        }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {
            "connected": False,
            "model_ready": False,
            "models": [],
            "error": str(exc),
        }


def render_header(ollama_status: dict) -> None:
    """Render the command-centre header with emblem, title, and Local AI Ready pill."""
    emblem_uri = load_asset_data_uri("emblem_gold.png", "image/png")
    emblem_html = (
        f'<img class="cmd-emblem-img" src="{emblem_uri}" alt="Indian National Emblem">'
        if emblem_uri
        else ICON_SHIELD_FALLBACK
    )
    model_name = html.escape(rag_backend.MODEL_NAME)

    if ollama_status["connected"] and ollama_status["model_ready"]:
        pill_html = (
            f'<div class="ai-status-pill ok">{ICON_CHECK_GREEN}'
            f'<div><div class="ai-status-title">Local AI Ready</div>'
            f'<div class="ai-status-sub">Llama 3.2 1B ({model_name}) &bull; Ollama</div></div></div>'
        )
    elif ollama_status["connected"]:
        pill_html = (
            f'<div class="ai-status-pill warn">{ICON_WARN_GOLD}'
            f'<div><div class="ai-status-title">Ollama Running</div>'
            f'<div class="ai-status-sub">{model_name} not pulled</div></div></div>'
        )
    else:
        pill_html = (
            f'<div class="ai-status-pill err">{ICON_ERR_RED}'
            '<div><div class="ai-status-title">Local AI Offline</div>'
            '<div class="ai-status-sub">Ollama not detected on :11434</div></div></div>'
        )

    header_html = (
        '<div class="cmd-header">'
        '<div class="cmd-left-cluster">'
        '<div class="cmd-emblem-wrap">'
        f"{emblem_html}"
        '<div>'
        '<div class="cmd-brand-title">DEFENCE SLM</div>'
        '<div class="cmd-brand-sub">Ministry of Defence, Government of India</div>'
        "</div></div>"
        '<div class="cmd-divider"></div>'
        '<div>'
        '<h1 class="cmd-title">OFFLINE DEFENCE DOCUMENT ASSISTANT</h1>'
        '<p class="cmd-subtitle">Grounded Q&amp;A over Indian Defence Procurement &amp; Policy Documents</p>'
        "</div></div>"
        f"{pill_html}"
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_sidebar(ollama_status: dict, kb_stats: dict) -> None:
    """Render Left Sidebar navigation, Knowledge Base, Settings, System Status, and Offline indicator."""
    with st.sidebar:
        st.markdown(
            '<div class="sb-nav-active"><span>New Chat Workspace</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("+ New Chat", key="btn_new_chat", width="stretch"):
            start_new_chat()
            st.rerun()

        with st.expander("Chat History", expanded=bool(st.session_state.chat_sessions)):
            if not st.session_state.chat_sessions:
                st.caption("No saved conversations in this session yet.")
            else:
                for sid, sess in reversed(list(st.session_state.chat_sessions.items())):
                    is_current = sid == st.session_state.current_session_id
                    prefix = "Active: " if is_current else ""
                    label = f"{prefix}{sess['title']} ({sess['updated_at']})"
                    if st.button(label, key=f"hist_{sid}", width="stretch"):
                        save_current_session()
                        st.session_state.current_session_id = sid
                        st.session_state.messages = list(sess["messages"])
                        st.session_state.active_sources = list(sess["sources"])
                        st.session_state.active_query = sess["query"]
                        st.session_state.attached_pdf = sess.get("attached_pdf")
                        st.session_state.scope_to_attached_pdf = sess.get(
                            "scope_to_attached_pdf", True
                        )
                        st.rerun()

        with st.expander("Knowledge Base", expanded=False):
            if kb_stats["connected"] and kb_stats["doc_counts"]:
                for doc_name, count in kb_stats["doc_counts"].items():
                    safe_doc = html.escape(doc_name)
                    st.markdown(f"- **{safe_doc}** (`{count:,}` chunks)")
            elif kb_stats["connected"]:
                st.caption("ChromaDB connected, 0 documents indexed.")
            else:
                st.error(f"ChromaDB unavailable: {kb_stats['error']}")

        with st.expander("Settings", expanded=False):
            st.session_state.expand_sources_default = st.checkbox(
                "Expand retrieved text by default",
                value=st.session_state.expand_sources_default,
            )
            st.session_state.show_sim_bars = st.checkbox(
                "Show similarity progress bars",
                value=st.session_state.show_sim_bars,
            )
            st.caption(f"Local Model: `{rag_backend.MODEL_NAME}`")
            st.caption(f"Top-K Retrieval: `{rag_backend.TOP_K}`")

        st.markdown(
            f'<div class="sb-section-header">{ICON_PULSE}<span>System Status</span></div>',
            unsafe_allow_html=True,
        )

        safe_model = html.escape(rag_backend.MODEL_NAME)
        if ollama_status["connected"] and ollama_status["model_ready"]:
            ollama_card = (
                f'<div class="sb-status-card">{ICON_CHECK_GREEN}'
                f'<div><div class="sb-status-title">Ollama Service Connected</div>'
                f'<div class="sb-status-sub">({safe_model})</div></div></div>'
            )
        elif ollama_status["connected"]:
            ollama_card = (
                f'<div class="sb-status-card warn">{ICON_WARN_GOLD}'
                f'<div><div class="sb-status-title">Ollama Connected</div>'
                f'<div class="sb-status-sub">({safe_model} missing)</div></div></div>'
            )
        else:
            ollama_card = (
                f'<div class="sb-status-card err">{ICON_ERR_RED}'
                '<div><div class="sb-status-title">Ollama Service Disconnected</div>'
                '<div class="sb-status-sub">(Start: ollama serve)</div></div></div>'
            )
        st.markdown(ollama_card, unsafe_allow_html=True)

        if kb_stats["connected"]:
            chroma_card = (
                f'<div class="sb-status-card">{ICON_CHECK_GREEN}'
                f'<div><div class="sb-status-title">ChromaDB Ready</div>'
                f'<div class="sb-status-sub">({kb_stats["total_vectors"]:,} chunks)</div></div></div>'
            )
        else:
            chroma_card = (
                f'<div class="sb-status-card err">{ICON_ERR_RED}'
                '<div><div class="sb-status-title">ChromaDB Unavailable</div>'
                '<div class="sb-status-sub">(Check data/chroma_db)</div></div></div>'
            )
        st.markdown(chroma_card, unsafe_allow_html=True)

        embed_loaded = getattr(rag_backend, "embedding_model", None) is not None
        if embed_loaded:
            embed_card = (
                f'<div class="sb-status-card">{ICON_CHECK_GREEN}'
                '<div><div class="sb-status-title">Embeddings Ready</div>'
                '<div class="sb-status-sub">(MiniLM-L6-v2)</div></div></div>'
            )
        else:
            embed_card = (
                f'<div class="sb-status-card err">{ICON_ERR_RED}'
                '<div><div class="sb-status-title">Embeddings Not Loaded</div>'
                '<div class="sb-status-sub">(MiniLM-L6-v2)</div></div></div>'
            )
        st.markdown(embed_card, unsafe_allow_html=True)

        offline_state = "100% Local &bull; Offline" if _HF_CACHE.exists() else "Local Runtime Ready"
        st.markdown(
            f'<div class="sb-offline-badge">{ICON_INFO_BLUE}'
            f'<div><div class="sb-offline-title">{offline_state}</div>'
            '<div class="sb-offline-sub">No Internet Required</div></div></div>',
            unsafe_allow_html=True,
        )


def render_welcome_banner(kb_stats: dict) -> None:
    """Render the welcome banner with local flag/helicopter artwork and 3 feature cards."""
    if kb_stats["connected"]:
        kb_sub = f"{len(kb_stats['doc_counts'])} Docs &bull; {kb_stats['total_vectors']:,} Chunks"
    else:
        kb_sub = "Indexed Defence Documents"

    welcome_html = (
        '<div class="welcome-hero">'
        '<div class="welcome-hero-head">'
        '<h2 class="welcome-hero-title">Welcome to Defence AI Assistant</h2>'
        '<p class="welcome-hero-sub">Ask questions about DAP 2020, MoD reports and other defence documents.</p>'
        "</div>"
        '<div class="feature-grid">'
        f'<div class="feature-card">{ICON_KB}'
        f'<div><div class="feature-card-title">Document Knowledge Base</div>'
        f'<div class="feature-card-sub">{kb_sub}</div></div></div>'
        f'<div class="feature-card">{ICON_LLM}'
        '<div><div class="feature-card-title">Local Language Model</div>'
        '<div class="feature-card-sub">Llama 3.2 1B via Ollama</div></div></div>'
        f'<div class="feature-card">{ICON_RAG}'
        '<div><div class="feature-card-title">Retrieval Augmentation</div>'
        '<div class="feature-card-sub">ChromaDB + Embeddings</div></div></div>'
        "</div></div>"
    )
    st.markdown(welcome_html, unsafe_allow_html=True)


def render_suggested_questions() -> None:
    """Render clickable suggested defence questions for quick testing and new users."""
    st.markdown('<div class="suggested-label">Suggested Defence Questions</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    for idx, question in enumerate(SUGGESTED_QUESTIONS):
        target_col = col_a if idx % 2 == 0 else col_b
        with target_col:
            if st.button(question, key=f"suggest_{idx}", width="stretch"):
                st.session_state.pending_prompt = question
                st.rerun()


def render_inline_sources_summary(sources: list[dict]) -> None:
    """Render the compact Retrieved Document Sources summary inside the AI chat card."""
    if not sources:
        return

    rows_html = []
    for idx, chunk in enumerate(sources, start=1):
        source_name = html.escape(str(chunk.get("source", "Unknown document")))
        page_num = html.escape(str(chunk.get("page", "N/A")))
        try:
            similarity = float(chunk.get("similarity", 0.0))
        except (TypeError, ValueError):
            similarity = 0.0
        raw_text = " ".join(str(chunk.get("content", "")).split())
        snippet = html.escape(raw_text[:115] + ("..." if len(raw_text) > 115 else ""))
        rows_html.append(
            '<div class="inline-source-row">'
            f'<div><div class="inline-source-title">{idx}. {source_name}</div>'
            f'<div class="inline-source-meta">Page: {page_num} &bull; Similarity: {similarity:.4f}</div></div>'
            f'<div class="inline-source-snippet">&ldquo;{snippet}&rdquo;</div>'
            "</div>"
        )

    box_html = (
        '<div class="inline-sources-box">'
        f'<div class="inline-sources-head">{ICON_DOC}<span>Retrieved Document Sources ({len(sources)})</span></div>'
        + "".join(rows_html)
        + "</div>"
    )
    st.markdown(box_html, unsafe_allow_html=True)


def render_chat_message(msg: dict) -> None:
    """Render a user or assistant message bubble with timestamp and optional attachment/sources."""
    role = msg.get("role", "user")
    content = str(msg.get("content", ""))
    timestamp = html.escape(str(msg.get("timestamp", "")))

    if role == "user":
        attachment_name = msg.get("attachment_name")
        attach_html = (
            f'<div class="user-attachment-tag">&#128206; {html.escape(str(attachment_name))}</div><br>'
            if attachment_name
            else ""
        )
        safe_content = html.escape(content).replace("\n", "<br>")
        time_tag = f"{timestamp} &#10003;" if timestamp else "&#10003;"
        user_html = (
            '<div class="chat-row">'
            f'<div class="chat-avatar avatar-user">{ICON_USER}</div>'
            '<div class="user-bubble">'
            f'<div class="user-bubble-text">{attach_html}{safe_content}</div>'
            f'<div class="msg-timestamp">{time_tag}</div>'
            "</div></div>"
        )
        st.markdown(user_html, unsafe_allow_html=True)
    else:
        with st.chat_message("assistant"):
            header_html = (
                '<div class="ai-bubble-header">'
                f'<span class="ai-bubble-badge">{ICON_BOT}<span>DEFENCE SLM RESPONSE</span></span>'
                f'<span class="ai-bubble-time">{timestamp}</span>'
                "</div>"
            )
            st.markdown(header_html, unsafe_allow_html=True)
            st.markdown(content)
            summary_meta = msg.get("summary_meta")
            if summary_meta:
                st.markdown(
                    f'<div class="summary-meta-pill">{html.escape(str(summary_meta))}</div>',
                    unsafe_allow_html=True,
                )
            render_inline_sources_summary(msg.get("sources") or [])


def render_right_sidebar(sources: list[dict], active_query: str) -> None:
    """Render the Right Retrieved Sources Panel and Quick Actions."""
    count_label = (
        f"{len(sources)} source(s) matched (Top-{rag_backend.TOP_K})"
        if sources
        else "Awaiting query"
    )
    st.markdown(
        '<div class="right-panel-box">'
        '<h3 class="right-panel-title">Retrieved Sources</h3>'
        f'<p class="right-panel-sub">{html.escape(count_label)}</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    if active_query:
        st.caption(f"Query: *{html.escape(active_query)}*")

    if not sources:
        st.markdown(
            '<div class="empty-sources">'
            "Submit a question or pick a suggested prompt to inspect retrieved document filenames, "
            "page numbers, similarity scores, and expandable text excerpts."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        for idx, chunk in enumerate(sources, start=1):
            source_name = html.escape(str(chunk.get("source", "Unknown document")))
            page_num = html.escape(str(chunk.get("page", "N/A")))
            try:
                similarity = float(chunk.get("similarity", 0.0))
            except (TypeError, ValueError):
                similarity = 0.0
            sim_pct = max(0, min(100, int(round(similarity * 100))))

            raw_text = str(chunk.get("content", ""))
            clean_preview = " ".join(raw_text.split())
            preview = html.escape(
                clean_preview[:130] + ("..." if len(clean_preview) > 130 else "")
            )
            full_text = html.escape(raw_text)

            bar_html = (
                f'<div class="sim-bar-track"><div class="sim-bar-fill" style="width: {sim_pct}%;"></div></div>'
                if st.session_state.show_sim_bars
                else ""
            )

            card_html = (
                '<div class="source-card">'
                f'<div class="source-filename">{ICON_DOC}<span>{source_name}</span></div>'
                '<div class="source-badges">'
                f'<span class="pill-page">Page: {page_num}</span>'
                f'<span class="pill-sim">Similarity: {similarity:.4f}</span>'
                "</div>"
                f"{bar_html}"
                f'<div class="source-preview">{preview}</div>'
                "</div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)

            with st.expander(
                f"View Excerpt #{idx} (Page {page_num})",
                expanded=st.session_state.expand_sources_default,
            ):
                st.markdown(f'<div class="source-excerpt">{full_text}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="right-panel-box" style="margin-top: 0.75rem;">'
        '<h3 class="right-panel-title">Quick Actions</h3>'
        '<p class="right-panel-sub">Live status &amp; workspace controls</p>'
        "</div>",
        unsafe_allow_html=True,
    )
    if st.button("Refresh Status", key="btn_quick_refresh", width="stretch"):
        get_knowledge_base_stats.clear()
        st.rerun()
    if st.button("Clear Chat", key="btn_quick_clear", width="stretch"):
        clear_active_chat()
        st.rerun()


def render_footer(ollama_status: dict, kb_stats: dict) -> None:
    """Render the command-centre footer with genuine system readiness status."""
    all_ready = (
        ollama_status["connected"]
        and ollama_status["model_ready"]
        and kb_stats["connected"]
    )
    if all_ready:
        status_cls = "footer-status"
        status_text = "Ready"
    elif kb_stats["connected"] and ollama_status["connected"]:
        status_cls = "footer-status"
        status_text = "Model Missing"
    else:
        status_cls = "footer-status err"
        status_text = "Ollama Offline" if kb_stats["connected"] else "Check System Status"

    footer_html = (
        '<div class="cmd-footer">'
        '<div class="footer-left">Indian Ministry of Defence &nbsp;|&nbsp; Defence SLM v1.0</div>'
        '<div class="footer-motto">Strength &bull; Self Reliance &bull; Security</div>'
        f'<div class="{status_cls}"><span class="footer-dot"></span><span>{status_text}</span></div>'
        "</div>"
    )
    st.markdown(footer_html, unsafe_allow_html=True)


def detect_summary_intent(prompt_text: str) -> str | None:
    """Detect whether a prompt requests a whole-document PDF summary.

    Returns "2 Lines", "5 Lines", or "Detailed" for whole-document summaries,
    or None for normal/topic-specific RAG questions.
    """
    text = " ".join(prompt_text.lower().split())

    topic_question_re = re.compile(
        r"\b(what does|what do|say about|mentions? about|according to|explain .+ in relation to|"
        r"how does|how is|who is|when was|where is|which section|list all .+ for)\b"
    )
    has_summary_keyword = bool(
        re.search(
            r"\b(summari[sz]e|summary|tl;?dr|overview|important topics|key topics|main topics)\b",
            text,
        )
    )
    if topic_question_re.search(text) and not has_summary_keyword:
        return None

    if re.search(r"\b(2|two)[\s-]*lines?\b", text):
        return "2 Lines"
    if re.search(r"\b(5|five)[\s-]*lines?\b", text):
        return "5 Lines"
    if re.search(
        r"\b(detailed summary|full summary|comprehensive summary|in detail|"
        r"important topics|key topics|main topics|entire document|whole document)\b",
        text,
    ):
        return "Detailed"
    if re.search(r"\b(summari[sz]e|summary|tl;?dr)\b", text):
        return "5 Lines"

    return None


def retrieve_from_pdf(question: str, file_hash: str) -> list[dict]:
    """Retrieve Top-K chunks filtered specifically to one attached PDF via file_hash."""
    if not question.strip() or not file_hash.strip():
        return []

    matching = rag_backend.collection.get(
        where={"file_hash": file_hash},
        include=[],
    )
    matching_count = len((matching or {}).get("ids") or [])
    if matching_count == 0:
        return []

    query_embedding = rag_backend.embedding_model.encode(
        [question],
        normalize_embeddings=True,
    )
    results = rag_backend.collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(rag_backend.TOP_K, matching_count),
        where={"file_hash": file_hash},
    )

    retrieved_chunks: list[dict] = []
    if not results.get("documents") or not results["documents"][0]:
        return retrieved_chunks

    for i in range(len(results["documents"][0])):
        content = results["documents"][0][i]
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        retrieved_chunks.append(
            {
                "content": content,
                "source": metadata["document"],
                "page": metadata["page"],
                "similarity": round(1 - distance, 4),
            }
        )
    return retrieved_chunks


def extract_chat_submission(chat_val: Any) -> tuple[str, list[Any]]:
    """Extract optional text prompt and optional uploaded PDF list from st.chat_input."""
    if chat_val is None:
        return "", []
    if isinstance(chat_val, str):
        return chat_val.strip(), []
    typed_text = (getattr(chat_val, "text", "") or "").strip()
    files = list(getattr(chat_val, "files", []) or [])
    return typed_text, files


def handle_pdf_attachment(uploaded_file: Any) -> tuple[dict | None, str | None]:
    """Ingest an attached PDF locally with ingest_pdf_bytes() and store metadata in session state."""
    pdf_bytes = uploaded_file.getvalue()
    res = ingest_pdf_bytes(
        filename=uploaded_file.name,
        pdf_bytes=pdf_bytes,
        embedding_model=rag_backend.embedding_model,
        collection=rag_backend.collection,
    )
    if res["status"] == "error":
        return None, res["message"]

    if res["status"] == "success":
        get_knowledge_base_stats.clear()

    attached_info = {
        "filename": res["filename"],
        "file_hash": res["file_hash"],
        "size_label": res["size_label"],
        "chunks_added": res["chunks_added"],
        "total_pages": res["total_pages"],
        "extracted_pages": res["extracted_pages"],
        "status": res["status"],
        "message": res["message"],
    }
    st.session_state.attached_pdf = attached_info
    st.session_state.scope_to_attached_pdf = True
    return attached_info, None


def render_attached_pdf_bar() -> None:
    """Show the currently attached PDF above the chat input with scope & detach controls."""
    attached = st.session_state.attached_pdf
    if not attached:
        return

    safe_name = html.escape(str(attached["filename"]))
    safe_size = html.escape(str(attached["size_label"]))
    st.markdown(
        '<div class="attached-pdf-bar">'
        f'<div class="attached-pdf-info">&#128206; Attached PDF: <strong>{safe_name}</strong>'
        f'<span class="attached-pdf-size">{safe_size}</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    col_scope, col_detach = st.columns([3.2, 1.0])
    with col_scope:
        st.session_state.scope_to_attached_pdf = st.checkbox(
            "Focus answers on attached PDF (uncheck to search all Knowledge Base documents)",
            value=st.session_state.scope_to_attached_pdf,
            key=f"chk_scope_attached_pdf_{st.session_state.current_session_id}",
        )
    with col_detach:
        if st.button("Detach PDF", key="btn_detach_pdf", width="stretch"):
            st.session_state.attached_pdf = None
            st.session_state.scope_to_attached_pdf = True
            save_current_session()
            st.rerun()


def generate_summary_reply(
    attached: dict | None,
    summary_format: str,
    ollama_status: dict,
) -> tuple[str, str | None]:
    """Run whole-document Map-Reduce summarization with live Streamlit progress."""
    if not attached:
        return (
            "No PDF is currently attached. Please attach a PDF using the **paperclip** icon "
            "(or drag and drop a PDF into the chat input) to generate a whole-document summary.",
            None,
        )

    if not ollama_status["connected"]:
        return (
            "Ollama is currently disconnected at `http://localhost:11434`. "
            "Start Ollama locally (`ollama serve`) to summarize the attached PDF.",
            None,
        )

    status_slot = st.empty()
    progress_bar = st.progress(
        0.0,
        text=f"Preparing '{attached['filename']}' ({summary_format})...",
    )

    def on_progress(completed: int, total: int, message: str) -> None:
        fraction = max(0.0, min(1.0, completed / max(total, 1)))
        pct = int(round(fraction * 100))
        progress_bar.progress(fraction, text=f"{message} — {pct}%")
        status_slot.caption(
            f"Summarizing **{attached['filename']}** ({summary_format}) • {message} ({pct}%)"
        )

    try:
        sum_res = summarize_indexed_pdf(
            file_hash=attached["file_hash"],
            summary_format=summary_format,
            collection=rag_backend.collection,
            progress_callback=on_progress,
        )
    finally:
        progress_bar.empty()
        status_slot.empty()

    if sum_res["status"] != "success":
        return f"Summarization failed: {sum_res['error']}", None

    summary_meta = (
        f"PDF Summary • {sum_res['summary_format']} • "
        f"{sum_res['document']} ({sum_res['total_pages']} pages, "
        f"{sum_res['total_chunks']} chunks)"
    )
    st.session_state.active_sources = []
    st.session_state.active_query = (
        f"{sum_res['summary_format']} summary of {sum_res['document']}"
    )
    return sum_res["final_summary"], summary_meta


def generate_rag_reply(
    clean_prompt: str,
    attached: dict | None,
    ollama_status: dict,
) -> tuple[str, list[dict]]:
    """Retrieve relevant chunks (scoped to attached PDF or full KB) and generate an answer."""
    use_attached_scope = bool(attached and st.session_state.scope_to_attached_pdf)

    if use_attached_scope:
        with st.spinner(f"Searching '{attached['filename']}' in ChromaDB..."):
            retrieved_chunks = retrieve_from_pdf(clean_prompt, attached["file_hash"])
    else:
        with st.spinner("Searching ChromaDB vector index..."):
            retrieved_chunks = retrieve_documents(clean_prompt)

    st.session_state.active_sources = retrieved_chunks
    st.session_state.active_query = clean_prompt

    if not retrieved_chunks:
        return "No relevant sections were found in the selected scope for your query.", []

    if not ollama_status["connected"]:
        return (
            "Ollama is currently disconnected at `http://localhost:11434`. "
            "Start Ollama locally (`ollama serve`) and try again. "
            "Retrieved ChromaDB sources are shown in the right-hand panel.",
            retrieved_chunks,
        )

    with st.spinner(f"Generating grounded answer via {rag_backend.MODEL_NAME}..."):
        answer = generate_answer(clean_prompt, retrieved_chunks)
    return answer, retrieved_chunks


def build_attachment_only_turn(attached_info: dict) -> tuple[dict, dict]:
    """Create chat messages when the user attaches a PDF without a text prompt."""
    status_note = (
        "already indexed in ChromaDB (reused without duplicating)"
        if attached_info["status"] == "duplicate"
        else (
            f"indexed locally ({attached_info['chunks_added']} chunk(s) across "
            f"{attached_info['extracted_pages']}/{attached_info['total_pages']} page(s))"
        )
    )
    user_msg = {
        "role": "user",
        "content": f"Attached PDF: {attached_info['filename']}",
        "attachment_name": attached_info["filename"],
        "timestamp": current_time_label(),
    }
    assistant_msg = {
        "role": "assistant",
        "content": (
            f"**{attached_info['filename']}** ({attached_info['size_label']}) is {status_note}.\n\n"
            "You can now ask questions about this PDF or request a summary—for example:\n"
            "- *Summarize this PDF in 2 lines.*\n"
            "- *Summarize this PDF in 5 lines.*\n"
            "- *Give me a detailed summary.*\n"
            "- *What does this PDF say about Defence Acquisition?*"
        ),
        "timestamp": current_time_label(),
        "sources": [],
        "summary_meta": None,
    }
    return user_msg, assistant_msg


def process_chat_turn(
    prompt: str,
    attached_info: dict | None,
    attachment_error: str | None,
    attached_filename: str | None,
    ollama_status: dict,
) -> None:
    """Execute steps D-E cleanly: record user message once, detect intent, and generate reply."""
    if not prompt:
        if attached_info:
            user_msg, assistant_msg = build_attachment_only_turn(attached_info)
            st.session_state.messages.extend([user_msg, assistant_msg])
            save_current_session()
        elif attachment_error and attached_filename:
            err_msg = {
                "role": "assistant",
                "content": f"Could not process **{attached_filename}**: {attachment_error}",
                "timestamp": current_time_label(),
                "sources": [],
                "summary_meta": None,
            }
            st.session_state.messages.append(err_msg)
            save_current_session()
        return

    clean_prompt = prompt.strip()
    user_msg = {
        "role": "user",
        "content": clean_prompt,
        "attachment_name": attached_info["filename"] if attached_info else None,
        "timestamp": current_time_label(),
    }
    st.session_state.messages.append(user_msg)

    retrieved_chunks: list[dict] = []
    summary_meta: str | None = None

    if attachment_error:
        answer = (
            f"Could not process the attached PDF: {attachment_error}. "
            "Please check the file and try again, or ask a question without an attachment."
        )
    else:
        summary_format = detect_summary_intent(clean_prompt)
        active_attached = st.session_state.attached_pdf

        if summary_format is not None:
            answer, summary_meta = generate_summary_reply(
                attached=active_attached,
                summary_format=summary_format,
                ollama_status=ollama_status,
            )
        else:
            answer, retrieved_chunks = generate_rag_reply(
                clean_prompt=clean_prompt,
                attached=active_attached,
                ollama_status=ollama_status,
            )

    assistant_msg = {
        "role": "assistant",
        "content": answer,
        "timestamp": current_time_label(),
        "sources": retrieved_chunks,
        "summary_meta": summary_meta,
    }
    st.session_state.messages.append(assistant_msg)
    save_current_session()


def main() -> None:
    """Run the Indian Defence AI Command Centre Streamlit application."""
    init_session_state()
    inject_defence_theme()

    # Step A: Single st.chat_input() with optional PDF attachment.
    chat_val = st.chat_input(
        "Ask a Defence question or attach a PDF (optional)...",
        accept_file=True,
        file_type=["pdf"],
    )
    typed_prompt, attached_files = extract_chat_submission(chat_val)
    queued_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    prompt = queued_prompt or typed_prompt

    # Steps B-C: Ingest optional PDF attachment and store metadata in session state.
    attached_info: dict | None = None
    attachment_error: str | None = None
    attached_filename: str | None = None
    if attached_files:
        uploaded_file = attached_files[0]
        attached_filename = uploaded_file.name
        with st.spinner(f"Processing attached PDF '{attached_filename}' locally..."):
            attached_info, attachment_error = handle_pdf_attachment(uploaded_file)

    ollama_status = check_ollama_status()
    kb_stats = get_knowledge_base_stats()

    render_header(ollama_status)
    render_sidebar(ollama_status, kb_stats)

    center_col, right_col = st.columns([2.05, 0.95], gap="large")

    with center_col:
        render_welcome_banner(kb_stats)

        if prompt or attached_files:
            # Steps D-E: Append user message once, detect intent before retrieval, generate reply.
            process_chat_turn(
                prompt=prompt,
                attached_info=attached_info,
                attachment_error=attachment_error,
                attached_filename=attached_filename,
                ollama_status=ollama_status,
            )

        if not st.session_state.messages:
            render_suggested_questions()
        else:
            with st.expander("Suggested Defence Questions", expanded=False):
                render_suggested_questions()

        for msg in st.session_state.messages:
            render_chat_message(msg)

        render_attached_pdf_bar()

    with right_col:
        render_right_sidebar(
            st.session_state.active_sources,
            st.session_state.active_query,
        )

    render_footer(ollama_status, kb_stats)


if __name__ == "__main__":
    main()
