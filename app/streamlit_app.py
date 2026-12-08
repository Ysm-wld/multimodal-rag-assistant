"""JAYLZ AI: Streamlit front end for the ragassist package.

Run:  uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ragassist.config import ConfigError, Settings
from ragassist.ingest import IngestError, fetch_arxiv, load_csv, load_pdf, load_text
from ragassist.llm import LLMError
from ragassist.pipeline import RagPipeline
from ragassist.retrieval import CrossEncoderReranker, SentenceTransformerEmbeddings
from ragassist.speech import TranscriptionError, synthesize, transcribe
from ragassist.vision import VisionError, ask_image

st.set_page_config(
    page_title="JAYLZ AI", page_icon="🧠", layout="wide", initial_sidebar_state="expanded"
)
st.markdown(
    "<style>\n" + (Path(__file__).parent / "style.css").read_text(encoding="utf-8") + "\n</style>",
    unsafe_allow_html=True,
)

SETTINGS = Settings.from_env()


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings(model_name: str):
    return SentenceTransformerEmbeddings(model_name)


@st.cache_resource(show_spinner="Loading reranker...")
def get_reranker(model_name: str | None):
    return CrossEncoderReranker(model_name) if model_name else None


def get_pipeline() -> RagPipeline:
    # models are shared across sessions; each session gets its own document index
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = RagPipeline(
            SETTINGS,
            embeddings=get_embeddings(SETTINGS.embedding_model),
            reranker=get_reranker(SETTINGS.reranker_model),
        )
    return st.session_state.pipeline


# --- Session state ---------------------------------------------------------------------------
defaults = {
    "chat_history": [],  # list of dicts: role, text, citations, audio
    "loaded_documents": [],
    "voice_input_key": 0,
    "text_input_key": 0,
    "playing_audio": None,
    "vision_response": None,
    "vision_audio": None,
    "vision_play_audio": False,
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

try:
    pipeline = get_pipeline()
except Exception as e:  # model download or load failure
    st.error(f"Error initialising the embedding model: {e}")
    st.stop()


def add_docs(docs, label: str) -> None:
    n = pipeline.add_documents(docs)
    st.session_state.loaded_documents.append(label)
    st.success(f"✓ Added {label} ({n} chunks)")


# --- Sidebar: navigation and document library ------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="text-align: center; padding: 1rem 0;">
            <div style="font-size: 3rem; margin-bottom: 0.5rem;">🧠</div>
            <h1 style="margin: 0; background: linear-gradient(90deg, #00D4FF, #90E0EF); -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                       font-size: 2rem; font-weight: 700;">JAYLZ AI</h1>
            <p style="color: #A0A0B0; font-size: 0.85rem; margin-top: 0.5rem;">
                <span class="status-dot"></span>Intelligent Assistant
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        '<p style="color: #00D4FF; font-weight: 600; margin-bottom: 0.5rem;">🎯 SELECT MODE</p>',
        unsafe_allow_html=True,
    )
    mode = st.radio(
        "Select Mode", ["Chat (Text/RAG)", "Vision (Image Analysis)"], label_visibility="collapsed"
    )
    st.markdown("---")

    if mode == "Chat (Text/RAG)":
        st.markdown(
            """
            <div style="display: flex; align-items: center; margin-bottom: 1rem;">
                <span style="font-size: 1.5rem; margin-right: 0.5rem;">📚</span>
                <span style="color: #00D4FF; font-weight: 600; font-size: 1.1rem;">Document Library</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        upload_type = st.radio(
            "Add Reference Data",
            ["PDF", "CSV", "Audio", "arXiv"],
            horizontal=True,
            label_visibility="collapsed",
        )
        st.markdown("<br>", unsafe_allow_html=True)

        try:
            if upload_type == "PDF":
                pdf_file = st.file_uploader(
                    "Upload PDF", type=["pdf"], label_visibility="collapsed"
                )
                if pdf_file and st.button("➞ Add PDF", use_container_width=True):
                    with st.spinner("Processing..."):
                        add_docs(
                            load_pdf(pdf_file.getvalue(), pdf_file.name), f"📄 {pdf_file.name}"
                        )

            elif upload_type == "CSV":
                csv_file = st.file_uploader(
                    "Upload CSV", type=["csv"], label_visibility="collapsed"
                )
                if csv_file and st.button("➞ Add CSV", use_container_width=True):
                    with st.spinner("Processing..."):
                        add_docs(
                            load_csv(csv_file.getvalue(), csv_file.name), f"📊 {csv_file.name}"
                        )

            elif upload_type == "Audio":
                audio_file = st.file_uploader(
                    "Upload Audio", type=["wav", "flac", "aiff"], label_visibility="collapsed"
                )
                if audio_file and st.button("➕ Transcribe & Add", use_container_width=True):
                    with st.spinner("Transcribing audio..."):
                        text = transcribe(audio_file)
                        add_docs(
                            load_text(text, audio_file.name, type="audio_transcription"),
                            f"🎵 {audio_file.name}",
                        )
                        with st.expander("View Transcription"):
                            st.write(text)

            elif upload_type == "arXiv":
                arxiv_id = st.text_input(
                    "arXiv ID", placeholder="e.g., 1706.03762", label_visibility="collapsed"
                )
                if arxiv_id and st.button("🔍 Fetch Paper", use_container_width=True):
                    with st.spinner("Fetching from arXiv..."):
                        docs = fetch_arxiv(arxiv_id)
                        add_docs(docs, f"🔬 {docs[0].metadata['source']} ({len(docs)} pages)")
        except (IngestError, TranscriptionError) as e:
            st.error(f"❌ {e}")

        st.markdown("---")
        if st.session_state.loaded_documents:
            st.markdown(
                f"""
                <div style="display: flex; align-items: center; margin-bottom: 0.75rem;">
                    <span style="font-size: 1.2rem; margin-right: 0.5rem;">📂</span>
                    <span style="color: #00D4FF; font-weight: 600;">Loaded Files</span>
                    <span style="background: #00D4FF; color: #0A0A0F; padding: 0.1rem 0.5rem;
                                 border-radius: 10px; font-size: 0.75rem; margin-left: 0.5rem; font-weight: 600;">
                        {len(st.session_state.loaded_documents)}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            for doc in st.session_state.loaded_documents:
                st.markdown(f'<div class="doc-item">{doc}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️ Clear All Documents", use_container_width=True):
                pipeline.clear()
                st.session_state.loaded_documents = []
                st.rerun()

    st.markdown("---")
    if st.button("🧹 Clear Chat History", use_container_width=True, type="secondary"):
        st.session_state.chat_history = []
        st.session_state.playing_audio = None
        st.rerun()
    st.markdown(
        f"""
        <div style="text-align: center; padding: 1rem 0; margin-top: 2rem;">
            <p style="color: #5A5A6A; font-size: 0.75rem;">
                Powered by <span style="color: #00D4FF;">JAYLZ AI</span> • {SETTINGS.llm_backend}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- Vision mode -----------------------------------------------------------------------------
def vision_mode() -> None:
    st.markdown(
        """
        <div style="text-align: center; padding: 2rem 0;">
            <h1 class="main-header">🖼️ Visual Intelligence</h1>
            <p style="color: #A0A0B0; font-size: 1.1rem;">Upload an image and ask questions about its content</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cards = [
        ("🔍", "Object Detection", "Identify objects in images"),
        ("📝", "Text Extraction", "Read text from images"),
        ("🎨", "Scene Analysis", "Understand image context"),
    ]
    for col, (icon, title, sub) in zip(st.columns(3), cards, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <p style="color: #00D4FF; font-weight: 600;">{title}</p>
                    <p style="color: #A0A0B0; font-size: 0.85rem;">{sub}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown(
            '<div class="glass-card"><h3 style="color: #00D4FF; margin-bottom: 1rem;">📤 Upload Image</h3></div>',
            unsafe_allow_html=True,
        )
        image = st.file_uploader(
            "Upload an image...",
            type=["jpg", "png", "jpeg"],
            label_visibility="collapsed",
            key="vision_image_uploader",
        )
        if image:
            st.image(image, caption="Uploaded Image", use_container_width=True)
    with col_right:
        if not image:
            st.markdown(
                """
                <div class="glass-card" style="text-align: center; padding: 3rem;">
                    <div style="font-size: 4rem; margin-bottom: 1rem; opacity: 0.5;">🖼️</div>
                    <p style="color: #5A5A6A;">Upload an image to get started</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state.vision_response = None
            st.session_state.vision_audio = None
            return
        st.markdown(
            '<div class="glass-card"><h3 style="color: #00D4FF; margin-bottom: 1rem;">❓ Ask About This Image</h3></div>',
            unsafe_allow_html=True,
        )
        question = st.text_input(
            "What do you want to know?",
            placeholder="Describe what you see, identify objects, read text...",
            label_visibility="collapsed",
            key="vision_question",
        )
        if st.button("🔮 Analyze Image", use_container_width=True, key="analyze_btn"):
            if not question:
                st.warning("⚠️ Please enter a question about the image")
            else:
                with st.spinner("🔍 Analyzing with AI Vision..."):
                    try:
                        answer = ask_image(
                            image.getvalue(),
                            question,
                            model=SETTINGS.vision_model,
                            ollama_url=SETTINGS.ollama_url,
                        )
                        st.session_state.vision_response = answer
                        st.session_state.vision_audio = synthesize(answer)
                        st.session_state.vision_play_audio = False
                    except VisionError as e:
                        st.error(f"❌ {e}")
        if st.session_state.vision_response:
            st.markdown(
                '<div class="glass-card" style="margin-top: 1rem;"><h4 style="color: #00D4FF; margin-bottom: 0.75rem;">🤖 AI Analysis</h4></div>',
                unsafe_allow_html=True,
            )
            st.markdown(st.session_state.vision_response)
            if st.session_state.vision_audio:
                _, col_btn = st.columns([6, 1])
                with col_btn:
                    if st.button("🔊", key="vision_tts_btn", help="Play audio response"):
                        st.session_state.vision_play_audio = not st.session_state.vision_play_audio
                        st.rerun()
                if st.session_state.vision_play_audio:
                    st.audio(st.session_state.vision_audio, format="audio/mp3", autoplay=True)


# --- Chat / RAG mode -------------------------------------------------------------------------
def render_message(idx: int, msg: dict) -> None:
    with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["text"])
        if msg["role"] != "assistant":
            return
        if msg.get("citations"):
            with st.expander(f"📎 Sources ({len(msg['citations'])})"):
                for c in msg["citations"]:
                    st.markdown(f"**[{c.number}] {c.location}**")
                    st.caption(c.text[:600] + ("…" if len(c.text) > 600 else ""))
        if msg.get("audio"):
            _, _, col = st.columns([10, 1, 1])
            with col:
                if st.button("🔊", key=f"tts_history_{idx}", help="Play audio"):
                    st.session_state.playing_audio = (
                        None if st.session_state.playing_audio == idx else idx
                    )
                    st.rerun()
            if st.session_state.playing_audio == idx:
                st.audio(msg["audio"], format="audio/mp3", autoplay=True)


def chat_mode() -> None:
    st.markdown(
        """
        <div style="text-align: center; padding: 1rem 0;">
            <h1 class="main-header">🧠 AI Multi-Modal Chat</h1>
            <p style="color: #A0A0B0; font-size: 1rem;">Grounded answers with citations from your documents</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    doc_count = len(st.session_state.loaded_documents)
    rag_status = "🟢 RAG Active" if pipeline.has_documents else "⚪ No Documents"
    pill = (
        "background: rgba(0, 212, 255, 0.1); padding: 0.5rem 1rem; border-radius: 20px;"
        " border: 1px solid rgba(0, 212, 255, 0.3);"
    )
    st.markdown(
        f"""
        <div style="display: flex; justify-content: center; gap: 2rem; margin-bottom: 1rem; flex-wrap: wrap;">
            <div style="{pill}"><span style="color: #00D4FF;">{rag_status}</span></div>
            <div style="{pill}"><span style="color: #90E0EF;">📚 {doc_count} Document(s)</span></div>
            <div style="{pill}"><span style="color: #90E0EF;">💬 {len(st.session_state.chat_history) // 2} Messages</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    with st.container(height=450):
        if not st.session_state.chat_history:
            st.markdown(
                """
                <div style="text-align: center; padding: 3rem; color: #5A5A6A;">
                    <div style="font-size: 4rem; margin-bottom: 1rem; opacity: 0.3;">💬</div>
                    <p>Start a conversation by typing a message below</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        for idx, msg in enumerate(st.session_state.chat_history):
            render_message(idx, msg)

    st.markdown("---")
    st.markdown('<div class="input-area-container">', unsafe_allow_html=True)
    col_text, col_audio, col_send = st.columns([5, 5, 1])
    with col_text:
        user_input = st.text_input(
            "Message",
            placeholder="💬 Type your message...",
            label_visibility="collapsed",
            key=f"user_text_input_{st.session_state.text_input_key}",
        )
    with col_audio:
        voice_file = st.audio_input(
            "Voice", key=f"voice_{st.session_state.voice_input_key}", label_visibility="collapsed"
        )
    with col_send:
        send_clicked = st.button("➤", key="send_btn", help="Send message")
    st.markdown("</div>", unsafe_allow_html=True)

    query = None
    if send_clicked and user_input:
        query = user_input
        st.session_state.text_input_key += 1
    elif voice_file:
        try:
            with st.spinner("🎙️ Transcribing..."):
                query = transcribe(voice_file)
            st.toast(f"🎙️ Detected: {query[:50]}...")
        except TranscriptionError as e:
            st.error(f"❌ {e}")
        st.session_state.voice_input_key += 1

    if query:
        history = [(m["role"], m["text"]) for m in st.session_state.chat_history]
        st.session_state.chat_history.append({"role": "user", "text": query})
        with st.spinner("✨ Generating response..."):
            try:
                ans = pipeline.answer(query, history)
                text, citations = ans.text, ans.citations
            except (LLMError, ConfigError) as e:
                text, citations = f"⚠️ {e}", []
        st.session_state.chat_history.append(
            {"role": "assistant", "text": text, "citations": citations, "audio": synthesize(text)}
        )
        st.rerun()


if mode == "Vision (Image Analysis)":
    vision_mode()
else:
    chat_mode()
