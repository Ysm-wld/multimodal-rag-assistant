import streamlit as st
import os
import base64

# Import custom modules
from config import load_embedding_model
from modules.document_loader import process_uploaded_file, fetch_arxiv_paper, split_documents
from modules.rag_engine import create_vector_store, add_to_vector_store, retrieve_relevant_context
from modules.llm import get_response
from vision import get_vision_response
from modules.audio_handler import text_to_speech, transcribe_audio

# --- Page Config ---
st.set_page_config(
    page_title="JAYLZ AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS with Cyan Accent & Fixed Bottom Input ---
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Root Variables */
    :root {
        --cyan-primary: #00D4FF;
        --cyan-secondary: #00B4D8;
        --cyan-dark: #0096C7;
        --cyan-light: #90E0EF;
        --cyan-glow: rgba(0, 212, 255, 0.3);
        --dark-bg: #0A0A0F;
        --card-bg: #12121A;
        --card-border: #1E1E2E;
        --text-primary: #FFFFFF;
        --text-secondary: #A0A0B0;
    }
    
    /* Main App Styling */
    .stApp {
        background: linear-gradient(135deg, #0A0A0F 0%, #0D1117 50%, #0A0A0F 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide default footer and menu */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Header Styling */
    .main-header {
        background: linear-gradient(90deg, var(--cyan-dark), var(--cyan-primary), var(--cyan-secondary));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        padding: 1rem 0;
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { filter: drop-shadow(0 0 5px var(--cyan-glow)); }
        to { filter: drop-shadow(0 0 20px var(--cyan-glow)); }
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1117 0%, #12121A 100%);
        border-right: 1px solid var(--cyan-dark);
    }
    
    [data-testid="stSidebar"] .stMarkdown h1 {
        background: linear-gradient(90deg, var(--cyan-primary), var(--cyan-light));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-size: 1.8rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid var(--cyan-dark);
    }
    
    /* Card Container */
    .glass-card {
        background: rgba(18, 18, 26, 0.8);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 212, 255, 0.1);
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        border-color: var(--cyan-primary);
        box-shadow: 0 8px 32px rgba(0, 212, 255, 0.2);
        transform: translateY(-2px);
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, var(--cyan-dark) 0%, var(--cyan-primary) 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0, 212, 255, 0.5);
        background: linear-gradient(135deg, var(--cyan-primary) 0%, var(--cyan-light) 100%);
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* Radio Button Styling */
    .stRadio > div {
        background: rgba(18, 18, 26, 0.6);
        border-radius: 12px;
        padding: 0.5rem;
        border: 1px solid rgba(0, 212, 255, 0.1);
    }
    
    .stRadio > div > label {
        color: var(--text-secondary);
        transition: color 0.3s ease;
    }
    
    .stRadio > div > label:hover {
        color: var(--cyan-primary);
    }
    
    [data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"] {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.2), rgba(0, 180, 216, 0.1));
        border-radius: 8px;
    }
    
    /* Chat Message Styling */
    [data-testid="stChatMessage"] {
        background: rgba(18, 18, 26, 0.7);
        border: 1px solid rgba(0, 212, 255, 0.1);
        border-radius: 16px;
        padding: 1rem;
        margin: 0.5rem 0;
        backdrop-filter: blur(10px);
    }
    
    /* Text Input Styling */
    .stTextInput > div > div {
        background: rgba(18, 18, 26, 0.8);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 12px;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div:focus-within {
        border-color: var(--cyan-primary);
        box-shadow: 0 0 15px rgba(0, 212, 255, 0.2);
    }
    
    /* File Uploader Styling */
    [data-testid="stFileUploader"] {
        background: rgba(18, 18, 26, 0.6);
        border: 2px dashed rgba(0, 212, 255, 0.3);
        border-radius: 16px;
        padding: 1rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: var(--cyan-primary);
        background: rgba(0, 212, 255, 0.05);
    }
    
    /* Expander Styling */
    .streamlit-expanderHeader {
        background: rgba(18, 18, 26, 0.8);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 12px;
        color: var(--cyan-light);
        transition: all 0.3s ease;
    }
    
    .streamlit-expanderHeader:hover {
        border-color: var(--cyan-primary);
        color: var(--cyan-primary);
    }
    
    /* Divider Styling */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--cyan-dark), transparent);
        margin: 1.5rem 0;
    }
    
    /* Spinner Styling */
    .stSpinner > div {
        border-color: var(--cyan-primary) transparent transparent transparent;
    }
    
    /* Success/Info Messages */
    .stSuccess {
        background: rgba(0, 212, 255, 0.1);
        border: 1px solid var(--cyan-primary);
        border-radius: 12px;
        color: var(--cyan-light);
    }
    
    .stInfo {
        background: rgba(0, 212, 255, 0.1);
        border: 1px solid var(--cyan-secondary);
        border-radius: 12px;
    }
    
    /* Audio Player Styling */
    audio {
        border-radius: 12px;
        width: 100%;
    }
    
    /* Image Styling */
    [data-testid="stImage"] {
        border-radius: 16px;
        overflow: hidden;
        border: 2px solid rgba(0, 212, 255, 0.2);
        box-shadow: 0 8px 32px rgba(0, 212, 255, 0.1);
    }
    
    /* Caption Styling */
    .stCaption {
        color: var(--text-secondary);
        font-size: 0.85rem;
        padding: 0.5rem;
        background: rgba(0, 212, 255, 0.05);
        border-radius: 8px;
        border-left: 2px solid var(--cyan-dark);
    }
    
    /* Subheader Styling */
    .stSubheader, h2, h3 {
        color: var(--cyan-light) !important;
        font-weight: 600;
    }
    
    /* Status Indicator */
    .status-dot {
        width: 8px;
        height: 8px;
        background: var(--cyan-primary);
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; box-shadow: 0 0 5px var(--cyan-primary); }
        50% { opacity: 0.5; box-shadow: 0 0 15px var(--cyan-primary); }
    }
    
    /* Feature Card */
    .feature-card {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.1), rgba(0, 150, 199, 0.05));
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 16px;
        padding: 1.25rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        transform: scale(1.02);
        border-color: var(--cyan-primary);
        box-shadow: 0 8px 32px rgba(0, 212, 255, 0.2);
    }
    
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    
    /* Loaded Documents List */
    .doc-item {
        background: rgba(0, 212, 255, 0.05);
        border-left: 3px solid var(--cyan-primary);
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        transition: all 0.3s ease;
    }
    
    .doc-item:hover {
        background: rgba(0, 212, 255, 0.1);
        padding-left: 1.5rem;
    }
    
    /* Scrollbar Styling */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #12121A;
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--cyan-dark);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--cyan-primary);
    }
    
    /* ============ CLEAN INPUT AREA - EQUAL WIDTH ============ */
    
    /* Add padding to main content */
    section.main > div.block-container {
        padding-bottom: 140px !important;
    }
    
    /* Input container styling */
    .input-area-container {
        background: rgba(18, 18, 26, 0.95);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 16px;
        padding: 12px 16px;
        backdrop-filter: blur(20px);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3), 0 0 15px rgba(0, 212, 255, 0.08);
    }
    
    /* Remove default margins/padding from columns */
    .input-area-container [data-testid="column"] {
        padding: 0 6px !important;
    }
    
    .input-area-container [data-testid="column"]:first-child {
        padding-left: 0 !important;
    }
    
    .input-area-container [data-testid="column"]:last-child {
        padding-right: 0 !important;
    }
    
    /* Text Input Styling in Input Area */
    .input-area-container .stTextInput {
        margin: 0 !important;
        width: 100% !important;
    }
    
    .input-area-container .stTextInput > label {
        display: none !important;
    }
    
    .input-area-container .stTextInput > div {
        margin: 0 !important;
    }
    
    .input-area-container .stTextInput > div > div {
        background: rgba(10, 10, 15, 0.9) !important;
        border: 1px solid rgba(0, 212, 255, 0.25) !important;
        border-radius: 12px !important;
        height: 50px !important;
        margin: 0 !important;
    }
    
    .input-area-container .stTextInput > div > div:focus-within {
        border-color: var(--cyan-primary) !important;
        box-shadow: 0 0 12px rgba(0, 212, 255, 0.25) !important;
    }
    
    .input-area-container .stTextInput input {
        color: white !important;
        height: 50px !important;
        padding: 0 16px !important;
        font-size: 14px !important;
    }
    
    .input-area-container .stTextInput input::placeholder {
        color: #6A6A7A !important;
    }
    
    /* Audio Input Styling - Full Width Box */
    .input-area-container [data-testid="stAudioInput"] {
        margin: 0 !important;
        padding: 0 !important;
        min-height: auto !important;
        width: 100% !important; /* Forces container to fill column */
    }
    
    .input-area-container [data-testid="stAudioInput"] > label {
        display: none !important;
    }
    
    .input-area-container [data-testid="stAudioInput"] > div {
        min-height: auto !important;
        margin: 0 !important;
        padding: 0 !important;
        background: rgba(10, 10, 15, 0.9) !important;
        border: 1px solid rgba(255, 71, 87, 0.3) !important;
        border-radius: 12px !important;
        height: 50px !important;
        width: 100% !important; /* Forces wrapper to fill container */
        max-width: none !important; /* Overrides default Streamlit constraints */
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: all 0.3s ease !important;
    }
    
    .input-area-container [data-testid="stAudioInput"] > div:hover {
        border-color: rgba(255, 71, 87, 0.6) !important;
        box-shadow: 0 0 12px rgba(255, 71, 87, 0.2) !important;
    }
    
    .input-area-container [data-testid="stAudioInput"] > div > div {
        min-height: auto !important;
        padding: 0 !important;
        width: 100% !important;
        height: 100% !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    
    .input-area-container [data-testid="stAudioInput"] button {
        width: 100% !important; /* Forces button to fill wrapper */
        height: 50px !important; /* Matched to Text Input Height */
        min-width: auto !important;
        min-height: 50px !important;
        border-radius: 10px !important;
        background: linear-gradient(135deg, rgba(255, 71, 87, 0.15) 0%, rgba(255, 107, 129, 0.1) 100%) !important;
        border: none !important;
        box-shadow: none !important;
        transition: all 0.3s ease !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 8px !important;
        margin: 0 !important;
        padding: 0 12px !important;
    }
    
    .input-area-container [data-testid="stAudioInput"] button:hover {
        background: linear-gradient(135deg, rgba(255, 71, 87, 0.25) 0%, rgba(255, 107, 129, 0.2) 100%) !important;
    }
    
    .input-area-container [data-testid="stAudioInput"] button svg {
        width: 20px !important;
        height: 20px !important;
        color: #FF4757 !important;
    }
    
    .input-area-container [data-testid="stAudioInput"] button span {
        color: #FF6B81 !important;
        font-size: 13px !important;
        font-weight: 500 !important;
    }
    
    /* Send Button Styling */
    .input-area-container .stButton {
        margin: 0 !important;
        padding: 0 !important;
    }
    
    .input-area-container .stButton > button {
        width: 50px !important;
        height: 50px !important;
        min-width: 50px !important;
        min-height: 50px !important;
        border-radius: 12px !important;
        padding: 0 !important;
        margin: 0 !important;
        font-size: 18px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        background: linear-gradient(135deg, var(--cyan-dark) 0%, var(--cyan-primary) 100%) !important;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.35) !important;
    }
    
    .input-area-container .stButton > button:hover {
        transform: scale(1.05) !important;
        box-shadow: 0 6px 25px rgba(0, 212, 255, 0.5) !important;
    }
    
    /* Ensure vertical alignment */
    .input-area-container [data-testid="column"] > div {
        display: flex !important;
        align-items: center !important;
        height: 50px !important;
    }
    
    .input-area-container [data-testid="column"] > div > div {
        width: 100% !important;
    }
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "loaded_documents" not in st.session_state:
    st.session_state.loaded_documents = []
if "audio_responses" not in st.session_state:
    st.session_state.audio_responses = {}
if "voice_input_key" not in st.session_state:
    st.session_state.voice_input_key = 0
if "playing_audio" not in st.session_state:
    st.session_state.playing_audio = None
if "text_input_key" not in st.session_state:
    st.session_state.text_input_key = 0
# Vision mode states
if "vision_response" not in st.session_state:
    st.session_state.vision_response = None
if "vision_audio" not in st.session_state:
    st.session_state.vision_audio = None
if "vision_play_audio" not in st.session_state:
    st.session_state.vision_play_audio = False

# --- Initialize Embedding Model ---
@st.cache_resource
def init_embeddings():
    return load_embedding_model()

try:
    embeddings = init_embeddings()
except Exception as e:
    st.error(f"Error initializing embeddings: {e}")
    st.stop()

# --- Sidebar: Navigation & Document Management ---
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <div style="font-size: 3rem; margin-bottom: 0.5rem;">🧠</div>
            <h1 style="margin: 0; background: linear-gradient(90deg, #00D4FF, #90E0EF); -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                       font-size: 2rem; font-weight: 700;">JAYLZ AI</h1>
            <p style="color: #A0A0B0; font-size: 0.85rem; margin-top: 0.5rem;">
                <span class="status-dot"></span>Intelligent Assistant
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
        <p style="color: #00D4FF; font-weight: 600; margin-bottom: 0.5rem;">
            🎯 SELECT MODE
        </p>
    """, unsafe_allow_html=True)
    
    mode = st.radio(
        "Select Mode",
        ["Chat (Text/RAG)", "Vision (Image Analysis)"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")

    if mode == "Chat (Text/RAG)":
        st.markdown("""
            <div style="display: flex; align-items: center; margin-bottom: 1rem;">
                <span style="font-size: 1.5rem; margin-right: 0.5rem;">📚</span>
                <span style="color: #00D4FF; font-weight: 600; font-size: 1.1rem;">Document Library</span>
            </div>
        """, unsafe_allow_html=True)
        
        upload_type = st.radio(
            "Add Reference Data",
            ["PDF", "CSV", "Audio", "arXiv"],
            horizontal=True,
            label_visibility="collapsed"
        )
        
        st.markdown("<br>", unsafe_allow_html=True)

        if upload_type == "PDF":
            st.markdown('<p style="color: #90E0EF; font-size: 0.9rem; margin-bottom: 0.5rem;">📄 Upload PDF Document</p>', unsafe_allow_html=True)
            pdf_file = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")
            if pdf_file and st.button("➞ Add PDF", use_container_width=True):
                with st.spinner("Processing..."):
                    docs, error = process_uploaded_file(pdf_file, "pdf")
                    if error:
                        st.error(f"❌ {error}")
                    elif docs:
                        splits = split_documents(docs)
                        st.session_state.vector_store = add_to_vector_store(st.session_state.vector_store, splits, embeddings)
                        st.session_state.loaded_documents.append(f"📄 {pdf_file.name}")
                        st.success(f"✓ Added {pdf_file.name}")
                    else:
                        st.error("❌ No content found in PDF file")

        elif upload_type == "CSV":
            st.markdown('<p style="color: #90E0EF; font-size: 0.9rem; margin-bottom: 0.5rem;">📊 Upload CSV Data</p>', unsafe_allow_html=True)
            csv_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
            if csv_file and st.button("➞ Add CSV", use_container_width=True):
                with st.spinner("Processing..."):
                    docs, error = process_uploaded_file(csv_file, "csv")
                    if error:
                        st.error(f"❌ {error}")
                    elif docs:
                        splits = split_documents(docs)
                        st.session_state.vector_store = add_to_vector_store(st.session_state.vector_store, splits, embeddings)
                        st.session_state.loaded_documents.append(f"📊 {csv_file.name}")
                        st.success(f"✓ Added {csv_file.name}")
                    else:
                        st.error("❌ No content found in CSV file")

        elif upload_type == "Audio":
            st.markdown('<p style="color: #90E0EF; font-size: 0.9rem; margin-bottom: 0.5rem;">🎵 Upload Audio File</p>', unsafe_allow_html=True)
            audio_file = st.file_uploader("Upload Audio", type=["mp3", "wav", "m4a", "ogg"], label_visibility="collapsed")
            if audio_file and st.button("➕ Transcribe & Add", use_container_width=True):
                with st.spinner("Transcribing audio..."):
                    transcription = transcribe_audio(audio_file)
                    if transcription:
                        from langchain_core.documents import Document
                        docs = [Document(page_content=transcription, metadata={"source": audio_file.name, "type": "audio_transcription"})]
                        splits = split_documents(docs)
                        st.session_state.vector_store = add_to_vector_store(st.session_state.vector_store, splits, embeddings)
                        st.session_state.loaded_documents.append(f"🎵 {audio_file.name}")
                        st.success(f"✓ Transcribed and added {audio_file.name}")
                        with st.expander("View Transcription"):
                            st.write(transcription)
                    else:
                        st.error("Failed to transcribe audio")

        elif upload_type == "arXiv":
            st.markdown('<p style="color: #90E0EF; font-size: 0.9rem; margin-bottom: 0.5rem;">🔬 Fetch Research Paper</p>', unsafe_allow_html=True)
            arxiv_id = st.text_input("arXiv ID", placeholder="e.g., 2301.00001", label_visibility="collapsed")
            if arxiv_id and st.button("🔍 Fetch Paper", use_container_width=True):
                with st.spinner("Fetching from arXiv..."):
                    docs = fetch_arxiv_paper(arxiv_id)
                    if docs:
                        splits = split_documents(docs)
                        st.session_state.vector_store = add_to_vector_store(st.session_state.vector_store, splits, embeddings)
                        st.session_state.loaded_documents.append(f"🔬 arXiv:{arxiv_id}")
                        
                        # Calculate total content size for feedback
                        total_chars = sum(len(d.page_content) for d in docs)
                        st.success(f"✓ Paper added successfully ({total_chars} chars)")

        st.markdown("---")
        
        if st.session_state.loaded_documents:
            st.markdown(f"""
                <div style="display: flex; align-items: center; margin-bottom: 0.75rem;">
                    <span style="font-size: 1.2rem; margin-right: 0.5rem;">📂</span>
                    <span style="color: #00D4FF; font-weight: 600;">Loaded Files</span>
                    <span style="background: #00D4FF; color: #0A0A0F; padding: 0.1rem 0.5rem; 
                                 border-radius: 10px; font-size: 0.75rem; margin-left: 0.5rem; font-weight: 600;">
                        {len(st.session_state.loaded_documents)}
                    </span>
                </div>
            """, unsafe_allow_html=True)
            
            for doc in st.session_state.loaded_documents:
                st.markdown(f'<div class="doc-item">{doc}</div>', unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️ Clear All Documents", use_container_width=True):
                st.session_state.vector_store = None
                st.session_state.loaded_documents = []
                st.rerun()

    st.markdown("---")
    
    if st.button("🧹 Clear Chat History", use_container_width=True, type="secondary"):
        st.session_state.chat_history = []
        st.session_state.audio_responses = {}
        st.session_state.playing_audio = None
        st.rerun()
    
    st.markdown("""
        <div style="text-align: center; padding: 1rem 0; margin-top: 2rem;">
            <p style="color: #5A5A6A; font-size: 0.75rem;">
                Powered by <span style="color: #00D4FF;">JAYLZ AI</span> • v2.0
            </p>
        </div>
    """, unsafe_allow_html=True)

# --- Mode Logic ---

# 🖼️ VISION MODE
if mode == "Vision (Image Analysis)":
    st.markdown("""
        <div style="text-align: center; padding: 2rem 0;">
            <h1 class="main-header">🖼️ Visual Intelligence</h1>
            <p style="color: #A0A0B0; font-size: 1.1rem;">
                Upload an image and ask questions about its content
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">🔍</div>
                <p style="color: #00D4FF; font-weight: 600;">Object Detection</p>
                <p style="color: #A0A0B0; font-size: 0.85rem;">Identify objects in images</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">📝</div>
                <p style="color: #00D4FF; font-weight: 600;">Text Extraction</p>
                <p style="color: #A0A0B0; font-size: 0.85rem;">Read text from images</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">🎨</div>
                <p style="color: #00D4FF; font-weight: 600;">Scene Analysis</p>
                <p style="color: #A0A0B0; font-size: 0.85rem;">Understand image context</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.markdown("""
            <div class="glass-card">
                <h3 style="color: #00D4FF; margin-bottom: 1rem;">📤 Upload Image</h3>
            </div>
        """, unsafe_allow_html=True)
        uploaded_image = st.file_uploader(
            "Upload an image...", 
            type=["jpg", "png", "jpeg"],
            label_visibility="collapsed",
            key="vision_image_uploader"
        )
        
        if uploaded_image:
            st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)
    
    with col_right:
        if uploaded_image:
            st.markdown("""
                <div class="glass-card">
                    <h3 style="color: #00D4FF; margin-bottom: 1rem;">❓ Ask About This Image</h3>
                </div>
            """, unsafe_allow_html=True)
            
            v_question = st.text_input(
                "What do you want to know?",
                placeholder="Describe what you see, identify objects, read text...",
                label_visibility="collapsed",
                key="vision_question"
            )
            
            if st.button("🔮 Analyze Image", use_container_width=True, key="analyze_btn"):
                if v_question:
                    with st.spinner("🔍 Analyzing with AI Vision..."):
                        response = get_vision_response(v_question, uploaded_image)
                        st.session_state.vision_response = response
                        audio_path = text_to_speech(response)
                        st.session_state.vision_audio = audio_path
                        st.session_state.vision_play_audio = False
                else:
                    st.warning("⚠️ Please enter a question about the image")
            
            if st.session_state.vision_response:
                st.markdown("""
                    <div class="glass-card" style="margin-top: 1rem;">
                        <h4 style="color: #00D4FF; margin-bottom: 0.75rem;">🤖 AI Analysis</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown(st.session_state.vision_response)
                
                if st.session_state.vision_audio:
                    st.markdown("<br>", unsafe_allow_html=True)
                    col_space, col_btn = st.columns([6, 1])
                    with col_btn:
                        if st.button("🔊", key="vision_tts_btn", help="Play audio response"):
                            st.session_state.vision_play_audio = not st.session_state.vision_play_audio
                            st.rerun()
                    
                    if st.session_state.vision_play_audio:
                        st.audio(st.session_state.vision_audio, format="audio/mp3", autoplay=True)
        else:
            st.markdown("""
                <div class="glass-card" style="text-align: center; padding: 3rem;">
                    <div style="font-size: 4rem; margin-bottom: 1rem; opacity: 0.5;">🖼️</div>
                    <p style="color: #5A5A6A;">Upload an image to get started</p>
                </div>
            """, unsafe_allow_html=True)
            st.session_state.vision_response = None
            st.session_state.vision_audio = None

# 💬 CHAT / RAG MODE
else:
    st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <h1 class="main-header">🧠 AI Multi-Modal Chat</h1>
            <p style="color: #A0A0B0; font-size: 1rem;">
                Intelligent conversations powered by RAG technology
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    doc_count = len(st.session_state.loaded_documents)
    rag_status = "🟢 RAG Active" if doc_count > 0 else "⚪ No Documents"
    
    st.markdown(f"""
        <div style="display: flex; justify-content: center; gap: 2rem; margin-bottom: 1rem; flex-wrap: wrap;">
            <div style="background: rgba(0, 212, 255, 0.1); padding: 0.5rem 1rem; border-radius: 20px;
                        border: 1px solid rgba(0, 212, 255, 0.3);">
                <span style="color: #00D4FF;">{rag_status}</span>
            </div>
            <div style="background: rgba(0, 212, 255, 0.1); padding: 0.5rem 1rem; border-radius: 20px;
                        border: 1px solid rgba(0, 212, 255, 0.3);">
                <span style="color: #90E0EF;">📚 {doc_count} Document(s)</span>
            </div>
            <div style="background: rgba(0, 212, 255, 0.1); padding: 0.5rem 1rem; border-radius: 20px;
                        border: 1px solid rgba(0, 212, 255, 0.3);">
                <span style="color: #90E0EF;">💬 {len(st.session_state.chat_history)//2} Messages</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Chat Messages Container
    chat_container = st.container(height=450)
    
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
                <div style="text-align: center; padding: 3rem; color: #5A5A6A;">
                    <div style="font-size: 4rem; margin-bottom: 1rem; opacity: 0.3;">💬</div>
                    <p>Start a conversation by typing a message below</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            for idx, (role, text) in enumerate(st.session_state.chat_history):
                with st.chat_message(role, avatar="👤" if role == "user" else "🤖"):
                    if role == "assistant":
                        st.markdown(text)
                        
                        audio_key = f"audio_{idx}"
                        if audio_key in st.session_state.audio_responses:
                            col_a, col_b, col_c = st.columns([10, 1, 1])
                            with col_c:
                                btn_key = f"tts_history_{idx}"
                                if st.button("🔊", key=btn_key, help="Play audio"):
                                    if st.session_state.playing_audio == audio_key:
                                        st.session_state.playing_audio = None
                                    else:
                                        st.session_state.playing_audio = audio_key
                                    st.rerun()
                            
                            if st.session_state.playing_audio == audio_key:
                                st.audio(st.session_state.audio_responses[audio_key], format="audio/mp3", autoplay=True)
                    else:
                        st.markdown(text)

    # ============ CLEAN INPUT AREA - EQUAL WIDTH ============
    st.markdown("---")
    
    # Styled input container
    st.markdown('<div class="input-area-container">', unsafe_allow_html=True)
    
    # Equal width columns: Text (5) | Audio (5) | Send (1)
    col_text, col_audio, col_send = st.columns([5, 5, 1])
    
    with col_text:
        user_input = st.text_input(
            "Message",
            placeholder="💬 Type your message...",
            label_visibility="collapsed",
            key=f"user_text_input_{st.session_state.text_input_key}"
        )
    
    with col_audio:
        voice_file = st.audio_input(
            "Voice",
            key=f"voice_{st.session_state.voice_input_key}",
            label_visibility="collapsed"
        )
    
    with col_send:
        send_clicked = st.button("➤", key="send_btn", help="Send message")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Process voice input
    voice_prompt = ""
    if voice_file:
        with st.spinner("🎙️ Transcribing..."):
            voice_file.seek(0)
            voice_prompt = transcribe_audio(voice_file)
            if voice_prompt:
                st.toast(f"🎙️ Detected: {voice_prompt[:50]}...")

    # Determine final query
    final_query = None
    if send_clicked and user_input:
        final_query = user_input
        st.session_state.text_input_key += 1
    elif voice_prompt:
        final_query = voice_prompt
        st.session_state.voice_input_key += 1

    # Process query
    if final_query:
        st.session_state.chat_history.append(("user", final_query))

        with st.spinner("✨ Generating response..."):
            context = ""
            sources = []
            if st.session_state.vector_store:
                context, sources = retrieve_relevant_context(st.session_state.vector_store, final_query)

            response = get_response(
                final_query, 
                document_context=context, 
                chat_history=st.session_state.chat_history[:-1]
            )
            
            audio_path = text_to_speech(response)
            
            response_idx = len(st.session_state.chat_history)
            audio_key = f"audio_{response_idx}"
            if audio_path:
                st.session_state.audio_responses[audio_key] = audio_path
            
            st.session_state.chat_history.append(("assistant", response))

        st.rerun()