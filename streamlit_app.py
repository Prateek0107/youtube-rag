"""
Streamlit YouTube Transcript RAG Chat Application
-------------------------------------------------
Paste any YouTube URL or Video ID, build a local / OpenAI embedding index,
then ask questions with retrieval augmented generation.

Quick start (Windows Git Bash):
    python -m venv .venv
    source .venv/Scripts/activate
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Environment:
  - Optional: set OPENAI_API_KEY in .env (python-dotenv will load it)

Features:
    - OpenAI embeddings cached per video (FAISS local folder).
    - Single top input (video URL/ID) + Start and Clear Chat.
    - Automatic reuse: Skip re-embedding if video processed.
    - Query input at top; newest responses appear first (no scrolling).
    - Source chunk previews per answer.

"""
import os
import re
import time
from typing import List

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

# ----------------------------- Configuration & Env -----------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

st.set_page_config(page_title="YouTube RAG Chat", page_icon="▶", layout="wide")

# Custom CSS for improved UI
st.markdown(
    """
    <style>
    .main {background: radial-gradient(circle at 20% 20%, #18202b 0%, #0f1115 70%); color: #e0e0e0;}
    .stTextInput > label {font-weight:600;}
    .chat-bubble-user {background:#2563eb; padding:0.55rem 0.85rem; border-radius:16px; color:white; margin:0.25rem 0; max-width:75%; font-size:0.9rem;}
    .chat-bubble-assistant {background:#1f2937; padding:0.55rem 0.85rem; border-radius:16px; color:#f1f5f9; margin:0.35rem 0 0.6rem; max-width:75%; font-size:0.9rem;}
    .source-box {background:#1e3a8a; color:#f8fafc; padding:0.5rem 0.75rem; border-radius:8px; font-size:0.78rem; margin-bottom:0.4rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Helper & Core Logic ----------------------------
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
RETRIEVER_K = 4
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-5-nano"

def extract_video_id(text: str) -> str:
    pattern = r"(?:v=|youtu\.be/|shorts/|live/)?([A-Za-z0-9_-]{11})"
    m = re.search(pattern, text)
    return m.group(1) if m else text.strip()

@st.cache_data(show_spinner=False)
def fetch_transcript(video_id: str) -> List[str]:
    api = YouTubeTranscriptApi()
    snippets = api.fetch(video_id, languages=["en"])
    return [s.text for s in snippets]

def build_chunks(transcript: str) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.create_documents([transcript])

@st.cache_resource(show_spinner=False)
def build_or_load_index(video_id: str, docs: List[Document]) -> FAISS:
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    index_path = os.path.join(DATA_DIR, f"faiss_{video_id}")
    if os.path.isdir(index_path):
        try:
            return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
        except Exception:
            pass
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(index_path)
    return vs

def embed_with_retry(build_fn, max_attempts=5, base_sleep=2):
    for attempt in range(max_attempts):
        try:
            return build_fn()
        except Exception as e:
            if "RateLimit" in type(e).__name__ or "429" in str(e):
                sleep = base_sleep * (2 ** attempt)
                st.info(f"Rate limit; retrying in {sleep}s (attempt {attempt+1}/{max_attempts})...")
                time.sleep(sleep)
            else:
                raise
    raise RuntimeError("Failed to build embeddings after retries. Please try later.")

# ----------------------------- Prompt Templates -------------------------------
ANSWER_PROMPT = PromptTemplate(
    template=(
        "You are a helpful assistant. Use ONLY the provided context. "
        "If the answer is not in context, say you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"),
    input_variables=["context", "question"],
)

# ----------------------------- Session State ----------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_video" not in st.session_state:
    st.session_state.current_video = None
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []

# ----------------------------- Header -----------------------------------------
st.title("YouTube RAG Chat")
video_input = st.text_input("Video URL or ID", placeholder="https://youtu.be/XXXXXXXXXXX", key="video_input_top")
btn_cols = st.columns([1,1,6])
with btn_cols[0]:
    start_clicked = st.button("Start", type="primary", use_container_width=True)
with btn_cols[1]:
    clear_chat = st.button("Clear Chat", use_container_width=True)
if clear_chat:
    st.session_state.chat_history = []

# ----------------------------- Video Processing -------------------------------
if start_clicked:
    if not OPENAI_API_KEY:
        st.error("Missing OPENAI_API_KEY in .env.")
    elif not video_input.strip():
        st.warning("Provide a video URL or ID.")
    else:
        vid = extract_video_id(video_input)
        if st.session_state.current_video == vid and st.session_state.vector_store:
            st.info("Using cached index; ask questions below.")
        else:
            with st.spinner("Fetching transcript..."):
                try:
                    lines = fetch_transcript(vid)
                except Exception as e:
                    st.error(f"Transcript fetch failed: {e}")
                    lines = []
            if not lines:
                st.error("No transcript or English captions unavailable.")
            else:
                transcript_text = " ".join(lines)
                with st.spinner("Chunking transcript..."):
                    docs = build_chunks(transcript_text)
                st.session_state.current_video = vid
                st.session_state.all_chunks = docs
                with st.spinner("Building / Loading FAISS index..."):
                    def builder():
                        return build_or_load_index(vid, docs)
                    try:
                        vs = embed_with_retry(builder)
                    except RuntimeError as e:
                        st.error(str(e))
                        vs = None
                    st.session_state.vector_store = vs
                if st.session_state.vector_store:
                    st.success(f"Index ready for {vid} - {len(docs)} chunks")

# ----------------------------- Query Input ------------------------------------
st.markdown("---")
st.subheader("Ask a Question")
with st.form("chat_form", clear_on_submit=True):
    question = st.text_input("Ask anything about this video", placeholder="Type your question and press Send", label_visibility="collapsed")
    submitted = st.form_submit_button("Send", type="primary")

# ----------------------------- Process Question -------------------------------
if submitted and question.strip():
    if not st.session_state.vector_store:
        st.error("Build the index first (Start).")
    else:
        # Add user message and temporary "generating" assistant message
        st.session_state.chat_history.append(("user", question, []))
        st.session_state.chat_history.append(("assistant", "Generating response...", []))
        
        # Fetch and generate
        retriever = st.session_state.vector_store.as_retriever(search_type="similarity", search_kwargs={"k": RETRIEVER_K})
        docs = retriever.invoke(question)
        context_text = "\n\n".join(d.page_content for d in docs)
        llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2)
        prompt_obj = ANSWER_PROMPT.invoke({"context": context_text, "question": question})
        try:
            answer = llm.invoke(prompt_obj)
            sources = [d.page_content[:250] + ("..." if len(d.page_content) > 250 else "") for d in docs]
            # Replace the "generating" message with actual answer
            st.session_state.chat_history[-1] = ("assistant", answer.content, sources)
        except Exception as e:
            st.session_state.chat_history[-1] = ("assistant", f"Error: {e}", [])

# ----------------------------- Render Responses (Newest First) ----------------
st.markdown("---")
st.subheader("Responses")
for i in range(len(st.session_state.chat_history) - 1, -1, -2):
    if i >= 1:
        user_role, user_text, _ = st.session_state.chat_history[i-1]
        asst_role, asst_text, asst_sources = st.session_state.chat_history[i]
        if user_role == "user" and asst_role == "assistant":
            st.markdown(f"<div class='chat-bubble-user'><strong>You:</strong> {user_text}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='chat-bubble-assistant'><strong>Assistant:</strong><br>{asst_text}</div>", unsafe_allow_html=True)
            if asst_sources:
                with st.expander("Sources"):
                    for idx, s_txt in enumerate(asst_sources, 1):
                        st.markdown(f"<div class='source-box'><strong>Chunk {idx}</strong><br>{s_txt}</div>", unsafe_allow_html=True)
    elif i == 0:
        # Handle orphan user message (no response yet)
        role, text, _ = st.session_state.chat_history[0]
        if role == "user":
            st.markdown(f"<div class='chat-bubble-user'><strong>You:</strong> {text}</div>", unsafe_allow_html=True)

# ----------------------------- Footer -----------------------------------------
st.markdown("---")
st.caption("RAG YouTube Chat - OpenAI Embeddings - FAISS - LangChain")
