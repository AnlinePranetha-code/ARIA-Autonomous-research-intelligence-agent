
"""
ARIA - Autonomous Research Intelligence Assistant
Streamlit front end, styled from the Stitch designs.

Run from the project root (next to backend/, config.py and aria_logo.png):
    streamlit run app.py
"""

import base64
import html
import io
import json
import re
import shutil
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageChops

from config import RRF_K
from backend.answer_generator import AnswerGenerator
from backend.embeddings import generate_embeddings, generate_query_embedding
from backend.evidence_formatter import format_evidence
from backend.orchestrator import ARIAOrchestrator
from backend.pdf_loader import load_pdf
from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.summary_cache import load_summary, save_summary
from backend.text_chunker import create_chunks
from backend.vector_store import add_chunks, get_vector_collection

st.set_page_config(
    page_title="ARIA | Research Chat",
    page_icon="🔬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Fixed settings (not shown to the user)
# ---------------------------------------------------------------------------

TOP_K = 5
MAX_DISTANCE = 1.2  # squared-L2 distance in Chroma; lower means closer
NOT_FOUND = "Not found in your papers."
BOT = "🔬"
ICONS = {"success": "✅", "info": "ℹ️", "error": "⚠️"}
FULL_NAME = "Autonomous Research Intelligence Assistant"

# Paths are anchored to this file, so the app finds its logo and data
# no matter which folder Streamlit is started from.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INCOMING_DIR = UPLOAD_DIR / "_incoming"
EXPORT_DIR = DATA_DIR / "exports"
HISTORY_FILE = DATA_DIR / "chat_history.json"
for folder in (UPLOAD_DIR, EXPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)


def find_logo():
    """Use aria_logo.png, or any aria_logo.* file, from the app folder."""
    candidates = [BASE_DIR / "aria_logo.png", *sorted(BASE_DIR.glob("aria_logo.*"))]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


LOGO_PATH = find_logo()


@lru_cache(maxsize=1)
def logo_data_uri():
    """Crop the logo to its icon so it fills the badge, and return it as a data URI.

    The source PNG is a white square with a small icon in the middle, so the
    icon is cropped out (the original file is left untouched).
    """
    im = Image.open(LOGO_PATH).convert("RGB")
    bg = im.getpixel((0, 0))
    diff = ImageChops.difference(im, Image.new("RGB", im.size, bg))
    diff = diff.convert("L").point(lambda p: 255 if p > 12 else 0)
    left, top, right, bottom = diff.getbbox() or (0, 0, im.width, im.height)
    cx, cy = (left + right) // 2, (top + bottom) // 2
    half = max(right - left, bottom - top) // 2
    half = int(half * 1.08)  # a little breathing room around the icon
    half = min(half, cx, cy, im.width - cx, im.height - cy)
    icon = im.crop((cx - half, cy - half, cx + half, cy + half))
    icon = icon.resize((224, 224), Image.LANCZOS)
    buffer = io.BytesIO()
    icon.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Red+Hat+Text:wght@600;700&family=Instrument+Sans:wght@400;500;600&family=Red+Hat+Mono&family=Material+Symbols+Outlined&display=swap');

:root {
  --primary: #14532D; --primary-hover: #0F3F22; --primary-tint: #E3EFE7;
  --sidebar: #06190F; --sidebar-surface: #0E291B; --sidebar-border: #173F2D;
  --sidebar-muted: #9BB8A7; --on-sidebar: #E8F3EC;
  --history: #173F2D; --history-border: #21573F; --history-hover: #1F4E39;
  --history-muted: #A5C4B3; --on-history: #E8F3EC;
  --main-bg: #EEF3EF; --surface: #FFFFFF; --surface-subtle: #F6FAF7;
  --on-surface: #0F2E22; --on-surface-muted: #42594E;
  --outline: #C2C8C4; --outline-subtle: #DFE4E0;
}

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; }
header[data-testid="stHeader"] { background: var(--main-bg); }
.stApp { background: var(--main-bg); color: var(--on-surface); font-family: 'Instrument Sans', sans-serif; font-size: 17px; }
.stApp p, .stApp label, .stApp textarea, .stApp button { font-family: 'Instrument Sans', sans-serif; }
h1, h2, h3, h4 { font-family: 'Red Hat Text', sans-serif; }

/* Logo */
.brand-logo { display: block; width: 96px; height: 96px; box-sizing: border-box; padding: 12px;
              background: #FFFFFF; border: 1px solid var(--outline-subtle); border-radius: 20px;
              box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06); object-fit: contain;
              margin: 8px auto 16px; }
.brand-logo.small { width: 84px; height: 84px; margin: 0 auto 12px; border-radius: 18px; }
.brand-logo.side { width: 60px; height: 60px; padding: 8px; border-radius: 16px;
                   margin: 0 0 16px 0; }

/* Brand */
.brand-name { font-family: 'Red Hat Text', sans-serif; font-weight: 700; text-align: center;
              color: var(--on-surface); line-height: 1.1; }
.brand-name.hero { font-size: 44px; letter-spacing: 11px; padding-left: 11px; margin-top: 8px; }
.brand-name.small { font-size: 26px; letter-spacing: 6px; padding-left: 6px; }
.brand-name.side { font-size: 26px; letter-spacing: 6px; text-align: left; color: var(--on-sidebar); }
.brand-full { font-family: 'Instrument Sans', sans-serif; text-align: center; color: var(--on-surface-muted);
              font-size: 18px; line-height: 28px; margin-top: 8px; }
.brand-full.hero { margin-bottom: 36px; }
.brand-full.small { font-size: 16px; line-height: 24px; }
.brand-full.side { font-size: 15px; line-height: 22px; text-align: left; color: var(--sidebar-muted); margin-top: 2px; }
.empty-text { text-align: center; color: var(--on-surface); font-size: 20px; line-height: 32px;
              margin: 20px auto 0; }

/* Start screen */
.block-container:has(#start-screen) { max-width: 700px; padding-top: 3rem; padding-bottom: 4rem; }
[data-testid="stFileUploaderDropzone"] {
  min-height: 384px; background: var(--surface); border: 2px dashed var(--outline) !important;
  border-radius: 24px; padding: 32px; display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: 16px; transition: border-color 120ms ease-out;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--primary) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { display: flex; flex-direction: column; align-items: center; gap: 8px; }
[data-testid="stFileUploaderDropzoneInstructions"] > * { display: none !important; }
[data-testid="stFileUploaderDropzoneInstructions"]::before {
  content: "\\e2c6"; font-family: 'Material Symbols Outlined'; font-size: 30px; line-height: 56px;
  width: 56px; height: 56px; border-radius: 9999px; background: var(--primary-tint);
  color: var(--primary); text-align: center;
}
[data-testid="stFileUploaderDropzoneInstructions"]::after {
  content: "Drag and drop your research PDFs here"; font-family: 'Red Hat Text', sans-serif;
  font-size: 19px; font-weight: 600; color: var(--on-surface);
}
[data-testid="stFileUploaderDropzone"]::after {
  content: "Upload one or multiple academic papers in PDF format"; font-size: 15px; color: var(--on-surface-muted);
}
[data-testid="stFileUploaderDropzone"] button {
  background: var(--surface); color: var(--on-surface); border: 1px solid var(--outline-subtle);
  border-radius: 4px; padding: 10px 20px; font-size: 15px; font-weight: 500;
}
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--primary-tint); }

/* Buttons */
[data-testid="stBaseButton-primary"] {
  background: var(--primary) !important; border: none !important; border-radius: 12px !important;
  padding: 16px 24px !important; box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
}
[data-testid="stBaseButton-primary"]:hover { background: var(--primary-hover) !important; }
[data-testid="stBaseButton-primary"] p { color: #FFFFFF !important; font-weight: 600; font-size: 17px; }

/* Chat screen */
.block-container:has(#chat-screen) { max-width: 100%; padding-top: 1rem; padding-left: 2rem; padding-right: 2rem; }
[data-testid="stPopover"] button {
  background: var(--surface); border: 1px solid var(--outline-subtle); border-radius: 4px;
  color: var(--on-surface); font-size: 15px; font-weight: 500;
}
[data-testid="stPopover"] button:hover { background: var(--primary-tint); }

[data-testid="stChatMessage"] {
  background: var(--surface); border-radius: 12px; padding: 24px; margin: 12px auto;
  max-width: 48rem; box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06);
}
[data-testid="stChatMessageAvatarAssistant"], [data-testid="chatAvatarIcon-assistant"] { display: none !important; }
[data-testid="stChatMessage"] :is(p, li, h1, h2, h3, h4, blockquote, strong, em) { color: var(--on-surface); }
[data-testid="stChatMessage"] p { font-size: 17px; line-height: 28px; }

.user-row { display: flex; justify-content: flex-end; max-width: 48rem; margin: 12px auto; }
.user-bubble {
  background: var(--primary); color: #FFFFFF; padding: 14px 20px; border-radius: 12px 12px 4px 12px;
  max-width: 36rem; white-space: pre-wrap; line-height: 28px; font-size: 17px;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
}

[data-testid="stExpander"] { border: none !important; background: transparent !important; box-shadow: none !important; }
[data-testid="stExpander"] summary p { color: var(--primary); font-weight: 600; font-size: 15px; }
[data-testid="stExpander"] details { border: 1px solid var(--outline-subtle) !important; border-radius: 6px; background: var(--surface-subtle); }

[data-testid="stDownloadButton"] button {
  background: transparent !important; border: none !important; box-shadow: none !important;
  color: var(--on-surface-muted) !important; font-size: 15px; font-weight: 500; padding-left: 0;
}
[data-testid="stDownloadButton"] button:hover { color: var(--on-surface) !important; }

[data-testid="stChatInput"] {
  max-width: 48rem; margin: 0 auto; background: var(--surface) !important;
  border: 1px solid var(--outline-subtle) !important; border-radius: 12px !important;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06);
}
[data-testid="stChatInput"]:focus-within { border-color: var(--primary) !important; }
[data-testid="stChatInput"] textarea { font-family: 'Instrument Sans', sans-serif; font-size: 17px; }
[data-testid="stChatInputSubmitButton"] { background: var(--primary) !important; color: #FFFFFF !important; border-radius: 6px !important; }
[data-testid="stBottom"] { background: var(--main-bg) !important; }

/* Left panel: very dark green */
[data-testid="stSidebar"] { background: var(--sidebar) !important; border-right: 1px solid var(--sidebar-border); }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label { color: var(--on-sidebar); }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
  background: var(--primary); border: none; border-radius: 12px; padding: 12px 16px;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover { background: var(--primary-hover); }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p { color: #FFFFFF; font-weight: 600; font-size: 17px; }
.side-head { font-size: 14px; letter-spacing: 0.8px; font-weight: 600; text-transform: uppercase;
             color: var(--sidebar-muted); margin: 24px 0 12px; }
.paper-card { background: var(--sidebar-surface); border: 1px solid var(--sidebar-border);
              border-radius: 12px; padding: 16px; margin-bottom: 10px; }
.paper-card .t { font-family: 'Instrument Sans', sans-serif; font-size: 17px; font-weight: 600;
                 line-height: 24px; color: var(--on-sidebar); margin: 0; }
.paper-card .m { font-family: 'Red Hat Mono', monospace; font-size: 14px; color: var(--sidebar-muted);
                 margin: 8px 0 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.paper-card .r { display: flex; justify-content: space-between; font-family: 'Red Hat Mono', monospace;
                 font-size: 14px; color: var(--sidebar-muted); margin-top: 6px; }
.side-foot { display: flex; justify-content: space-between; font-family: 'Red Hat Mono', monospace;
             font-size: 14px; color: var(--sidebar-muted); border-top: 1px solid var(--sidebar-border);
             padding-top: 12px; margin-top: 16px; }

/* Right panel: lighter than the left panel, full height */
div[data-testid="stColumn"]:has(#history-panel) {
  position: sticky; top: 4.5rem; height: calc(100vh - 5.5rem); overflow-y: auto;
  background: var(--history); border: 1px solid var(--history-border); border-radius: 20px;
  padding: 24px 16px; align-self: flex-start;
}
div[data-testid="stColumn"]:has(#history-panel) h4 { color: var(--on-history); font-size: 20px; font-weight: 600; margin-top: 0; }
div[data-testid="stColumn"]:has(#history-panel) [data-testid="stBaseButton-tertiary"] {
  display: flex; justify-content: flex-start; border-radius: 8px; color: var(--history-muted);
  width: 100%;
}
div[data-testid="stColumn"]:has(#history-panel) [data-testid="stBaseButton-tertiary"] > div {
  justify-content: flex-start !important; width: 100%;
}
div[data-testid="stColumn"]:has(#history-panel) [data-testid="stBaseButton-tertiary"] p {
  color: var(--history-muted); font-size: 16px; text-align: left !important; width: 100%;
}
div[data-testid="stColumn"]:has(#history-panel) [data-testid="stBaseButton-tertiary"]:hover { background: var(--history-hover); }
div[data-testid="stColumn"]:has(#history-panel) [data-testid="stBaseButton-tertiary"]:hover p { color: var(--on-history); }
</style>
"""


# ---------------------------------------------------------------------------
# Storage for research sessions (saved to data/chat_history.json)
# ---------------------------------------------------------------------------

def new_id():
    return uuid.uuid4().hex[:10]


def load_history():
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_history():
    HISTORY_FILE.write_text(
        json.dumps(st.session_state.sessions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def init_state():
    if "sessions" not in st.session_state:
        st.session_state.sessions = load_history()
    st.session_state.setdefault("active_id", None)
    st.session_state.setdefault("uploader_round", 0)
    st.session_state.setdefault("flash", [])


def active_session():
    return next(
        (s for s in st.session_state.sessions if s["id"] == st.session_state.active_id),
        None,
    )


def new_research(doc_ids, title):
    session = {
        "id": new_id(),
        "title": title.strip()[:60] or "New research",
        "doc_ids": list(doc_ids),
        "messages": [],
    }
    st.session_state.sessions.insert(0, session)
    st.session_state.active_id = session["id"]
    save_history()
    return session


def post(session, role, **fields):
    session["messages"].append({"id": new_id(), "role": role, **fields})
    save_history()


# ---------------------------------------------------------------------------
# Backend resources
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Starting ARIA...")
def get_orchestrator():
    return ARIAOrchestrator()


def load_chunks(doc_ids):
    data = get_vector_collection().get(
        where={"document_id": {"$in": list(doc_ids)}},
        include=["documents", "metadatas"],
    )
    chunks = []
    for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        chunks.append({
            "chunk_id": chunk_id,
            "document_id": meta["document_id"],
            "document_name": meta["document_name"],
            "document_title": meta["document_title"],
            "page_number": meta["page_number"],
            "chunk_index": meta["chunk_index"],
            "text": text,
        })
    return chunks


class ResearchRetriever:
    """
    Hybrid search (BM25 + dense + RRF) limited to the papers in one research.
    The shared vector store holds every paper, so the dense search is filtered
    to this research's document IDs.
    """

    def __init__(self, chunks):
        self.chunks = chunks
        self.doc_ids = sorted({c["document_id"] for c in chunks})
        self.bm25 = BM25Retriever()
        self.bm25.index_chunks(chunks)
        self.collection = get_vector_collection()

    def _dense(self, query, n):
        n = min(n, len(self.chunks))
        if n <= 0:
            return []
        result = self.collection.query(
            query_embeddings=[generate_query_embedding(query).tolist()],
            n_results=n,
            where={"document_id": {"$in": self.doc_ids}},
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        ):
            hits.append({
                "chunk_id": chunk_id,
                "document_id": meta["document_id"],
                "document_name": meta["document_name"],
                "document_title": meta["document_title"],
                "page_number": meta["page_number"],
                "chunk_index": meta["chunk_index"],
                "text": text,
                "dense_distance": float(distance),
            })
        return hits

    def nearest_distance(self, query):
        hits = self._dense(query, 1)
        return hits[0]["dense_distance"] if hits else None

    def search(self, query, top_k=TOP_K):
        bm25_hits = self.bm25.search(query, top_k=top_k * 2)
        dense_hits = self._dense(query, top_k * 2)
        return reciprocal_rank_fusion(bm25_hits, dense_hits, top_k=top_k, rrf_k=RRF_K)


@st.cache_resource(show_spinner="Preparing search...")
def get_research_retriever(doc_key):
    chunks = load_chunks(doc_key)
    return ResearchRetriever(chunks) if chunks else None


# ---------------------------------------------------------------------------
# Library: indexing papers
# ---------------------------------------------------------------------------

def pdf_path_for(doc):
    return UPLOAD_DIR / doc["document_id"] / doc["document_name"]


def document_has_chunks(document_id):
    found = get_vector_collection().get(where={"document_id": document_id}, limit=1)
    return len(found["ids"]) > 0


def index_pdf(orchestrator, uploaded_file):
    """Register a PDF in the library, embed it if needed. Returns (doc, status)."""
    raw_bytes = uploaded_file.getvalue()

    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    incoming = INCOMING_DIR / uploaded_file.name
    incoming.write_bytes(raw_bytes)
    try:
        result = orchestrator.register_document(incoming)
    finally:
        incoming.unlink(missing_ok=True)

    doc = result["document"]
    target = pdf_path_for(doc)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw_bytes)

    if not document_has_chunks(doc["document_id"]):
        chunks = create_chunks(doc)
        if not chunks:
            raise ValueError("No text could be extracted from this PDF.")
        add_chunks(chunks, generate_embeddings([c["text"] for c in chunks]))

    return doc, result["library_status"]


def index_many(orchestrator, files):
    ids, messages = [], []
    with st.spinner("Reading and embedding papers..."):
        for uploaded in files:
            try:
                doc, status = index_pdf(orchestrator, uploaded)
                ids.append(doc["document_id"])
                if status == "already_exists":
                    messages.append(("info", f"{uploaded.name} was already in the library."))
                else:
                    messages.append(("success", f"Added {uploaded.name}."))
            except Exception as error:
                messages.append(("error", f"{uploaded.name} could not be added: {error}"))
    return ids, messages


def export_copy(report_path):
    target = EXPORT_DIR / f"{new_id()}_{Path(report_path).name}"
    shutil.copy(report_path, target)
    return target


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def build_document(doc):
    """Use the original PDF if it still exists, otherwise rebuild the text from stored chunks."""
    pdf_file = pdf_path_for(doc)
    if pdf_file.exists():
        return load_pdf(pdf_file)

    data = get_vector_collection().get(
        where={"document_id": doc["document_id"]},
        include=["documents", "metadatas"],
    )
    pages = {}
    for text, meta in zip(data["documents"], data["metadatas"]):
        pages.setdefault(meta["page_number"], []).append((meta["chunk_index"], text))
    if not pages:
        raise ValueError("No stored text was found for this paper.")

    page_list = []
    for number in sorted(pages):
        text = " ".join(t for _, t in sorted(pages[number]))
        page_list.append({"page_number": number, "text": text, "character_count": len(text)})

    return {
        "document_id": doc["document_id"],
        "document_name": doc["document_name"],
        "document_title": doc["document_title"],
        "document_author": "Unknown",
        "total_pages": doc["total_pages"],
        "extracted_pages": len(page_list),
        "total_characters": sum(p["character_count"] for p in page_list),
        "pages": page_list,
    }


def ensure_summary(orchestrator, doc):
    cached = load_summary(doc["document_name"])
    if cached:
        return cached
    summary = orchestrator.summarizer.summarize_document(build_document(doc))
    save_summary(summary)
    return summary


# ---------------------------------------------------------------------------
# Sentence-level evidence
# ---------------------------------------------------------------------------

SPLIT = re.compile(r"(?<=[.!?])\s+")
CITE = re.compile(r"\s*\[\d+\]")


def split_sentences(text, min_len=30):
    flat = " ".join(text.split())
    parts = [p.strip() for p in SPLIT.split(flat) if p.strip()]
    long_parts = [p for p in parts if len(p) >= min_len]
    return long_parts or parts


def claim_for(answer, label, fallback):
    """The answer sentence(s) that carry the citation [label]."""
    flat = " ".join(answer.split())
    claims = [CITE.sub("", s).strip() for s in SPLIT.split(flat) if f"[{label}]" in s]
    claim = " ".join(c for c in claims if c)
    return claim or fallback


def best_sentence(claim, passage):
    """The sentence in the passage most similar to the claim it supports."""
    candidates = split_sentences(passage)
    if not candidates:
        return " ".join(passage.split())[:300]
    if len(candidates) == 1:
        return candidates[0]
    vectors = generate_embeddings(candidates + [claim])
    scores = vectors[:-1] @ vectors[-1]
    return candidates[int(np.argmax(scores))]


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------

def answer_question(retriever, question):
    nearest = retriever.nearest_distance(question)
    if nearest is None or nearest > MAX_DISTANCE:
        return {"found": False, "answer": NOT_FOUND, "sources": []}

    result = AnswerGenerator(retriever).generate_answer(question, top_k=TOP_K)
    passages = result["evidence"]
    if not passages:
        return {"found": False, "answer": NOT_FOUND, "sources": []}

    formatted = format_evidence(result["answer"], passages)
    answer_text = formatted["answer"]
    cited = formatted["valid_citations"] or list(range(1, len(passages) + 1))

    sources = []
    for number in cited:
        chunk = passages[number - 1]
        claim = claim_for(answer_text, number, fallback=question)
        sources.append({
            "label": number,
            "document_name": chunk["document_name"],
            "document_title": chunk["document_title"],
            "page": chunk["page_number"],
            "passage": chunk["chunk_index"] + 1,
            "sentence": best_sentence(claim, chunk["text"]),
        })
    return {"found": True, "answer": answer_text, "sources": sources}


def export_answer_pdf(orchestrator, question, answer):
    lines = [
        f"[{s['label']}] {s['document_title']}, page {s['page']}, "
        f"passage {s['passage']}: \"{s['sentence']}\""
        for s in answer["sources"]
    ]
    sections = {
        "Question": question,
        "Answer": answer["answer"],
        "Evidence": "\n".join(lines) or "No evidence passages.",
    }
    papers = "; ".join(sorted({s["document_title"] for s in answer["sources"]})) or "None"
    path = orchestrator.report_generator.generate_report(
        title="Research Answer",
        sections=sections,
        filename=f"answer_{new_id()}.pdf",
        metadata={"Papers": papers},
    )
    return str(Path(path).resolve())


def handle_question(text, session, retriever, orchestrator):
    if retriever is None:
        post(session, "assistant", type="text", content="This research has no indexed papers yet.")
        return
    with st.spinner("Searching..."):
        try:
            answer = answer_question(retriever, text)
        except Exception as error:
            answer = {"found": False, "answer": f"ARIA could not answer that right now: {error}", "sources": []}

    pdf = None
    if answer["found"]:
        try:
            pdf = export_answer_pdf(orchestrator, text, answer)
        except Exception:
            pdf = None
    post(session, "assistant", type="answer", answer=answer, pdf_path=pdf)


# ---------------------------------------------------------------------------
# Chat commands: "summarize <paper>" and "compare <paper> and <paper>"
# ---------------------------------------------------------------------------

STOP = {
    "summarize", "summarise", "summary", "compare", "comparison", "paper", "papers",
    "the", "and", "with", "of", "for", "a", "an", "please", "give", "me", "to", "in",
    "on", "about", "between", "vs", "versus", "research", "pdf", "its", "this", "that",
    "what", "how", "is", "are", "do", "does", "can", "you", "make", "write",
}


def tokens(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 2 and w not in STOP}


def paper_tokens(doc):
    return tokens(doc["document_title"]) | tokens(Path(doc["document_name"]).stem)


def rank_papers(text, docs):
    wanted = tokens(text)
    scored = [(len(wanted & paper_tokens(d)), d) for d in docs]
    return sorted([p for p in scored if p[0] > 0], key=lambda p: -p[0])


def detect_intent(text):
    lowered = text.lower()
    if re.search(r"\b(compare|comparison|versus|vs)\b", lowered):
        return "compare"
    if re.search(r"\bsummar", lowered):
        return "summary"
    return "question"


def ask_which(session, docs, compare=False):
    titles = "\n".join(f"- {d['document_title']}" for d in docs)
    wording = ("Name the two papers you want to compare." if compare
               else "Which paper should I summarize? Name it in your message.")
    post(session, "assistant", type="text", content=f"{wording}\n\n{titles}")


def run_summary(orchestrator, session, doc):
    with st.spinner(f"Summarizing {doc['document_title']}..."):
        try:
            summary = ensure_summary(orchestrator, doc)
            report = orchestrator.generate_summary_report(summary)
            post(
                session, "assistant", type="report",
                content=f"**Summary: {doc['document_title']}**\n\n{summary['summary']}",
                pdf_path=str(export_copy(report)),
                pdf_name=f"{Path(doc['document_name']).stem}_summary.pdf",
            )
        except Exception as error:
            post(session, "assistant", type="text", content=f"Could not summarize this paper: {error}")


def run_compare(orchestrator, session, docs):
    with st.spinner("Comparing papers..."):
        try:
            for doc in docs:
                ensure_summary(orchestrator, doc)
            names = [d["document_name"] for d in docs]
            comparison = orchestrator.compare_documents(names)
            report = orchestrator.generate_comparison_report(comparison)
            post(
                session, "assistant", type="report",
                content=comparison["comparison"],
                pdf_path=str(export_copy(report)),
                pdf_name="ARIA_comparison.pdf",
            )
        except Exception as error:
            post(session, "assistant", type="text", content=f"Could not compare the papers: {error}")


def handle_message(text, session, orchestrator, docs, retriever):
    post(session, "user", content=text)

    intent = detect_intent(text)
    if intent == "question":
        handle_question(text, session, retriever, orchestrator)
        return

    ranked = rank_papers(text, docs)
    if not ranked and len(docs) == 1:
        ranked = [(1, docs[0])]

    if intent == "summary":
        if not ranked:
            ask_which(session, docs)
            return
        top_score = ranked[0][0]
        top = [d for score, d in ranked if score == top_score]
        if len(top) != 1:
            ask_which(session, top)
            return
        run_summary(orchestrator, session, top[0])
        return

    top_score = ranked[0][0] if ranked else 0
    chosen = [d for score, d in ranked if score * 2 >= top_score]
    if len(chosen) < 2:
        ask_which(session, docs, compare=True)
        return
    run_compare(orchestrator, session, chosen)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def shorten(text, limit=500):
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


def render_brand(style="hero"):
    """style: 'hero' (upload screen), 'small' (empty chat) or 'side' (left panel)."""
    if LOGO_PATH is not None:
        st.markdown(
            f"<img class='brand-logo {style}' src='{logo_data_uri()}' alt='ARIA logo'>",
            unsafe_allow_html=True,
        )
    st.markdown(f"<div class='brand-name {style}'>ARIA</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='brand-full {style}'>{FULL_NAME}</div>", unsafe_allow_html=True)


def format_added(value):
    try:
        return datetime.fromisoformat(str(value)).strftime("%b %d, %Y")
    except ValueError:
        return str(value)[:10]


def paper_card_html(doc):
    title = html.escape(doc["document_title"])
    name = html.escape(doc["document_name"])
    pages = doc.get("total_pages", "?")
    added = format_added(doc.get("added_at", ""))
    return (
        f'<article class="paper-card"><h3 class="t">{title}</h3>'
        f'<p class="m">{name}</p>'
        f'<div class="r"><span>{pages} pages</span><span>{added}</span></div></article>'
    )


def render_user(text):
    st.markdown(
        f'<div class="user-row"><div class="user-bubble">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def render_answer(message):
    answer = message["answer"]
    with st.chat_message("assistant", avatar=BOT):
        st.markdown(answer["answer"])

        if answer["found"] and answer["sources"]:
            with st.expander(f"Sources ({len(answer['sources'])})"):
                for source in answer["sources"]:
                    st.markdown(
                        f"**[{source['label']}] {source['document_title']}** · "
                        f"page {source['page']} · passage {source['passage']}"
                    )
                    st.caption(source["document_name"])
                    sentence = source.get("sentence") or shorten(source.get("text", ""))
                    st.markdown(f"> {sentence}")

        pdf = message.get("pdf_path")
        if answer["found"] and pdf and Path(pdf).exists():
            st.download_button(
                "Download answer as PDF",
                data=Path(pdf).read_bytes(),
                file_name="ARIA_answer.pdf",
                mime="application/pdf",
                key=f"dl_{message['id']}",
            )


def render_message(message):
    if message["role"] == "user":
        render_user(message["content"])
        return
    if message["type"] == "answer":
        render_answer(message)
        return

    with st.chat_message("assistant", avatar=BOT):
        st.markdown(message["content"])
        if message["type"] == "report":
            pdf = Path(message["pdf_path"])
            if pdf.exists():
                st.download_button(
                    f"Download {message['pdf_name']}",
                    data=pdf.read_bytes(),
                    file_name=message["pdf_name"],
                    mime="application/pdf",
                    key=f"dl_{message['id']}",
                )


def render_start(orchestrator):
    st.markdown("<div id='start-screen'></div>", unsafe_allow_html=True)
    render_brand("hero")
    files = st.file_uploader(
        "Upload research papers",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"start_uploader_{st.session_state.uploader_round}",
        label_visibility="collapsed",
    )
    if st.button("Start research", type="primary", disabled=not files,
                 use_container_width=True, key="start_btn"):
        ids, messages = index_many(orchestrator, files)
        st.session_state.flash.extend(messages)
        if ids:
            title = ", ".join(Path(f.name).stem for f in files)
            new_research(ids, title)
        st.session_state.uploader_round += 1
        st.rerun()


def render_add_papers(orchestrator, session):
    with st.popover("📎 Add papers"):
        files = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"add_uploader_{st.session_state.uploader_round}",
        )
        if st.button("Add", disabled=not files, key="add_btn"):
            ids, messages = index_many(orchestrator, files)
            for doc_id in ids:
                if doc_id not in session["doc_ids"]:
                    session["doc_ids"].append(doc_id)
            save_history()
            st.session_state.flash.extend(messages)
            st.session_state.uploader_round += 1
            st.rerun()


def render_sidebar(session, docs):
    with st.sidebar:
        render_brand("side")
        if st.button("+ New research", use_container_width=True, key="new_btn"):
            st.session_state.active_id = None
            st.rerun()
        st.markdown("<div class='side-head'>Papers in this research</div>", unsafe_allow_html=True)
        for doc in docs:
            st.markdown(paper_card_html(doc), unsafe_allow_html=True)
        total_pages = sum(int(d.get("total_pages") or 0) for d in docs)
        st.markdown(
            f"<div class='side-foot'><span>{len(docs)} PDFs indexed</span>"
            f"<span>{total_pages} pages</span></div>",
            unsafe_allow_html=True,
        )


def render_history():
    st.markdown("#### History")
    sessions = st.session_state.sessions
    if not sessions:
        st.caption("Your past research will appear here.")
        return

    active = st.session_state.active_id
    for session in list(sessions):
        open_col, delete_col = st.columns([6, 1])
        with open_col:
            label = ("● " if session["id"] == active else "") + session["title"]
            if st.button(label, key=f"open_{session['id']}", type="tertiary",
                         use_container_width=True):
                st.session_state.active_id = session["id"]
                st.rerun()
        with delete_col:
            if st.button("🗑", key=f"del_{session['id']}", type="tertiary",
                         help="Delete this research"):
                sessions.remove(session)
                if session["id"] == active:
                    st.session_state.active_id = None
                save_history()
                st.rerun()


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    orchestrator = get_orchestrator()

    for kind, message in st.session_state.flash:
        st.toast(message, icon=ICONS.get(kind))
    st.session_state.flash = []

    library = {d["document_id"]: d for d in orchestrator.library.list_documents()}
    for session in st.session_state.sessions:
        session.setdefault("doc_ids", list(library))  # older chats: all papers

    session = active_session()
    if session is None:
        render_start(orchestrator)
        return

    docs = [library[i] for i in session["doc_ids"] if i in library]
    retriever = get_research_retriever(tuple(sorted(d["document_id"] for d in docs))) if docs else None

    render_sidebar(session, docs)
    prompt = st.chat_input("Ask ARIA")

    chat_col, history_col = st.columns([4, 1.2], gap="large")
    with history_col:
        st.markdown('<div id="history-panel"></div>', unsafe_allow_html=True)
        render_history()

    with chat_col:
        st.markdown("<div id='chat-screen'></div>", unsafe_allow_html=True)
        render_add_papers(orchestrator, session)
        if prompt and prompt.strip():
            handle_message(prompt.strip(), session, orchestrator, docs, retriever)
        if not session["messages"]:
            _, middle, _ = st.columns([1, 3, 1])
            with middle:
                render_brand("small")
                count = len(docs)
                noun = "paper" if count == 1 else "papers"
                st.markdown(
                    f"<div class='empty-text'>Hi there, welcome! I'm ARIA, and I have "
                    f"{count} {noun} ready for this research.<br>How can I help you today?</div>",
                    unsafe_allow_html=True,
                )
        for message in session["messages"]:
            render_message(message)


main()