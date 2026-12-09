"""
app.py

Streamlit User Interface for the Multimodal & Multi-Document RAG-Based AI Learning Assistant.
Combines Multi-Document RAG Chatbot, Conversation-Aware Retrieval, FAISS + Reranking,
Document Summarization, Core Topic Extraction, and MCQ Quiz Generation.
"""

import hashlib
import html
import json
import os
import re
import streamlit as st
from typing import Any, Dict, List, Optional

from utils.config import (
    get_api_key,
    DEFAULT_WINDOW_TOKENS,
    DEFAULT_WINDOW_OVERLAP_TOKENS,
    DEFAULT_TOP_K,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL
)
from utils.gemini_client import classify_error, friendly_message
from services.document_processor import process_document_with_report
from services.chunking import MAX_WINDOW_TOKENS, chunk_document
from services.embedding_service import EmbeddingService
from services.vector_store import FAISSVectorStore
from services.rag_service import RAGService
from services.summary_service import generate_document_summary
from services.topic_service import extract_core_topics
from services.quiz_service import generate_quiz_questions, grade_user_answer


# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="Multimodal Multi-Document RAG Assistant",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .stCard {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 1.2rem;
        border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }
    .badge-topic {
        background-color: #E0F2FE;
        color: #0369A1;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .badge-keyword {
        background-color: #F1F5F9;
        color: #475569;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        display: inline-block;
        margin-right: 4px;
        margin-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)


# --- Session State Initialization ---
def init_session_state():
    """Initialize state variables across re-renders."""
    defaults = {
        "processed_file_names": [],
        "indexed_modalities": [],
        "pages_data": [],
        "chunks": [],
        "vector_store": None,
        "chat_history": [],
        "summary_data": None,
        "topics_data": None,
        "quiz_questions": None,
        "quiz_submitted": False,
        "quiz_answers": {},
        "extraction_reports": [],
        "extraction_cache": {},
        "index_restored": False,
        "failed_files": [],
        "rag_service": None,
        "rag_service_key": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()


MAX_EXTRACTION_CACHE = 12      # extracted files kept per session so re-processing them needs no API calls
INDEX_DIR = os.environ.get("RAG_INDEX_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "index"))


def _valid_reports(data: Any, chunks: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """
    The saved extraction reports if they are a list of dicts with a string 'source' AND describe exactly the
    documents in the index; otherwise None (the caller rebuilds them from the chunks).
    """
    if not isinstance(data, list) or not data:
        return None
    if not all(isinstance(r, dict) and isinstance(r.get("source"), str) and r["source"].strip()
               and (r.get("document_id") is None or isinstance(r.get("document_id"), str)) for r in data):
        return None      # e.g. a document_id that is a list would even crash building the set below
    indexed = {c.get("document_id") for c in chunks if isinstance(c.get("document_id"), str) and c.get("document_id")}
    if indexed and {r.get("document_id") for r in data} != indexed:
        return None
    return data


def _valid_pages(data: Any, chunks: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """
    The saved sections if they are a non-empty list (when documents are indexed) of dicts with string 'text' AND, when
    the indexed chunks carry document_id values, every section has a document_id of an indexed document and every
    indexed document has at least one section. Indexes without ids (older versions) only get the structural and
    non-empty checks. Otherwise None.
    """
    if not isinstance(data, list):
        return None
    if not all(isinstance(p, dict) and isinstance(p.get("text"), str) and p["text"].strip() for p in data):
        return None
    if chunks and not data:
        return None     # documents are indexed, so an empty section list means the saved data is incomplete
    indexed = {c.get("document_id") for c in chunks if c.get("document_id")}
    if indexed:
        if any(not isinstance(p.get("document_id"), str) or p["document_id"] not in indexed for p in data):
            return None     # every section must name an indexed document (a missing id is unproven)
        if {p["document_id"] for p in data} != indexed:
            return None     # every indexed document must be represented by at least one section
    return data


def _reports_from_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    reports, seen = [], set()
    for c in chunks:
        key = c.get("document_id") or c.get("source")
        if key not in seen:
            seen.add(key)
            reports.append({"source": str(c.get("source", "document")), "modality": c.get("modality", ""),
                            "document_id": c.get("document_id")})
    return reports


def _legacy_sidecar(name: str) -> Any:
    """Reads reports.json or pages.json written by version 6 next to the old flat index files."""
    try:
        with open(os.path.join(INDEX_DIR, name), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def save_index_to_disk():
    """
    Saves the index, extraction reports and sections together as ONE new generation (see FAISSVectorStore.save), so a
    crash can never mix files from two saves. Single-user local use.
    """
    try:
        if st.session_state.vector_store is None:
            try:
                FAISSVectorStore.delete_saved(INDEX_DIR)
            except Exception as exc:
                # kept in the session: the caller usually reruns the page at once, which would hide a plain st.error
                st.session_state.index_error = (
                    f"The saved index could not be deleted ({exc}). It may be restored when the app restarts; "
                    f"delete the folder {INDEX_DIR} by hand.")
            return
        st.session_state.vector_store.save(INDEX_DIR, extras={
            "reports": st.session_state.extraction_reports, "pages": st.session_state.pages_data})
    except Exception as exc:
        st.session_state.index_error = f"The index could not be saved to disk: {exc}"


def restore_index_from_disk():
    """
    Loads the saved index on the first run of a session. The index is required; reports and sections are checked
    record by record: invalid or inconsistent reports are rebuilt from the chunks, invalid sections start empty, and
    a warning says so.
    """
    if st.session_state.index_restored:
        return
    st.session_state.index_restored = True
    if st.session_state.vector_store is not None:
        return
    store = FAISSVectorStore()
    try:
        if not store.load(INDEX_DIR):
            return
    except Exception as exc:
        st.warning(f"A saved index was found but could not be used ({exc}). Please index the documents again.")
        return

    new_layout = store.loaded_generation is not None
    # read reports and sections from the SAME generation that was restored, never from a different save
    raw_reports = FAISSVectorStore.load_extra(INDEX_DIR, "reports", store.loaded_generation) if new_layout else _legacy_sidecar("reports.json")
    raw_pages = FAISSVectorStore.load_extra(INDEX_DIR, "pages", store.loaded_generation) if new_layout else _legacy_sidecar("pages.json")
    notes = []
    try:
        reports = _valid_reports(raw_reports, store.chunks)
    except Exception:
        reports = None
    if reports is None:
        notes.append("extraction reports")
        reports = _reports_from_chunks(store.chunks)
    try:
        pages = _valid_pages(raw_pages, store.chunks)
    except Exception:
        pages = None
    if pages is None:
        notes.append("section list")
        pages = []

    st.session_state.vector_store = store
    st.session_state.chunks = store.chunks
    st.session_state.pages_data = pages
    st.session_state.extraction_reports = reports
    st.session_state.processed_file_names = [r.get("source") for r in reports]
    st.session_state.indexed_modalities = sorted({c.get("modality", "pdf") for c in store.chunks})
    if notes:
        st.warning("Restored the saved index, but the saved " + " and ".join(notes)
                   + " could not be read or did not match the index; search works, the dashboard details are rebuilt or incomplete.")
    if not store.embedding_info:
        st.warning("This saved index does not record which embedding model built it (it was saved by an older version). "
                   "Search is blocked until you re-index the documents with Replace, or explicitly allow unverified "
                   "queries in the sidebar; adding documents to it is not possible.")
    if not notes:
        st.toast("Restored the previously saved index.")


def sticky_checkbox(label: str, key: str, **kwargs) -> bool:
    """
    A checkbox whose choice survives reruns on every Streamlit version. Some versions drop a widget's state when a
    run stops (st.rerun) before reaching it, which would silently untick it; the choice is therefore also kept in
    its own session variable and given back as the widget's starting value.
    """
    memory = f"_choice_{key}"
    value = st.checkbox(label, value=bool(st.session_state.get(memory, False)), key=key, **kwargs)
    st.session_state[memory] = value
    return value


def friendly_error(exc: Exception) -> str:
    """Short, readable text for an exception (Gemini errors get a specific explanation)."""
    kind = classify_error(exc)
    if kind != "unknown":
        return f"{friendly_message(kind)} ({kind})"
    return str(exc) or exc.__class__.__name__


def get_rag_service(key: str) -> RAGService:
    """One RAGService per API key and model pair, kept in the session so clients and caches are reused."""
    cache_key = (key, DEFAULT_EMBEDDING_MODEL, DEFAULT_LLM_MODEL)
    if st.session_state.rag_service is None or st.session_state.rag_service_key != cache_key:
        st.session_state.rag_service = RAGService(
            api_key=key, embedding_model=DEFAULT_EMBEDDING_MODEL, llm_model=DEFAULT_LLM_MODEL
        )
        st.session_state.rag_service_key = cache_key
    return st.session_state.rag_service


def reset_derived_state():
    """Clears everything computed from the indexed documents."""
    st.session_state.chat_history = []
    st.session_state.summary_data = None
    st.session_state.topics_data = None
    st.session_state.quiz_questions = None
    st.session_state.quiz_submitted = False
    st.session_state.quiz_answers = {}


def render_sources(sources: List[Dict[str, Any]], initial_cands: List[Dict[str, Any]] = None, search_query: str = None, original: str = None):
    """Shows the context chunks that were sent to the model; S1, S2 match the [S#] tags in the answer."""
    with st.expander("View sources (the [S#] tags in the answer refer to these)"):
        if search_query and search_query != original:
            st.caption(f"Reformulated search query: `{search_query}`")
        for i, src in enumerate(sources, 1):
            score = (f"Rerank score: {src['rerank_score']:.4f}" if "rerank_score" in src
                     else f"Similarity: {src.get('similarity_score', 0):.4f}")
            meta = " | ".join(filter(None, [
                f"Type: {str(src.get('modality', 'document')).upper()}",
                f"Page {src['page_number']}" if src.get("page_number") else "",
                f"Time: {src['timestamp']}" if src.get("timestamp") else "",
                score,
            ]))
            st.markdown(f"**[S{i}]** {src.get('source', 'doc')} | {meta}")
            st.text(src["text"])
        if initial_cands and len(initial_cands) > len(sources):
            st.markdown("---")
            st.caption(f"{len(initial_cands)} candidates were retrieved before reranking.")
            for idx, cand in enumerate(initial_cands, 1):
                st.caption(f"Candidate {idx} ({cand.get('source')}) | similarity {cand.get('similarity_score', 0):.4f} | {cand['text'][:100]}...")




restore_index_from_disk()

# --- Sidebar UI ---
with st.sidebar:
    st.title("Control Panel")
    
    # 1. API Key Configuration
    st.subheader("1. API Key")
    env_api_key = get_api_key()
    user_api_key = st.text_input(
        "Enter Gemini API Key",
        value=env_api_key if env_api_key else "",
        type="password",
        help="Obtain key from Google AI Studio (https://aistudio.google.com/)"
    )
    
    api_key = user_api_key.strip() if user_api_key else env_api_key
    
    if api_key:
        st.success("API Key configured successfully.")
    else:
        st.warning("API Key missing. Please provide one above or in .env file.")
        
    st.markdown("---")
    
    # 2. Multi-Document Upload
    st.subheader("2. Upload Multiple Study Materials")
    uploaded_files = st.file_uploader(
        "Select one or multiple documents/files", 
        type=[
            "pdf", "txt", 
            "mp3", "wav", "m4a", "ogg", "flac", "aac"
        ],
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, Audio (MP3/WAV/M4A/OGG/FLAC/AAC)"
    )

    with st.expander("Extraction options"):
        opt_ocr = st.checkbox("OCR scanned PDF pages", value=True,
                              help="Uses Tesseract when installed, otherwise Gemini vision.")
        opt_tables = st.checkbox("Extract PDF tables as Markdown", value=True)
        opt_borderless = st.checkbox("Also look for borderless tables", value=True,
                                     help="Heuristic detection of tables without ruling lines.")
        opt_equations = st.checkbox("Mark and convert equations", value=True,
                                    help="Equations are marked in the text; LaTeX conversion uses Gemini vision.")
        opt_figures = st.checkbox("Describe PDF figures and charts", value=True,
                                  help="Sends up to 8 figures per PDF to Gemini vision.")
        opt_speakers = st.checkbox("Label speakers in audio", value=True)
        opt_glossary = st.text_input("Audio glossary (comma separated)", value="",
                                     help="Technical terms the transcript should spell exactly, e.g. FAISS, LoRA, NLLB.")
        opt_denoise = st.checkbox("Reduce background noise in audio", value=False,
                                  help="Needs FFmpeg. Can help noisy recordings but may hurt clean ones.")
    extraction_options = {
        "enable_ocr": opt_ocr,
        "extract_tables": opt_tables,
        "borderless_tables": opt_borderless,
        "extract_equations": opt_equations,
        "glossary": opt_glossary,
        "describe_images": opt_figures,
        "label_speakers": opt_speakers,
        "denoise_audio": opt_denoise,
    }

    
    st.markdown("---")
    
    # 3. RAG & Retrieval Parameters
    st.subheader("3. Retrieval & Reranker Settings")
    chunk_size = st.slider("Sliding window size (approximate tokens)", min_value=64, max_value=MAX_WINDOW_TOKENS,
                           value=min(max(DEFAULT_WINDOW_TOKENS, 64), MAX_WINDOW_TOKENS), step=32, key="window_size",
                           help="Applies to documents indexed from now on; re-index with Replace to change existing ones.")
    _max_overlap = chunk_size // 2
    chunk_overlap = st.slider("Window overlap (approximate tokens)", min_value=0, max_value=_max_overlap,
                              value=min(max(DEFAULT_WINDOW_OVERLAP_TOKENS, 0), _max_overlap), step=16,
                              key="window_overlap")
    initial_k = st.slider("FAISS Candidate Chunks (Initial K)", min_value=4, max_value=20, value=10, step=1)
    final_k = st.slider("Reranked Final Context Chunks (Final K)", min_value=1, max_value=8, value=DEFAULT_TOP_K, step=1)
    use_reranker = st.checkbox("Enable Second-Stage Reranking", value=True)
    
    st.markdown("---")
    
    _audio = sum(1 for f in (uploaded_files or []) if f.name.lower().rsplit(".", 1)[-1] in {"mp3", "wav", "m4a", "ogg", "flac", "aac"})
    _pdfs = sum(1 for f in (uploaded_files or []) if f.name.lower().endswith(".pdf"))
    if uploaded_files:
        st.caption(
            f"Gemini use: {_audio} audio file(s) are transcribed (one or more calls each); "
            f"{_pdfs} PDF(s) may use vision for scanned pages, figures (up to 8 each) and equations; "
            "embedding is batched. Unchanged files reuse their earlier extraction."
        )
    _store_now = st.session_state.get("vector_store")
    if _store_now is not None and getattr(_store_now, "identity_unknown", False):
        st.error("The loaded index does not record its embedding model, so search is blocked: results could be "
                 "meaningless if the model differs. Re-index with Replace (recommended).")
        _store_now.allow_unverified_queries = sticky_checkbox(
            "Query this index anyway (I accept that results may be wrong)", key="allow_unverified")
    index_mode = st.radio(
        "When an index already exists",
        ["Add to the current index", "Replace the current index"],
        key="index_mode",
        help="Add: new files are appended (files already indexed are skipped, the same embedding model is used). "
             "Replace: the current index is discarded and rebuilt from these uploads only.",
    )
    _vs = st.session_state.get("vector_store")
    if _vs is not None and not _vs.embedding_info and index_mode.startswith("Add"):
        st.caption("Adding is blocked: this index does not record its embedding model. Choose Replace to re-index everything.")
    if _vs is not None and index_mode.startswith("Replace"):
        st.caption("Processing will REMOVE the currently indexed documents and index only the files above.")
    process_btn = st.button("Process & Index Documents", type="primary", width="stretch")


# --- Multi-Document Ingestion Handler ---
def build_index_from(extractions: List[Dict[str, Any]], base_store: Optional[FAISSVectorStore] = None):
    """
    Chunks and embeds the given extraction results. With base_store the new chunks are ADDED to a copy-free
    extension of that store using the exact embedding model it was built with; otherwise a new store is built.
    Returns (new_pages, new_chunks, store).
    """
    new_pages = [p for ex in extractions for p in ex["sections"]]
    st.write("Step 2/4: Chunking...")
    chunks = chunk_document(new_pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise ValueError("The documents produced no text to index.")
    if base_store is not None and base_store.chunks:
        offset = max(int(c.get("chunk_id", -1)) for c in base_store.chunks) + 1
        for c in chunks:
            c["chunk_id"] += offset                     # chunk ids stay unique across batches
    st.write(f"[OK] {len(chunks)} chunks.")
    st.write("Step 3/4: Generating embeddings (batched)...")
    if base_store is not None and base_store.embedding_info:
        embed_service = EmbeddingService.from_identity(api_key, base_store.embedding_info)
    else:
        embed_service = EmbeddingService(api_key=api_key, model_name=DEFAULT_EMBEDDING_MODEL)
    embeddings = embed_service.generate_embeddings([c["text"] for c in chunks])
    info = embed_service.identity()
    if not info:
        raise ValueError("The embedding service did not report which model it used; refusing to build an index "
                         "whose embedding space cannot be verified later.")
    st.write(f"[OK] {len(embeddings)} embeddings with {info['embedding_model'] if info else 'unknown model'} in "
             f"{embed_service.request_count} request(s) (dimension {embeddings.shape[1]}).")
    st.write("Step 4/4: Updating the FAISS index...")
    if base_store is not None:
        base_store.add_documents(embeddings, chunks, info)
        return new_pages, chunks, base_store
    store = FAISSVectorStore()
    store.build_index(embeddings=embeddings, chunks=chunks, embedding_info=info)
    return new_pages, chunks, store


if process_btn:
    if not api_key:
        st.error("Please enter a valid Gemini API Key before processing documents.")
    elif not uploaded_files:
        st.error("Please upload at least one file first.")
    else:
        failed = []
        adding = st.session_state.vector_store is not None and index_mode.startswith("Add")
        try:
            extractions = []
            seen_ids = set()
            if adding:      # both the current and the older 12-character ids, so a re-upload is always recognised
                seen_ids = {c.get(k) for c in st.session_state.vector_store.chunks
                            for k in ("document_id", "legacy_document_id") if c.get(k)}
            options_key = json.dumps(extraction_options, sort_keys=True)
            with st.status("Processing documents...", expanded=True) as status:
                for idx, u_file in enumerate(uploaded_files, 1):
                    fname, fbytes = u_file.name, u_file.getvalue()
                    cache_key = hashlib.sha256(fbytes).hexdigest() + options_key
                    st.write(f"Step 1/4: File {idx}/{len(uploaded_files)}: '{fname}'")
                    extracted = st.session_state.extraction_cache.get(cache_key)
                    if extracted is not None:
                        st.write("[OK] Reused the earlier extraction (no new API calls).")
                    else:
                        try:
                            extracted = process_document_with_report(fbytes, fname, api_key=api_key, options=extraction_options)
                        except Exception as exc:
                            failed.append({"file": fname, "reason": friendly_error(exc)})
                            st.write(f"[FAILED] {fname}: {friendly_error(exc)}")
                            continue
                        cache = st.session_state.extraction_cache
                        cache[cache_key] = extracted
                        while len(cache) > MAX_EXTRACTION_CACHE:      # bounded memory: drop the oldest entries
                            cache.pop(next(iter(cache)))
                    doc_id = extracted["report"].get("document_id")
                    legacy_id = extracted["report"].get("legacy_document_id")
                    if doc_id in seen_ids or (legacy_id and legacy_id in seen_ids):
                        st.warning(f"'{fname}' has the same content as a file already indexed or processed; it was skipped.")
                        continue
                    seen_ids.update(x for x in (doc_id, legacy_id) if x)
                    extractions.append(extracted)

                if not extractions:
                    if adding and not failed:
                        status.update(label="Nothing new to index.", state="complete")
                        raise ValueError("Every uploaded file is already in the index.")
                    status.update(label="No file could be processed.", state="error")
                    raise ValueError("None of the uploaded files could be processed.")
                if adding and not st.session_state.vector_store.embedding_info:
                    status.update(label="Cannot add to this index.", state="error")
                    raise ValueError("The current index does not record which embedding model built it (it was saved by "
                                     "an older version), so new documents cannot be added safely. Choose 'Replace the "
                                     "current index' and upload all documents again.")
                # in Add mode, build on a copy so a failure part-way leaves the current index untouched
                base = st.session_state.vector_store.copy() if adding else None
                new_pages, new_chunks, vector_store = build_index_from(extractions, base)
                status.update(label=f"Indexed {len(extractions)} file(s)"
                                    + (f"; {len(failed)} failed" if failed else ""), state="complete", expanded=bool(failed))

            new_reports = [e["report"] for e in extractions]
            if adding:
                st.session_state.pages_data = st.session_state.pages_data + new_pages
                st.session_state.extraction_reports = st.session_state.extraction_reports + new_reports
            else:
                st.session_state.pages_data = new_pages
                st.session_state.extraction_reports = new_reports
            st.session_state.processed_file_names = [r.get("source") for r in st.session_state.extraction_reports]
            st.session_state.chunks = vector_store.chunks
            st.session_state.indexed_modalities = sorted({c.get("modality", "pdf") for c in vector_store.chunks})
            st.session_state.vector_store = vector_store
            st.session_state.failed_files = failed
            reset_derived_state()
            save_index_to_disk()
            if failed:
                st.warning("Some files could not be processed and are not searchable: "
                           + "; ".join(f"{f['file']} ({f['reason']})" for f in failed))
            else:
                st.toast(f"{'Added' if adding else 'Indexed'} {len(extractions)} file(s).")
        except Exception as e:
            st.error(f"Error processing documents: {friendly_error(e)}")
            if failed:
                st.warning("Failed files: " + "; ".join(f"{f['file']} ({f['reason']})" for f in failed))


# --- Document management (sidebar) ---
with st.sidebar:
    if st.session_state.vector_store is not None and st.session_state.extraction_reports:
        st.markdown("---")
        st.subheader("Indexed documents")
        for pos, rep in enumerate(list(st.session_state.extraction_reports)):
            col_a, col_b = st.columns([4, 1])
            col_a.caption(f"{rep.get('source')} ({rep.get('modality', '').upper()})")
            doc_id = rep.get("document_id")
            removable = isinstance(doc_id, str) and bool(doc_id.strip())
            # unique key for every row; documents without an id cannot be removed one by one (that would match
            # every id-less chunk), so their button is disabled and re-indexing is suggested instead
            key = f"rm_{doc_id}" if removable else f"rm_noid_{pos}"
            if col_b.button("Remove", key=key, disabled=not removable,
                            help=None if removable else "This document has no id (older index). Re-index with Replace to manage it."):
                st.session_state.vector_store.remove_document(doc_id)
                st.session_state.chunks = [c for c in st.session_state.chunks if c.get("document_id") != doc_id]
                st.session_state.pages_data = [p for p in st.session_state.pages_data if p.get("document_id") != doc_id]
                st.session_state.extraction_reports = [r for r in st.session_state.extraction_reports if r.get("document_id") != doc_id]
                st.session_state.processed_file_names = [r.get("source") for r in st.session_state.extraction_reports]
                reset_derived_state()
                if not st.session_state.chunks:
                    st.session_state.vector_store = None
                save_index_to_disk()
                st.rerun()
        if any(not (isinstance(r.get("document_id"), str) and r.get("document_id").strip())
               for r in st.session_state.extraction_reports):
            st.caption("Some documents come from an older index without ids and cannot be removed individually; "
                       "re-index with Replace to manage them.")
        st.caption("The index is saved to data/index and restored on restart. Removing a document keeps the others indexed without re-extracting or re-embedding them.")


# --- Persistence problems from the previous action (shown after the rerun that followed it) ---
if st.session_state.get("index_error"):
    st.error(st.session_state.pop("index_error"))

# --- Main Application Header ---
st.markdown('<div class="main-header">Multimodal & Multi-Document RAG Assistant (PDF, TXT, Audio)</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Multi-source document retrieval, conversation-aware query reformulation, FAISS + Reranking, structured summaries, and quizzes</div>', unsafe_allow_html=True)

# Document Status Banner
if st.session_state.processed_file_names and st.session_state.vector_store:
    files_str = ", ".join(st.session_state.processed_file_names)
    mods_str = ", ".join([m.upper() for m in st.session_state.indexed_modalities])
    st.info(f"Active Sources ({len(st.session_state.processed_file_names)}): `{files_str}` | Modalties: `{mods_str}` | Total Chunks: `{len(st.session_state.chunks)}` | Total Sections: `{len(st.session_state.pages_data)}`")
else:
    st.warning("Please upload one or more files (PDF, TXT, Audio) in the sidebar and click 'Process & Index Documents' to start.")

# Extraction quality report (shown after processing, before chunking results are used)
_reports = st.session_state.extraction_reports
if _reports:
    _warning_count = sum(len(r.get("warnings", [])) for r in _reports)
    _label = f"Extraction report ({len(_reports)} file(s), {_warning_count} warning(s))"
    with st.expander(_label, expanded=_warning_count > 0):
        for r in _reports:
            types_str = ", ".join(f"{k}: {v}" for k, v in r.get("content_types", {}).items())
            st.markdown(
                f"**{r.get('source')}** ({r.get('modality', '').upper()}) | sections: {r.get('section_count', 0)} | "
                f"characters: {r.get('total_characters', 0)} | {types_str}"
            )
            details = []
            if r.get("ocr_pages"):
                details.append(f"OCR pages: {r['ocr_pages']}")
            if r.get("deskewed_pages"):
                details.append(f"deskewed/rotated pages: {r['deskewed_pages']}")
            if r.get("tables"):
                details.append(f"tables: {r['tables']} (borderless: {r.get('borderless_tables', 0)}, across pages: {r.get('tables_merged_across_pages', 0)})")
            if r.get("equations_detected"):
                details.append(f"equations: {r['equations_detected']} (LaTeX: {r.get('equations_latex', 0)}, uncertain: {r.get('equations_uncertain', 0) + r.get('equations_unread', 0)})")
            if r.get("duplicates_removed"):
                details.append(f"duplicates removed: {r['duplicates_removed']}")
            if r.get("failed_segments"):
                details.append(f"failed audio segments: {[f['segment'] for f in r['failed_segments']]}")
            if r.get("figures_described"):
                details.append(f"figures described: {r['figures_described']}")
            if r.get("encoding"):
                details.append(f"encoding: {r['encoding']}")
            if r.get("duration_seconds"):
                details.append(f"duration: {r['duration_seconds']}s, segments: {r.get('segments', 1)}")
            if r.get("speakers"):
                details.append(f"speakers: {', '.join(r['speakers'])}")
            if details:
                st.caption(" | ".join(details))
            for w in r.get("warnings", []):
                st.warning(w)


# --- Tabbed Navigation ---
tab_summary, tab_topics, tab_chat, tab_quiz = st.tabs([
    "1. Summary", 
    "2. Core Topics", 
    "3. Chat with Documents", 
    "4. Quiz"
])


# ==============================================================================
# TAB 1: SUMMARY
# ==============================================================================
with tab_summary:
    st.header("Multi-Document Summary")
    
    if not st.session_state.chunks:
        st.info("Upload and process documents to view structured multi-source summary.")
    else:
        if st.session_state.summary_data:
            st.markdown(st.session_state.summary_data)
        else:
            if st.button("Generate Summary Across All Sources", type="primary", key="btn_gen_summary"):
                if not api_key:
                    st.error("Please enter a valid Gemini API Key.")
                else:
                    with st.spinner("Analyzing document structure and generating summary..."):
                        try:
                            summary_res, summary_info = generate_document_summary(
                                chunks=st.session_state.chunks,
                                api_key=api_key,
                                llm_model=DEFAULT_LLM_MODEL,
                                return_info=True,
                            )
                            if summary_info["partial"]:
                                summary_res = (f"*Partial summary: {summary_info['sections_used']} of "
                                               f"{summary_info['sections']} document sections were used.*\n\n" + summary_res)
                            st.session_state.summary_data = summary_res
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to generate summary: {friendly_error(e)}")


# ==============================================================================
# TAB 2: CORE TOPICS
# ==============================================================================
with tab_topics:
    st.header("Core Topics & Key Concepts Across Sources")
    
    if not st.session_state.chunks:
        st.info("Upload and process documents to extract core topics and concepts.")
    else:
        if st.session_state.topics_data:
            topics_list = st.session_state.topics_data.get("main_topics", [])
            
            st.markdown("### Topic Hierarchy")
            for item in topics_list:
                with st.container():
                    _topic = re.sub(r"([\\`*_{}\[\]()#+!|<>~-])", r"\\\1", str(item.get('topic', 'Main Concept')))   # show model text literally
                    st.markdown(f"#### Topic: {_topic}")
                    
                    subtopics = item.get("subtopics", [])
                    if subtopics:
                        st.markdown("**Subtopics:**")
                        st.markdown(" ".join([f'<span class="badge-topic">{html.escape(str(st_name))}</span>' for st_name in subtopics]), unsafe_allow_html=True)
                        
                    keywords = item.get("keywords", [])
                    if keywords:
                        st.markdown("**Keywords:**")
                        st.markdown(" ".join([f'<span class="badge-keyword">#{html.escape(str(kw))}</span>' for kw in keywords]), unsafe_allow_html=True)
                    st.markdown("---")
                    
            with st.expander("View Raw Structured JSON"):
                st.json(st.session_state.topics_data)
        else:
            if st.button("Identify Core Topics", type="primary", key="btn_gen_topics"):
                if not api_key:
                    st.error("Please enter a valid Gemini API Key.")
                else:
                    with st.spinner("Extracting topics, subtopics, and keywords..."):
                        try:
                            topics_res = extract_core_topics(
                                chunks=st.session_state.chunks,
                                api_key=api_key,
                                llm_model=DEFAULT_LLM_MODEL
                            )
                            st.session_state.topics_data = topics_res
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to extract topics: {friendly_error(e)}")


# ==============================================================================
# TAB 3: CONVERSATION-AWARE MULTI-DOC RAG CHATBOT
# ==============================================================================
with tab_chat:
    st.header("Conversation-Aware Chatbot")

    if not st.session_state.vector_store:
        st.info("Upload and process documents to start asking questions.")
    else:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    render_sources(msg["sources"], msg.get("initial_candidates"), msg.get("search_query"), msg.get("original_question"))

        user_input = st.chat_input("Ask any question across your uploaded documents...")
        if user_input:
            if not api_key:
                st.error("Please provide a Gemini API Key in the sidebar.")
            else:
                st.session_state.chat_history.append({"role": "user", "content": user_input})
                with st.chat_message("user"):
                    st.markdown(user_input)

                with st.chat_message("assistant"):
                    with st.spinner("Reformulating the query, retrieving and reranking..."):
                        try:
                            rag_output = get_rag_service(api_key).answer_question(
                                user_question=user_input,
                                vector_store=st.session_state.vector_store,
                                initial_k=initial_k,
                                final_k=final_k,
                                chat_history=st.session_state.chat_history[:-1],
                                use_reranker=use_reranker,
                            )
                            answer = rag_output["answer"]
                            search_query = rag_output.get("search_query", user_input)
                            sources = rag_output["context_chunks"]
                            initial_cands = rag_output.get("initial_candidates", [])

                            st.markdown(answer)
                            if rag_output.get("rewrite_info", {}).get("status") == "rewritten":
                                st.caption(f"Search query: `{search_query}`")
                            if rag_output.get("abstained") and rag_output.get("abstain_reason"):
                                st.caption(f"No answer given: {rag_output['abstain_reason']}.")
                            if rag_output["citations"]["invalid"]:
                                st.caption("The model cited sources that were not provided; those tags were removed.")
                            if sources:
                                render_sources(sources, initial_cands, search_query, user_input)

                            st.session_state.chat_history.append({
                                "role": "assistant", "content": answer, "original_question": user_input,
                                "search_query": search_query, "sources": sources, "initial_candidates": initial_cands,
                            })
                        except Exception as e:
                            st.session_state.chat_history.pop()      # drop the unanswered question
                            st.error(f"Error generating answer: {friendly_error(e)}")


# ==============================================================================
# TAB 4: PRACTICE QUIZ
# ==============================================================================
with tab_quiz:
    st.header("Interactive Practice Quiz")

    if not st.session_state.chunks:
        st.info("Upload and process documents to generate practice quiz questions.")
    else:
        col_q1, col_q2 = st.columns([3, 1])
        with col_q1:
            num_q = st.slider("Number of Quiz Questions", min_value=3, max_value=10, value=5, key="num_q_slider")
        with col_q2:
            btn_label = "Regenerate Quiz" if st.session_state.quiz_questions else "Generate Quiz"
            gen_quiz_btn = st.button(btn_label, type="primary", width="stretch", key="btn_gen_quiz")

        if gen_quiz_btn:
            if not api_key:
                st.error("Please enter a valid Gemini API Key.")
            else:
                with st.spinner(f"Generating {num_q} multiple-choice questions from documents..."):
                    try:
                        questions = generate_quiz_questions(
                            chunks=st.session_state.chunks,
                            api_key=api_key,
                            num_questions=num_q,
                            llm_model=DEFAULT_LLM_MODEL
                        )
                        for _k in [k for k in st.session_state.keys() if str(k).startswith("q_")]:
                            del st.session_state[_k]
                        st.session_state.quiz_questions = questions
                        st.session_state.quiz_submitted = False
                        st.session_state.quiz_answers = {}
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to generate quiz: {friendly_error(e)}")

        if st.session_state.quiz_questions and not st.session_state.quiz_submitted:
            st.markdown(f"### Multiple-Choice Quiz ({len(st.session_state.quiz_questions)} Questions)")
            st.caption("Select an answer for each question, then click Submit Answers.")
            st.markdown("---")

            for q_idx, q in enumerate(st.session_state.quiz_questions, 1):
                st.markdown(f"**Q{q_idx}.** {q['question']}")

                options_dict = q.get("options", {})
                formatted_options = [
                    f"{k}) {options_dict[k]}"
                    for k in ["A", "B", "C", "D"]
                    if k in options_dict
                ]

                selected_radio = st.radio(
                    label=f"Q{q_idx} options",
                    options=formatted_options,
                    key=f"q_{q['id']}",
                    index=None,
                    label_visibility="collapsed"
                )

                if selected_radio is not None:
                    st.session_state.quiz_answers[q["id"]] = selected_radio.split(")")[0].strip()

                st.markdown("")

            answered = len(st.session_state.quiz_answers)
            total = len(st.session_state.quiz_questions)

            if answered < total:
                st.info(f"Answer all questions to enable submit. ({answered}/{total} answered)")

            if st.button(
                "Submit Answers",
                type="primary",
                disabled=(answered < total),
                key="btn_submit_quiz"
            ):
                st.session_state.quiz_submitted = True
                st.rerun()

        if st.session_state.quiz_submitted and st.session_state.quiz_questions:
            st.markdown("## Quiz Score Report")

            total_q = len(st.session_state.quiz_questions)
            correct_count = 0
            results_list = []

            for q in st.session_state.quiz_questions:
                user_ans = st.session_state.quiz_answers.get(q["id"], "")
                eval_result = grade_user_answer(q, user_ans)
                if eval_result["is_correct"]:
                    correct_count += 1
                results_list.append((q, eval_result))

            incorrect_count = total_q - correct_count
            percentage = (correct_count / total_q) * 100

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Score", f"{correct_count} / {total_q}")
            m2.metric("Correct", str(correct_count))
            m3.metric("Incorrect", str(incorrect_count))
            m4.metric("Percentage", f"{percentage:.1f}%")

            st.markdown("### Detailed Analysis")
            for idx, (q, res) in enumerate(results_list, 1):
                if res["is_correct"]:
                    st.success(f"**Q{idx}: Correct!** - {q['question']}")
                else:
                    st.error(f"**Q{idx}: Incorrect.** - {q['question']}")
                    st.markdown(f"- **Your Choice**: Option `{res['user_answer']}`")
                    st.markdown(f"- **Correct Answer**: Option `{res['correct_answer']}`")
                    st.markdown(f"- **Explanation**: {res['explanation']}")
                st.markdown("---")
