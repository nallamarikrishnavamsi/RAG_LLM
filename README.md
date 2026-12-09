# RAG-Based Document Learning Assistant

A multimodal, multi-document Retrieval-Augmented Generation (RAG) learning assistant built with Python, Streamlit, the Google Gemini API and FAISS, without a RAG framework (no LangChain or LlamaIndex).

Upload PDFs, text files and lecture recordings. Ask questions about them in a conversation, and get answers grounded in the documents with `[S1]`-style source citations. You can also generate summaries, core topics and multiple-choice quizzes.

---

## 1. What it does

| Feature | Where |
|---|---|
| PDF, TXT and audio ingestion (OCR, tables, figures, equations, timestamped transcripts) | `services/document_processor.py` |
| Sliding-window chunking over approximate tokens | `services/chunking.py` |
| Gemini embeddings and a FAISS `IndexFlatIP` vector store | `services/embedding_service.py`, `services/vector_store.py` |
| Conversation-aware query rewriting with validation | `services/query_rewriter.py` |
| Second-stage reranking (hybrid heuristic) | `services/reranker_service.py` |
| Grounded answer generation with source citations | `services/rag_service.py` |
| Document-grounded summaries, core topics and MCQ quizzes | `services/summary_service.py`, `topic_service.py`, `quiz_service.py` |
| Streamlit app | `app.py` |

---

## 2. Pipeline

```text
PDF / TXT / Audio (several files at once)
   |
   +--> PDF   : PyMuPDF text and layout, tables, Tesseract OCR with Gemini vision fallback, figure and equation descriptions
   +--> TXT   : encoding detection, Unicode normalisation, headings and paragraphs
   +--> Audio : FFmpeg preprocessing, silence-based segmentation, timestamped Gemini transcription
   |
   v
Sections with metadata (document_id, source, page, timestamp, speaker, section title, ...)
   |
   v
Sliding-window chunking (256 approximate tokens, 64 overlap; tables split by whole rows with the header repeated)
   |
   v
Gemini embeddings (gemini-embedding-001, batched, retrieval task types) -> FAISS IndexFlatIP (exact cosine)
   |
   v
Conversation history + follow-up question -> validated standalone query (query rewriting)
   |
   v
Stage 1: dense retrieval of the top Initial K candidates (default 10), repeated chunks removed
   |
   v
Stage 2: hybrid heuristic reranking to Final K (default 4)   [baseline: the dense top Final K]
   |
   v
De-duplicated, size-limited context in <source id="S1"> blocks
   |
   v
Grounded Gemini answer (gemini-3.6-flash by default) with [S#] citations, checked against the sources
```

---

## 3. Extraction (`services/document_processor.py`)

Every format produces sections with the same schema (fields are null when not available): `text, source, document_id, legacy_document_id, modality, page_number, timestamp, content_type, section_title, speaker_id, start_time, end_time, extraction_method, extraction_confidence, figure_label, bbox, table_data, layout, warnings`.

**PDF**
- **Text and layout.** PyMuPDF blocks with bounding boxes and font information, column-aware reading order, repeated headers, footers and page numbers removed, and headings detected from font size and weight.
- **Tables.** PyMuPDF `find_tables()` for ruled tables, plus a text-alignment pass for borderless ones. Tables that continue on the next page are joined. Each table keeps structured `table_data` and a Markdown rendering.
- **Scanned pages.** Tesseract runs on a preprocessed image (orientation, deskew, contrast), with Gemini vision as a fallback. A page that cannot be read is reported, never skipped silently.
- **Figures.** Gemini vision describes each figure using its caption and the sentence that cites it.
- **Equations.** Equation blocks are marked; with a key, Gemini converts them to LaTeX.

**TXT:** BOM, UTF-8 and charset detection, NFC normalisation, headings and paragraph breaks preserved, very long paragraphs split at sentence boundaries, and empty, binary or oversized files rejected.

**Audio:**
- **Checks before processing.** The format is checked from the file header. The duration is measured exactly (WAV and FLAC from their headers, other formats with ffprobe), never estimated.
- **Preprocessing.** FFmpeg converts to 16 kHz mono and detects silences; long recordings are split at silences.
- **Transcription.** Each segment gets a timestamped, speaker-labelled Gemini transcription, shifted to global times, with retries and a record of any failed segments.

**All formats:** a content-hash `document_id` (SHA-256), duplicate section removal, an extraction report with warnings, and logging. Optional system tools: Tesseract and FFmpeg (the app runs without them, with fewer features).

---

## 4. Sliding-window chunking (`services/chunking.py`)

- **Streams.** Consecutive text or transcript sections of one document form a stream: one PDF page, a whole TXT file, or a whole audio transcript. PDF windows never cross a page, so page citations stay exact.
- **Windows.** Each stream is cut into windows of 256 approximate tokens. Consecutive windows share exactly 64 tokens. Windows start at 0, 192, 384, ... (stride = 256 - 64), and the last one ends at the final token, so no text is lost. Both sizes can be set in the sidebar or with `RAG_WINDOW_TOKENS` / `RAG_WINDOW_OVERLAP_TOKENS`.
- **Tables.** Tables are split by whole rows, with the header repeated in every piece. Figure descriptions get their own windows.
- **Audio.** A window that covers several utterances gets the start time of the first and the end time of the last, a recomputed `MM:SS - MM:SS` timestamp, and the speaker (or `speaker_ids` when several speak).
- **Token approximation.** Gemini's tokenizer is not available offline for the embedding model, so window sizes use a deterministic approximation. One approximate token is a run of word characters in any script (cut every 20 characters), a single CJK or kana character, or a single punctuation mark. For English prose, Gemini produces about 1.2 to 1.4 real tokens per approximate token. Every window is an exact, contiguous slice of the source text. Windows longer than 7,500 characters are shortened, so the embedding model's input limit always holds.
- **Identity.** Every chunk carries metadata (document id, source, page, section title, timestamps, extraction method and confidence) plus `token_count`, `window_index`, `spanned_sections` and a deterministic `chunk_key`. The same documents and settings give the same keys on every run.

---

## 5. Embeddings and FAISS (`services/embedding_service.py`, `services/vector_store.py`)

- **Embedding.** Texts are embedded with `gemini-embedding-001` in batches (up to 100 per request), using the `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` task types. Vectors are L2-normalised, so the inner product equals cosine similarity. Rate-limited batches are retried with a minimum wait, so a free-tier quota does not end an indexing run.
- **Index.** FAISS `IndexFlatIP` gives exact search, which is fine up to roughly a few hundred thousand chunks.
- **Embedding identity.** The index records the embedding model and settings that produced it. Queries are always embedded with the same model, and adding vectors from another model is refused.
- **Persistence.** Each save writes a complete new generation (JSON chunk metadata, `.npy` embeddings, SHA-256 checksums, no pickle), verifies it, then atomically repoints `CURRENT`. A crash leaves the previous generation in use. The app restores the index on start.
- **Document management.** Documents can be added to the current index, the index replaced, or single documents removed; removal rebuilds the index from the stored embeddings without new API calls.

---

## 6. Conversation-aware query rewriting (`services/query_rewriter.py`)

A follow-up such as *"What are its limitations?"* is rewritten into a standalone search query (*"What are the limitations of the Transformer architecture?"*) using the chat history. This is an LLM call (low thinking level), so the output is validated before use:
- Numbers, acronyms and multiword names must survive as whole tokens, in any script.
- Most content words must remain, and the output must be one line.
- The rewrite must not introduce a number, acronym or capitalised name found in neither the question nor the history.
- An ambiguous follow-up is returned unchanged.

If a check fails or the call errors, the original question is searched. The outcome (`rewritten`, `unchanged`, `rejected`, `error`, `not_needed`) is reported. The same validated query is used for embedding and for reranking.

---

## 7. Second-stage reranking (`services/reranker_service.py`)

`RerankerService` is a hand-weighted hybrid heuristic, not a learned reranker and not a cross-encoder. Its score is a weighted sum of four features, over lightly stemmed terms:

| Weight | Feature |
|---|---|
| 0.5 | dense cosine similarity |
| 0.3 | IDF-weighted query-term coverage |
| 0.1 | BM25-style term score |
| 0.1 | phrase match |

IDF and the average chunk length come from the whole indexed collection. Before selection, repeated candidates are removed for both the baseline and the reranked path. Equal scores are ordered by dense similarity, then by FAISS rank, so the ranking is deterministic. The weights are untuned.

---

## 8. Grounded generation and citations (`services/rag_service.py`)

- **Context.** The selected chunks go into delimited `<source id="S1" ...>` blocks, declared as untrusted evidence the model must not obey. Duplicates are removed, contained chunks merged, and the total capped at `MAX_CONTEXT_CHARS`.
- **Citations.** The model must answer only from the sources and cite them as `[S1]`, `[S2]`. Tags that name no provided source are removed and reported. The chat shows every source with its file, page or timestamp, and score; attributions come from chunk metadata, never from the model.
- **Refusals.** When the sources do not contain the answer, the model replies *"I could not find this information in the uploaded documents."*
- **Models.** Generation uses `gemini-3.6-flash` (`GEMINI_LLM_MODEL`), with fallbacks (`GEMINI_LLM_FALLBACKS`) tried only for errors another model can fix. No temperature is sent, because Gemini 3 models are tuned for the default. The output cap is 16,384 tokens, because thinking tokens count toward it.
- **Errors.** Gemini errors are classified from the API response. A per-minute 429 is retried after the server's delay; quota, key and request errors stop with a clear message.
- **Usage.** Every answer reports per-step timings and the token counts returned by the API.

---

## 9. Summaries, core topics and quizzes

- **Summary.** A structured overview, main concepts, key points and takeaways. Long documents are summarised section by section, then combined.
- **Core topics.** JSON output is validated and cleaned.
- **MCQ quiz.** Each question needs four distinct options, one correct answer, an explanation and an evidence phrase that occurs in the documents. Ungrounded questions are dropped and options are shuffled. Grading is local.

---

## 10. Installation

1. **Create and activate a virtual environment** (Python 3.12 or 3.13):
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```
2. **Install the optional system tools** (Ubuntu): Tesseract for scanned PDFs and FFmpeg for audio.
   ```bash
   sudo apt install tesseract-ocr ffmpeg
   ```
3. **Install the Python packages:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure.** Copy `.env.example` to `.env` and set `GEMINI_API_KEY`. Never commit `.env`. Optional overrides: `GEMINI_LLM_MODEL`, `GEMINI_LLM_FALLBACKS`, `GEMINI_EMBEDDING_MODEL` (changing it needs a re-index), `RAG_INDEX_DIR`, `RAG_WINDOW_TOKENS`, `RAG_WINDOW_OVERLAP_TOKENS`.
5. **Run:**
   ```bash
   streamlit run app.py        # http://localhost:8501
   ```

Dependencies: `streamlit`, `google-genai`, `faiss-cpu`, `pymupdf`, `numpy`, `pytesseract`, `Pillow`, `charset-normalizer`, `python-dotenv`.

---

## 11. Limitations

1. **The reranker is an untuned heuristic,** not a learned reranker.
2. **Window sizes are approximate tokens,** not Gemini tokens. Windows cut through sentences by design.
3. **Query rewriting's entity check** only catches numbers, acronyms and capitalised names.
4. **Extraction limits.** Borderless table detection is heuristic. LaTeX from equations is not verified. Speaker labels come from the transcription model, not a diarization model, and may not match across segments. Tables and figures on rotated pages are not tested.
5. **Prompt injection** is mitigated by delimiting and instructions, not eliminated.
6. **Single user.** The index directory is shared by everyone using one app instance.
7. **Cost.** Audio transcription, OCR fallback, figure and equation descriptions, summaries and quizzes all call Gemini.
