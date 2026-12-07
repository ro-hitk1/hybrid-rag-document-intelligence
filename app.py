
import hashlib
import logging
import os
import tempfile
import time

import streamlit as st
from dotenv import load_dotenv

from config import RAGConfig
from pipeline import RAGPipeline


# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv()

st.set_page_config(
    page_title="SENTIA AI | Advanced RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =========================================================
# CUSTOM CSS
# =========================================================


st.markdown(
    """
    <style>
    :root {
        --bg: #080d18;
        --panel: #101a2b;
        --panel-2: #142238;
        --border: #263a55;
        --muted: #91a4bd;
        --text: #edf4ff;
        --accent: #60a5fa;
        --accent-2: #2563eb;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 15% 0%, rgba(37, 99, 235, .12), transparent 34%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        height: 0 !important;
        background: transparent !important;
    }

    [data-testid="stToolbar"] { right: 1rem; }

    .block-container {
        max-width: none !important;
        width: 100% !important;
        padding: .65rem 1.1rem .7rem !important;
    }

    [data-testid="stVerticalBlock"] { gap: .48rem; }
    [data-testid="stHorizontalBlock"] { gap: .85rem; }

    .brand {
        display: flex;
        align-items: center;
        gap: .75rem;
        margin: 0 0 .7rem;
        padding: .2rem 0 .65rem;
        border-bottom: 1px solid rgba(145,164,189,.18);
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 42px;
        height: 42px;
        border-radius: 12px;
        color: white;
        font-size: 1.45rem;
        background: linear-gradient(145deg, #3b82f6, #1d4ed8);
        box-shadow: 0 7px 22px rgba(37,99,235,.24);
        flex: 0 0 auto;
    }
    .brand h1 {
        margin: 0 !important;
        padding: 0 !important;
        color: #f8fbff;
        font-size: 1.55rem !important;
        line-height: 1.25 !important;
        font-weight: 750 !important;
        letter-spacing: -.025em;
    }
    .brand p {
        margin: .18rem 0 0 !important;
        color: var(--muted);
        font-size: .78rem;
        line-height: 1.3;
    }

    h2, h3, h4 {
        color: var(--text) !important;
        letter-spacing: -.015em;
        margin: .15rem 0 .25rem !important;
        line-height: 1.25 !important;
    }
    h2 { font-size: 1.22rem !important; }
    h3 { font-size: 1.05rem !important; }
    p, label { line-height: 1.35 !important; }

    .metric-card {
        background: linear-gradient(145deg, #121f33, #0f1929);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: .62rem .8rem;
        min-height: 66px;
        box-shadow: 0 5px 18px rgba(0,0,0,.12);
    }
    .metric-label {
        color: #9bb0ca;
        font-size: .64rem;
        font-weight: 700;
        letter-spacing: .075em;
        margin-bottom: .28rem;
    }
    .metric-value {
        color: #f7fbff;
        font-size: 1.15rem;
        font-weight: 750;
        line-height: 1.2;
    }

    [data-testid="stFileUploader"] section {
        background: rgba(20,34,56,.72);
        border: 1px dashed #385272;
        border-radius: 12px;
        padding: .55rem .7rem;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        background: #111d30 !important;
        border-color: #304764 !important;
        border-radius: 9px !important;
    }
    [data-testid="stSlider"] { padding-top: .1rem; }

    .stButton > button, [data-testid="stFormSubmitButton"] > button {
        min-height: 2.65rem;
        border-radius: 9px;
        font-weight: 650;
        border: 1px solid #385477;
        transition: all .15s ease;
    }
    .stButton > button[kind="primary"],
    [data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        border: 1px solid #3b82f6;
        color: white;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(13,22,37,.72);
        border: 1px solid var(--border) !important;
        border-radius: 13px !important;
    }
    [data-testid="stChatMessage"] {
        background: rgba(20,34,56,.66);
        border: 1px solid rgba(56,82,114,.42);
        border-radius: 11px;
        padding: .65rem .8rem;
        margin-bottom: .5rem;
    }
    [data-testid="stExpander"] {
        border: 1px solid #2a405d;
        border-radius: 9px;
        background: rgba(16,26,43,.58);
    }
    [data-testid="stCaptionContainer"] p {
        color: var(--muted);
        font-size: .76rem;
    }
    hr { border-color: rgba(145,164,189,.16) !important; }

    /* The question composer is an ordinary form in the chat column,
       not Streamlit's page-bottom chat_input. It therefore stays visible. */
    .query-hint {
        color: var(--muted);
        font-size: .72rem;
        margin: .1rem 0 .25rem;
    }

    @media (max-height: 800px) {
        .block-container { padding-top: .35rem !important; }
        .brand { margin-bottom: .35rem; padding-bottom: .4rem; }
        .brand-mark { width: 36px; height: 36px; }
        .brand h1 { font-size: 1.35rem !important; }
        .metric-card { min-height: 56px; padding: .45rem .65rem; }
        .metric-value { font-size: 1rem; }
        [data-testid="stVerticalBlock"] { gap: .35rem; }
    }
    @media (max-width: 900px) {
        .block-container { padding-left: .55rem !important; padding-right: .55rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)



# =========================================================
# SESSION STATE
# =========================================================

DEFAULTS = {
    "rag": None,
    "indexed_fingerprint": None,
    "chat_history": [],
    "indexing_seconds": 0.0,
    "indexing_mb": 0.0,
    "successful_queries": 0,
    "total_query_seconds": 0.0,
    "last_query_seconds": 0.0,
    "last_error": None,
    "indexed_chunking": None,
    "indexed_retrieval": None,
    "indexed_top_k": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def file_fingerprint(uploaded_file, chunking, retrieval, top_k):
    digest = hashlib.sha256()

    digest.update(uploaded_file.getvalue())
    digest.update(chunking.encode())
    digest.update(retrieval.encode())
    digest.update(str(top_k).encode())

    return digest.hexdigest()


def render_metric(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources):
    if not sources:
        st.caption("No source metadata available.")
        return

    for index, source in enumerate(sources, start=1):
        if not isinstance(source, dict):
            source = {"source": str(source)}

        source_name = source.get("source", "Unknown source")
        page = source.get("page")

        details = f"Source: {source_name}"

        if page is not None:
            details += f" | Page: {page}"

        st.markdown(
            f"**Source {index}:** {details}"
        )


def render_contexts(contexts):
    if not contexts:
        st.caption("No retrieved context available.")
        return

    for index, context in enumerate(contexts, start=1):
        with st.expander(f"Retrieved chunk {index}"):
            st.write(context)


def reset_index():
    st.session_state.rag = None
    st.session_state.indexed_fingerprint = None
    st.session_state.chat_history = []
    st.session_state.indexing_seconds = 0.0
    st.session_state.indexing_mb = 0.0
    st.session_state.successful_queries = 0
    st.session_state.total_query_seconds = 0.0
    st.session_state.last_query_seconds = 0.0
    st.session_state.last_error = None
    st.session_state.indexed_chunking = None
    st.session_state.indexed_retrieval = None
    st.session_state.indexed_top_k = None


# =========================================================
# BRAND HEADER
# =========================================================

st.markdown(
    """
    <div class="brand">
        <div class="brand-mark">⚡</div>
        <div>
            <h1>SENTIA AI</h1>
            <p>Advanced document intelligence · Gemini Embeddings · FAISS · Hybrid Retrieval · Groq</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# PERFORMANCE METRICS
# =========================================================

query_latency = st.session_state.last_query_seconds

if st.session_state.total_query_seconds > 0:
    query_throughput = (
        st.session_state.successful_queries
        / st.session_state.total_query_seconds
    )
else:
    query_throughput = 0.0

index_latency = st.session_state.indexing_seconds

if index_latency > 0:
    pdf_processing_rate = (
        st.session_state.indexing_mb / index_latency
    )
else:
    pdf_processing_rate = 0.0


metric_columns = st.columns(4)

with metric_columns[0]:
    render_metric("QUERY LATENCY", f"{query_latency:.2f} sec" if query_latency else "—")

with metric_columns[1]:
    render_metric("AVERAGE SEQUENTIAL QUERY RATE", f"{query_throughput:.2f} QPS" if query_throughput else "—")

with metric_columns[2]:
    render_metric("INDEXING LATENCY", f"{index_latency:.2f} sec" if index_latency else "—")

with metric_columns[3]:
    render_metric("DOCUMENT INGESTION RATE", f"{pdf_processing_rate:.2f} MB/s" if pdf_processing_rate else "—")


# =========================================================
# MAIN LAYOUT
# =========================================================

left_column, right_column = st.columns(
    [0.78, 1.82],
    gap="small",
)


# =========================================================
# LEFT COLUMN: DOCUMENT WORKSPACE
# =========================================================

with left_column:

    st.subheader("Document workspace")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=[
            "pdf", "html", "htm", "docx", "txt", "md",
            "csv", "json", "xml", "png", "jpg", "jpeg",
            "tif", "tiff", "bmp",
        ],
        accept_multiple_files=False,
        help=(
            "Supported: PDF, HTML, HTM, DOCX, TXT, MD, CSV, "
            "JSON, XML, PNG, JPG, JPEG, TIF, TIFF and BMP."
        ),
    )

    st.markdown("#### Retrieval settings")

    config_col1, config_col2 = st.columns(2, gap="small")

    with config_col1:
        chunking = st.selectbox(
            "Chunking strategy",
            ["recursive", "semantic", "parent"],
        )

    with config_col2:
        retrieval = st.selectbox(
            "Retrieval strategy",
            ["hybrid", "vector", "keyword"],
        )

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=4,
    )

    index_button = st.button(
        "⚡ Process & Index Document",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    )

    clear_button = st.button(
        "Clear Index & Chat",
        use_container_width=True,
    )

    if clear_button:
        reset_index()
        st.rerun()

    # -----------------------------------------------------
    # INDEX DOCUMENT
    # -----------------------------------------------------

    if index_button and uploaded_file is not None:

        fingerprint = file_fingerprint(
            uploaded_file,
            chunking,
            retrieval,
            top_k,
        )

        if (
            fingerprint == st.session_state.indexed_fingerprint
            and st.session_state.rag is not None
        ):
            st.info("This document is already indexed with this configuration.")

        else:
            temporary_path = None

            try:
                file_bytes = uploaded_file.getvalue()
                file_size_mb = len(file_bytes) / (1024 * 1024)

                file_extension = os.path.splitext(uploaded_file.name)[1].lower()

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_extension,
                ) as temporary_file:
                    temporary_file.write(file_bytes)
                    temporary_path = temporary_file.name

                config = RAGConfig(
                    chunking_strategy=chunking,
                    retrieval_mode=retrieval,
                )

                config.final_top_k = top_k

                rag = RAGPipeline(config)

                start_time = time.perf_counter()

                with st.spinner(
                    "Extracting document content, generating embeddings and building the FAISS index..."
                ):

                    rag.ingest([temporary_path])

                    # Preserve the uploaded filename in source metadata.
                    # This must happen before indexing.

                    for document in rag.documents:
                        document.metadata["source"] = uploaded_file.name

                    rag.index()

                elapsed = time.perf_counter() - start_time

                st.session_state.rag = rag
                st.session_state.indexed_fingerprint = fingerprint
                st.session_state.indexing_seconds = elapsed
                st.session_state.indexing_mb = file_size_mb
                st.session_state.chat_history = []
                st.session_state.successful_queries = 0
                st.session_state.total_query_seconds = 0.0
                st.session_state.last_query_seconds = 0.0
                st.session_state.last_error = None

                st.session_state.indexed_chunking = chunking
                st.session_state.indexed_retrieval = retrieval
                st.session_state.indexed_top_k = top_k

                st.success(
                    f"Document indexed successfully in {elapsed:.2f} seconds."
                )

                st.rerun()

            except Exception as exc:
                logger.exception("Document indexing failed.")

                st.session_state.last_error = str(exc)

                st.error("Document indexing failed.")

                with st.expander("Technical error details"):
                    st.exception(exc)

            finally:
                if temporary_path and os.path.exists(temporary_path):
                    try:
                        os.remove(temporary_path)
                    except OSError:
                        logger.warning("Could not remove temporary file.")

    # -----------------------------------------------------
    # INDEX STATUS
    # -----------------------------------------------------

    with st.expander("Index Status", expanded=False):
        if st.session_state.rag is not None:
            st.success("Document index is ready.")
            st.write(f"**Documents:** {len(st.session_state.rag.documents)}")
            st.write(f"**Chunks:** {len(st.session_state.rag.chunks)}")
            st.write(f"**Chunking:** {st.session_state.indexed_chunking}")
            st.write(f"**Retrieval:** {st.session_state.indexed_retrieval}")
            st.write(f"**Top K:** {st.session_state.indexed_top_k}")
        else:
            st.warning("No document indexed yet.")

        if st.session_state.last_error:
            st.code(st.session_state.last_error)

    # Metadata filters are applied to retrieved chunks before reranking/compression.
    metadata_filters = {}
    if st.session_state.rag is not None:
        all_types = sorted({
            str(doc.metadata.get("file_type"))
            for doc in st.session_state.rag.chunks
            if doc.metadata.get("file_type")
        })
        all_pages = sorted({
            int(doc.metadata["page"])
            for doc in st.session_state.rag.chunks
            if doc.metadata.get("page") is not None
            and str(doc.metadata.get("page")).isdigit()
        })
        with st.expander("Metadata filters", expanded=False):
            selected_types = st.multiselect(
                "File types",
                options=all_types,
                default=all_types,
                help="Choose which document formats can contribute retrieved chunks."
            )
            if all_types and selected_types:
                metadata_filters["file_type"] = selected_types
            elif all_types and not selected_types:
                metadata_filters["file_type"] = ["__no_matching_type__"]

            selected_pages = st.multiselect(
                "PDF pages",
                options=all_pages,
                default=all_pages,
                help="Restrict retrieval to selected pages. Applies when page metadata exists."
            )
            if all_pages:
                metadata_filters["page"] = selected_pages or ["__no_matching_page__"]


# =========================================================
# RIGHT COLUMN: CHAT WORKSPACE
# =========================================================

with right_column:

    st.subheader("Knowledge chat")

    with st.container(height=430, border=True):

        if not st.session_state.chat_history:

            st.info(
                "Welcome to SENTIA AI. Upload and index a supported document "
                "to start asking questions."
            )

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message["role"] == "assistant":

                    with st.expander("Sources"):
                        render_sources(
                            message.get("sources", [])
                        )

                    with st.expander("Retrieved Context Chunks"):
                        render_contexts(
                            message.get("contexts", [])
                        )

                    if message.get("latency") is not None:
                        st.caption(
                            f"Response time: {message['latency']:.2f} seconds"
                        )

    # -----------------------------------------------------
    # ALWAYS-VISIBLE QUESTION COMPOSER
    # -----------------------------------------------------

    st.markdown('<div class="query-hint">ASK YOUR DOCUMENT</div>',
                unsafe_allow_html=True)

    with st.form("question_form", clear_on_submit=True):
        question_col, send_col = st.columns([5.8, 1.0], gap="small")
        with question_col:
            question = st.text_input(
                "Question",
                placeholder="Ask a question about your indexed document...",
                label_visibility="collapsed",
            )
        with send_col:
            submitted = st.form_submit_button(
                "Send  ➤",
                type="primary",
                use_container_width=True,
                disabled=st.session_state.rag is None,
            )

    if submitted and question.strip():

        if st.session_state.rag is None:

            st.warning("Please index a document first.")

        else:

            st.session_state.chat_history.append(
                {
                    "role": "user",
                    "content": question,
                }
            )

            try:

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    start_time = time.perf_counter()

                    result = st.session_state.rag.ask(question, metadata_filters=metadata_filters)

                    elapsed = time.perf_counter() - start_time

                answer = result.get(
                    "answer",
                    "No answer generated.",
                )

                sources = result.get("sources", [])
                contexts = result.get("contexts", [])

                st.session_state.successful_queries += 1
                st.session_state.total_query_seconds += elapsed
                st.session_state.last_query_seconds = elapsed

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": str(answer),
                        "sources": sources,
                        "contexts": contexts,
                        "latency": elapsed,
                    }
                )

                st.rerun()

            except Exception as exc:

                logger.exception("Question answering failed.")

                st.error("Question answering failed.")

                with st.expander("Technical error details"):
                    st.exception(exc)
