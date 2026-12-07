# SENTIA AI — Advanced Hybrid RAG Document Assistant

SENTIA AI is a modular Retrieval-Augmented Generation (RAG) application for asking natural-language questions about your documents. It combines semantic vector retrieval, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, and context-grounded answer generation.

The project includes a Streamlit interface, a reusable Python RAG pipeline, command-line entry points, and evaluation utilities for measuring answer quality, retrieval performance, and abstention behavior.

**Live application:** [sentia-ai.streamlit.app](https://sentia-ai.streamlit.app/)  
**Repository:** [RAG-Based-Intelligent-Question-Answering-system](https://github.com/ro-hitk1/RAG-Based-Intelligent-Question-Answering-system)  
**Author:** Rohit · [GitHub](https://github.com/ro-hitk1)

---

## Features

### Document ingestion

Upload one document at a time through the Streamlit interface, or pass multiple files to the Python pipeline/CLI. The ingestion module supports:

- **PDF** — page-level text extraction with OCR fallback for pages without extractable text.
- **HTML / HTM** — extracts page text and retains the document title as metadata.
- **DOCX** — extracts paragraph text.
- **TXT, MD, CSV, JSON, XML** — loads text content.
- **PNG, JPG, JPEG, TIF, TIFF, BMP** — extracts text using Tesseract OCR.

Page, source, and file-type metadata are retained where available for source attribution and filtering.

### Configurable chunking

Three chunking strategies are available:

| Strategy | Description | Default configuration |
|---|---|---|
| Recursive | Splits text using paragraph, newline, and whitespace separators. | 1,000-character chunks; 200-character overlap |
| Semantic | Groups adjacent sentences using cosine similarity between Gemini embeddings. | Similarity threshold: 0.78; target size range: 250–1,200 characters |
| Parent-child | Retrieves smaller child chunks and expands them to their associated parent chunks. | Parent: 2,000 characters; child: 500 characters; overlap: 80 characters |

### Hybrid retrieval and ranking

- **FAISS vector search** retrieves semantically similar chunks.
- **BM25** retrieves keyword-relevant chunks.
- **Reciprocal Rank Fusion (RRF)** merges the vector and BM25 rankings when hybrid retrieval is selected.
- **Metadata filtering** supports exact values, lists/sets, and comparison operators (`eq`, `in`, `gte`, `lte`).
- **Cross-Encoder reranking** reorders candidate chunks by query relevance.
- **Parent expansion** restores the larger parent chunk when parent-child chunking is used.
- **Contextual compression** is configurable and uses a Cross-Encoder to score text segments for query relevance. See [Implementation notes](#implementation-notes-and-limitations) for a current sentence-splitting caveat.
- **Optional query rewriting** can transform a user question into a concise retrieval query. It is disabled by default.

### Grounded answer generation

The application uses Groq-hosted `openai/gpt-oss-120b` to generate answers from retrieved context. The prompt instructs the model to use only the supplied context and to respond with `I don't know based on the provided document.` when the answer is not available there.

The UI displays source filenames and page numbers separately from the generated answer. Retrieved context chunks can also be expanded for inspection.

### Streamlit interface

- Single-document upload and indexing.
- Selectable chunking and retrieval strategies.
- Adjustable final retrieval count (top-k).
- Metadata filters for file type and PDF pages.
- Multi-turn chat history for the currently indexed document.
- Source attribution and retrieved-context inspection.
- Query latency, average sequential query rate, indexing latency, and document ingestion rate metrics.

---

## Architecture

```text
                    User / Streamlit / CLI
                              |
                              v
                     Document ingestion
        PDF | HTML | DOCX | TXT/MD/CSV/JSON/XML | Images
                              |
                              v
                  Text extraction and OCR
                              |
                              v
                    Configurable chunking
              Recursive | Semantic | Parent-child
                              |
                              v
                  Gemini embedding generation
                    + SQLite embedding cache
                              |
                 +------------+------------+
                 |                         |
                 v                         v
          FAISS vector index          BM25 retriever
                 |                         |
                 +------------+------------+
                              |
                              v
                  Metadata filtering
                              |
                              v
                 Reciprocal Rank Fusion
                   (hybrid mode only)
                              |
                              v
                    Candidate selection
                              |
                              v
                  Cross-Encoder reranking
                              |
                              v
                  Parent chunk expansion
                  (parent-child mode only)
                              |
                              v
                  Contextual compression
                              |
                              v
                 Groq LLM answer generation
                              |
                              v
             Answer + sources + retrieved context
```

### Retrieval flow

1. The document loader extracts text and records source metadata.
2. The selected chunking strategy creates retrieval units. Semantic chunking uses Gemini embeddings to compare adjacent sentence vectors.
3. Gemini generates embeddings for the chunks. When enabled, the SQLite cache stores embeddings by a hash of the model name and text, avoiding repeated embedding requests for cached content.
4. FAISS and BM25 indexes are built from the chunks.
5. At query time, the configured retriever obtains vector candidates, keyword candidates, or both. Hybrid mode merges the two rankings using RRF.
6. Metadata filters are applied to the retrieved candidates. The Cross-Encoder reranks candidates when reranking is enabled.
7. Parent-child mode expands selected child chunks to their parent chunks. The contextual-compression stage then processes the selected text when enabled.
8. The Groq model receives the question and retrieved text and generates a context-grounded answer. Source metadata and retrieved contexts are returned separately for display.

---

## Technology stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python | Application and pipeline implementation |
| UI | Streamlit | Document workspace and question-answering chat |
| RAG orchestration | LangChain | Document, embedding, prompt, and model integrations |
| PDF parsing | pypdf | PDF text extraction |
| HTML parsing | BeautifulSoup4 | HTML text extraction |
| DOCX parsing | python-docx | Word document text extraction |
| OCR | Tesseract, pytesseract, pdf2image, Poppler | Image OCR and PDF OCR fallback |
| Embeddings | Google Gemini `models/gemini-embedding-001` | Document and query vectors |
| Vector search | FAISS (`faiss-cpu`) | Similarity search over embeddings |
| Keyword search | rank-bm25 | BM25 retrieval |
| Reranking / compression | sentence-transformers Cross-Encoder | Query-document relevance scoring |
| LLM inference | Groq `openai/gpt-oss-120b` | Context-grounded answer generation and LLM-as-a-judge evaluation |
| Embedding cache | SQLite | Persistent embedding cache |

---

## Project structure

```text
RAG-Based-Intelligent-Question-Answering-system/
│
├── app.py                  # Streamlit document assistant
├── main.py                 # Single-question CLI; accepts multiple input files
├── test.py                 # Interactive PDF question-answering CLI
├── evaluate.py             # Compare evaluation results for K = 2, 4, and 6
├── evaluation.py           # Answer, retrieval, and abstention evaluation metrics
│
├── pipeline.py             # RAG pipeline orchestration
├── ingestion.py             # Document loading and OCR
├── chunking.py              # Recursive, semantic, and parent-child chunking
├── embeddings.py            # Gemini embeddings and SQLite cache
├── vectorstore.py           # FAISS index creation and persistence helpers
├── retrieval.py             # BM25, RRF, metadata filtering, reranking, compression
├── reranking.py             # Cross-Encoder reranking component
├── query.py                 # Optional query rewriting
├── generation.py            # Groq LLM, grounded prompt, and answer generation
├── config.py                # Central RAG configuration
│
├── requirements.txt         # Python package dependencies
├── IMPLEMENTATION_NOTES.txt # Notes on recent implementation changes
├── README.md                # Project documentation
└── .env                     # Local API keys (create locally; do not commit)
```

---

## Installation and setup

### Prerequisites

- Python environment compatible with the packages in `requirements.txt`.
- Git.
- Google Gemini API key.
- Groq API key.
- Tesseract OCR and Poppler if you need OCR for images or scanned PDF pages.

### 1. Clone the repository

```bash
git clone https://github.com/ro-hitk1/RAG-Based-Intelligent-Question-Answering-system.git
cd RAG-Based-Intelligent-Question-Answering-system
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The supplied `requirements.txt` does not currently list Streamlit, although `app.py` imports it. Install it separately to run the web interface:

```bash
python -m pip install streamlit
```

Consider adding `streamlit` to `requirements.txt` so that a fresh environment installs all application dependencies in one step.

### 4. Configure API keys

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
```

The configuration loads these values from environment variables using `python-dotenv` and `os.getenv`. For hosted environments, make sure the deployment exposes both keys as environment variables or adapt the configuration to the host's secrets mechanism.

**Security:** Do not commit `.env`, API keys, or other credentials to Git.

### 5. Install OCR system dependencies (optional)

OCR support requires more than the Python packages:

- Install **Tesseract OCR** and make sure the executable is available on `PATH`.
- Install **Poppler** for PDF page rendering used by the scanned-PDF OCR fallback.

Without these system tools, normal text-based PDF extraction can still work, but OCR fallback may fail.

---

## Run the application

### Streamlit web interface

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

1. Upload one supported document.
2. Select a chunking strategy and retrieval strategy.
3. Set the number of retrieved chunks.
4. Select **Process & Index Document**.
5. Ask questions in the Knowledge Chat panel.
6. Expand **Sources** and **Retrieved Context Chunks** to inspect the evidence used for the response.
7. Use **Metadata filters** to restrict retrieval by file type or PDF page.

The Streamlit interface currently accepts **one uploaded file at a time**. Use the Python pipeline or `main.py` to ingest multiple files in one run.

### Command-line: ask one question

`main.py` accepts one or more input paths and requires a question:

```bash
python main.py ./documents/handbook.pdf ./documents/guide.docx \
  --question "What are the main topics covered?" \
  --chunking recursive \
  --retrieval hybrid
```

Available chunking strategies: `recursive`, `semantic`, `parent`.  
Available retrieval strategies: `vector`, `keyword`, `hybrid`.

### Command-line: interactive PDF session

```bash
python test.py --pdf ./documents/handbook.pdf
```

This loads and indexes the PDF, then prompts for questions until you enter `exit`, `quit`, or `q`.

---

## Configuration

`RAGConfig` in `config.py` centralizes model selection and pipeline parameters. The following are the supplied defaults:

| Setting | Default | Description |
|---|---|---|
| Embedding model | `models/gemini-embedding-001` | Google Gemini embedding model |
| Chat model | `openai/gpt-oss-120b` | Groq-hosted answer-generation model |
| Temperature | `0.3` | LLM generation temperature |
| Chunking strategy | `recursive` | Default chunking mode |
| Chunk size / overlap | `1000` / `200` | Recursive chunking values, in characters |
| Retrieval mode | `hybrid` | Uses vector and keyword retrieval |
| Vector top-k | `8` | Number of vector candidates requested |
| Keyword top-k | `8` | Number of BM25 candidates requested |
| Candidate top-k | `12` | Candidate limit before reranking |
| Final top-k | `4` | Number of chunks selected before later pipeline stages |
| RRF constant | `60` | Reciprocal Rank Fusion constant |
| Reranking | Enabled | Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Contextual compression | Enabled | Uses a Cross-Encoder sentence-scoring stage |
| Query rewriting | Disabled | Can be enabled through `enable_query_rewrite` |
| Embedding cache | Enabled | SQLite cache at `.cache/embeddings.sqlite` |
| OCR | Enabled | English language by default (`eng`) |

You can override configuration values when constructing `RAGConfig` or modify the defaults in `config.py`.

---

## Use the pipeline from Python

```python
from config import RAGConfig
from pipeline import RAGPipeline

config = RAGConfig(
    chunking_strategy="semantic",
    retrieval_mode="hybrid",
    final_top_k=4,
)

rag = RAGPipeline(config)
rag.ingest([
    "./documents/handbook.pdf",
    "./documents/guide.docx",
])
rag.index()

result = rag.ask(
    "What does the document say about system architecture?",
    metadata_filters={
        "file_type": ["pdf"],
        "page": {"gte": 1, "lte": 5},
    },
)

print(result["answer"])
print(result["sources"])
```

`rag.ask()` returns a dictionary containing:

- `answer` — generated answer text.
- `sources` — de-duplicated source filenames and page numbers where available.
- `contexts` — retrieved context text supplied to the answer-generation step.

Metadata filter examples:

```python
# Exact match
{"file_type": "pdf"}

# Match any value in a list
{"file_type": ["pdf", "docx"]}

# Inclusive numeric range
{"page": {"gte": 2, "lte": 8}}
```

Filters are applied to retrieved FAISS/BM25 candidates, not as an indexed pre-filter inside those stores. This distinction matters for large corpora or strict multi-tenant isolation.

---

## Evaluation

The project includes evaluation helpers in `evaluation.py` and a top-k comparison script in `evaluate.py`.

### Metrics

| Category | Metric | How it is calculated |
|---|---|---|
| Answer quality | Faithfulness | LLM-as-a-judge score from 1 to 5, based on support in retrieved context |
| Answer quality | Answer relevance | LLM-as-a-judge score from 1 to 5, based on how directly the answer addresses the question |
| Answer quality | Context relevance | LLM-as-a-judge score from 1 to 5, based on retrieved-context relevance |
| Answer quality | Overall score | Arithmetic mean of the three answer-quality scores |
| Retrieval | Precision@K | Relevant retrieved pages among the first K unique retrieved pages |
| Retrieval | Recall@K | Relevant ground-truth pages retrieved within K |
| Retrieval | Reciprocal rank | Reciprocal rank of the first relevant retrieved page |
| Abstention | Correct abstention rate | Fraction of expected-unanswerable questions for which the answer abstains |
| Abstention | Answerability accuracy | Accuracy of the rule-based answerable/unanswerable decision |

The answer-quality evaluator uses the configured Groq LLM as a judge. Abstention detection is phrase-based, not a semantic classifier.

### Run the top-k comparison

```bash
python evaluate.py --pdf ./documents/evaluation.pdf
```

The script compares final retrieval counts **K = 2, 4, and 6** and prints average answer-quality, retrieval, and abstention metrics.

**Important:** The supplied `evaluate.py` contains example questions about distributed-systems topics (CAP theorem, MapReduce, GFS/HDFS, and YARN), with page-level ground-truth labels for a particular example document. Replace `test_cases` and `relevant_pages` in `evaluate.py` with questions and page labels that match the PDF you are evaluating. The script is an evaluation harness, not a general benchmark dataset.

---

## Implementation notes and limitations

- **Single-file UI:** The Streamlit interface accepts one upload at a time. The ingestion function and `main.py` CLI can accept multiple paths.
- **Metadata filtering:** Filters are applied after FAISS/BM25 candidate generation. They are not an indexed pre-filter and should not be treated as a large-scale multi-tenant access-control boundary.
- **Index persistence:** The current pipeline creates a FAISS index when `rag.index()` runs. `vectorstore.py` contains FAISS save/load helper functions, but the supplied pipeline and Streamlit flow do not currently wire them into a persistent index lifecycle. The SQLite embedding cache is persistent separately.
- **OCR requirements:** Scanned PDFs and image files need the external OCR tools described above. OCR quality depends on image quality and language configuration.
- **Contextual compression sentence splitting:** In the supplied `retrieval.py`, the sentence-splitting regular expression is double-escaped (`\\s` and `\\n`) inside a raw string. As written, it will not split ordinary whitespace/newlines as intended, so sentence-level compression may not behave as documented until the pattern is corrected. The intended pattern is `r"(?<=[.!?])\s+|\n+"`.
- **Evaluation coverage:** The included evaluation cases are fixed examples. Results depend on the target PDF, its page layout, model responses, and manually supplied ground-truth pages. They are not published benchmark results.
- **Model/API dependencies:** Embedding and generation require valid Google and Groq credentials, network access, and available provider quotas. The first Cross-Encoder use may also download its model files.
- **Grounding is not a guarantee:** Context-only prompting and abstention instructions reduce unsupported answers but cannot guarantee that every generated claim is correct.

---

## License

The supplied project files do not include a `LICENSE` file. Add an appropriate license to the repository before granting permissions for reuse, modification, or redistribution.

---

⭐ If you find SENTIA AI useful, consider starring the [GitHub repository](https://github.com/ro-hitk1/RAG-Based-Intelligent-Question-Answering-system).
