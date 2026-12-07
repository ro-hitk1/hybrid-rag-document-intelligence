# RAG-Based Intelligent Document Assistant

An AI-powered document question-answering application that allows users to upload PDF documents and ask questions in natural language. Built using **Retrieval-Augmented Generation (RAG)**, LangChain, Google Gemini Embeddings, FAISS, Groq, and Streamlit.

The application retrieves relevant information from uploaded documents and uses a Large Language Model (LLM) to generate context-aware answers grounded in the retrieved content.

## 🚀 Live Demo

**Live Application:** https://sentia-ai.streamlit.app/

**GitHub Repository:** [RAG-Based Intelligent Question Answering System](https://github.com/ro-hitk1/RAG-Based-Intelligent-Question-Answering-system)

---

## 📌 Project Overview

Traditional Large Language Models can generate responses that are not necessarily grounded in a user's documents. This project addresses that limitation using Retrieval-Augmented Generation (RAG).

Users can upload a PDF document, ask questions about its contents, and receive answers based on relevant document passages.

Instead of relying entirely on the LLM's pretrained knowledge, the application retrieves relevant document chunks from a vector database and supplies them as context to the model.

### Key Objectives

- Enable natural-language interaction with PDF documents.
- Retrieve relevant information using semantic similarity.
- Generate context-aware answers using an LLM.
- Reduce unsupported or fabricated responses through context-grounded prompting.
- Display retrieved document content and source-page information for transparency.

---

## ✨ Features

- **PDF Upload:** Upload PDF documents directly through the Streamlit interface.
- **Document Processing:** Extract text and prepare documents for retrieval.
- **Intelligent Chunking:** Split documents into smaller overlapping chunks.
- **Semantic Search:** Retrieve relevant document sections using Google Gemini embeddings and FAISS.
- **AI-Powered Answers:** Generate responses using Groq-hosted GPT-OSS-120B.
- **Context-Grounded Responses:** Instruct the model to answer using retrieved document context.
- **Source Attribution:** Display source document names and page numbers.
- **Retrieved Context Inspection:** View the document passages used to generate an answer.
- **Interactive Interface:** Ask multiple questions through a Streamlit application.

---

## 🏗️ System Architecture

The application follows a Retrieval-Augmented Generation pipeline.

```text
              User
               |
               v
       Upload PDF Document
               |
               v
        PDF Text Extraction
               |
               v
       Text Preprocessing
               |
               v
        Document Chunking
       (1000 characters,
        200 overlap)
               |
               v
      Google Gemini Embeddings
               |
               v
         FAISS Vector Store
               |
               |
       User Question
               |
               v
      Query Embedding & Search
               |
               v
       Retrieve Top 3 Chunks
               |
               v
      Context + User Question
               |
               v
       Groq GPT-OSS-120B
               |
               v
       Context-Based Answer
               |
               v
      Answer + Source Details
```

### How RAG Works in This Project

**1. Document Ingestion**

The user uploads a PDF. The application extracts text from its pages using PyPDF.

**2. Text Preprocessing**

Extracted text is normalized to remove unnecessary whitespace while retaining page-level source metadata.

**3. Document Chunking**

The extracted content is divided into smaller chunks using LangChain's `RecursiveCharacterTextSplitter`.

Configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 1000 characters |
| Chunk overlap | 200 characters |
| Separators | Paragraph, newline, space, empty string |

Overlapping chunks help preserve context across chunk boundaries.

**4. Embedding Generation**

Google's `gemini-embedding-001` model converts document chunks into numerical vector representations.

**5. Vector Storage**

FAISS stores the embeddings and enables efficient similarity-based retrieval.

**6. Question Retrieval**

When a user submits a question, the application retrieves the top 3 most relevant document chunks.

**7. Answer Generation**

The retrieved passages and user question are passed to Groq-hosted `openai/gpt-oss-120b`.

The prompt instructs the model to answer using the supplied context and avoid relying on external knowledge.

**8. Response and Source Display**

The application displays the generated answer, source-page information, and retrieved document contexts.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangChain | RAG pipeline and LLM integration |
| PyPDF | PDF text extraction |
| Google Gemini Embeddings | Document and query embeddings |
| FAISS | Vector storage and similarity search |
| Groq API | LLM inference |
| GPT-OSS-120B | Answer generation |
| python-dotenv | Local environment variable management |
| Git & GitHub | Version control and source code hosting |
| Streamlit Community Cloud | Application deployment |

---

## 📂 Project Structure

```text
RAG-Based-Intelligent-Question-Answering-system/
│
├── app.py                  # Streamlit application
├── rag_pipeline.py         # Core RAG pipeline
├── RAG_Notebook.ipynb      # Experimental implementation
├── test_pipeline.py        # Pipeline testing script
├── requirements.txt        # Python dependencies
├── pyproject.toml          # Project configuration
├── README.md               # Project documentation
├── .gitignore              # Ignored files
│
└── .env                    # Local API keys (not committed)
```

*The structure above describes the application files; adjust it if your final GitHub repository uses a different directory layout.*

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12 or a compatible Python environment
- Git
- Google Gemini API key
- Groq API key

### 1. Clone the Repository

```bash
git clone https://github.com/ro-hitk1/RAG-Based-Intelligent-Question-Answering-system.git
```

Navigate into the project directory:

```bash
cd RAG-Based-Intelligent-Question-Answering-system
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

### 4. Configure API Keys

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder values with your actual API keys.

**Security:** Never commit `.env` or expose API keys in your GitHub repository.

---

## ▶️ Run the Application Locally

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will generally be available at:

```text
http://localhost:8501
```

### How to Use

1. Open the application in your browser.
2. Upload a PDF document.
3. Process the document.
4. Enter a question related to the uploaded document.
5. Submit the question.
6. Review the generated answer.
7. Expand the retrieved-context section to inspect supporting passages and source information.

---

## ☁️ Deployment on Streamlit Community Cloud

The application can be deployed using Streamlit Community Cloud.

### Deployment Steps

1. Push the project files to a GitHub repository.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Sign in using GitHub.
4. Select **Create app**.
5. Choose your repository and branch.
6. Set the main file path to:

```text
app.py
```

7. Open Advanced Settings and configure the application secrets.
8. Deploy the application.

### Configure Streamlit Secrets

Add the following in the Streamlit Cloud Secrets section:

```toml
GOOGLE_API_KEY = "your_google_api_key"
GROQ_API_KEY = "your_groq_api_key"
```

The application reads these secrets at runtime. Never store actual API keys in GitHub.

---

## 🧪 Testing

The RAG pipeline can be tested independently using:

```bash
python test_pipeline.py
```

The test script processes `sample.pdf`, submits a sample question, and displays:

- Generated answer
- Retrieved document contexts
- Source document names
- Source page numbers

The implementation has also been manually checked with questions involving document-grounded information, unsupported questions, incorrect assumptions, and unrelated requests.

These are manual functional checks, not a formal benchmark of retrieval or generation quality.

---

## 🔍 Example Use Cases

- Research paper question answering
- Technical documentation analysis
- Academic PDF exploration
- Business report understanding
- Document-based knowledge retrieval
- Information extraction from lengthy PDF files

---

## ⚠️ Limitations

- The current application focuses on PDF documents.
- Answer quality depends on document extraction, chunking, retrieval relevance, and LLM generation.
- Scanned PDFs may require OCR if they do not contain extractable text.
- Answers may be incomplete when relevant information is not retrieved.
- The application depends on external Google and Groq API availability and usage limits.
- Context-grounded prompting reduces unsupported responses but does not guarantee that hallucinations will never occur.
- The current manual tests do not replace systematic evaluation using metrics such as Faithfulness, Answer Relevancy, Context Precision, and Context Recall.

---

## 🔮 Future Improvements

- Integrate LangGraph for more structured and stateful RAG workflows.
- Add RAGAS-based evaluation.
- Implement conversational memory and multi-turn question answering.
- Support multiple document uploads.
- Add document comparison and summarization.
- Explore hybrid search combining semantic and keyword retrieval.
- Add OCR support for scanned documents.
- Improve retrieval through reranking.
- Add authentication and user-specific document management.
- Implement persistent vector storage for reusable document indexes.

---

## 👨‍💻 Author

**Rohit**

GitHub: [@ro-hitk1](https://github.com/ro-hitk1)

---

## 📄 License

This project is intended for educational and portfolio purposes. Add an appropriate open-source license if you intend to permit reuse, modification, and redistribution.

---

⭐ If you find this project useful, consider giving the repository a star!
