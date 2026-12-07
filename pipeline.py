"""Orchestrates the independently configurable RAG modules."""
from dotenv import load_dotenv
from config import RAGConfig
from ingestion import load_documents
from chunking import create_chunks
from embeddings import create_embedding_model
from vectorstore import create_faiss_index
from retrieval import (
    create_bm25_retriever, create_reranker, create_compressor, DocumentRetriever
)
from query import rewrite_query
from generation import create_llm, create_prompt, generate_answer

class RAGPipeline:
    def __init__(self, config=None):
        load_dotenv()
        self.config = config or RAGConfig()
        self.documents = []
        self.chunks = []
        self.parent_store = {}
        self.embeddings = None
        self.vector_store = None
        self.bm25_retriever = None
        self.retriever = None
        self.llm = None
        self.prompt = None

    def ingest(self, paths):
        self.documents = load_documents(
            paths,
            enable_ocr=self.config.enable_ocr,
            ocr_language=self.config.ocr_language
        )
        return self.documents

    def index(self):
        if not self.documents:
            raise ValueError("Run ingest() before index().")
        self.embeddings = create_embedding_model(self.config)
        self.chunks, self.parent_store = create_chunks(
            self.documents, self.config, self.embeddings
        )
        self.vector_store = create_faiss_index(self.chunks, self.embeddings)
        self.bm25_retriever = create_bm25_retriever(
            self.chunks, self.config.keyword_top_k
        )
        self.llm = create_llm(self.config)
        self.prompt = create_prompt()
        reranker = create_reranker(self.config)
        compressor_model = None
        if (reranker is not None and
                self.config.compression_model == self.config.reranker_model):
            compressor_model = reranker.model

        self.retriever = DocumentRetriever(
            self.vector_store,
            self.bm25_retriever,
            self.config,
            reranker=reranker,
            parent_store=self.parent_store,
            compressor=create_compressor(self.config, model=compressor_model)
        )
        return self

    def ask(self, question, metadata_filters=None):
        if self.retriever is None:
            raise ValueError("Run index() before ask().")
        search_question = question
        if self.config.enable_query_rewrite:
            search_question = rewrite_query(question, self.llm)
        documents = self.retriever.search(search_question, metadata_filters=metadata_filters)
        return generate_answer(question, documents, self.llm, self.prompt)
