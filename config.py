"""Central configuration for the modular RAG application."""
from dataclasses import dataclass, field
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass
class RAGConfig:
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))

    embedding_model: str = "models/gemini-embedding-001"
    llm_model: str = "openai/gpt-oss-120b"
    temperature: float = 0.3

    # recursive | semantic | parent
    chunking_strategy: str = "recursive"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    semantic_similarity_threshold: float = 0.78
    semantic_min_chunk_size: int = 250
    semantic_max_chunk_size: int = 1200
    parent_chunk_size: int = 2000
    child_chunk_size: int = 500

    # vector | keyword | hybrid
    retrieval_mode: str = "hybrid"
    vector_top_k: int = 8
    keyword_top_k: int = 8
    candidate_top_k: int = 12
    final_top_k: int = 4
    rrf_constant: int = 60
    metadata_filter: dict = field(default_factory=dict)

    # Query-aware extractive contextual compression
    enable_contextual_compression: bool = True
    compression_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    compression_top_k_sentences: int = 5
    compression_min_score: float = -2.0
    compression_min_chars: int = 80

    enable_query_rewrite: bool = False
    enable_reranking: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    enable_embedding_cache: bool = True
    embedding_cache_path: str = ".cache/embeddings.sqlite"

    enable_ocr: bool = True
    ocr_language: str = "eng"
