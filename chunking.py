"""Chunking strategies: recursive, semantic sentence grouping, parent-child."""
import re
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def recursive_chunking(documents, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_documents(documents), {}

def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

def semantic_chunking(documents, embeddings, similarity_threshold=0.78,
                      min_chunk_size=250, max_chunk_size=1200):
    """Group adjacent sentences based on cosine similarity of their embeddings."""
    output = []
    for doc in documents:
        sentences = _sentences(doc.page_content)
        if not sentences:
            continue
        vectors = np.asarray(embeddings.embed_documents(sentences), dtype=float)
        groups, current = [], [sentences[0]]
        for i in range(1, len(sentences)):
            a, b = vectors[i - 1], vectors[i]
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            similarity = float(np.dot(a, b) / denom) if denom else 0.0
            candidate = " ".join(current + [sentences[i]])
            if similarity >= similarity_threshold and len(candidate) <= max_chunk_size:
                current.append(sentences[i])
            else:
                groups.append(current)
                current = [sentences[i]]
        groups.append(current)

        # Merge short groups only within the current source document.
        merged = []
        for group in groups:
            text = " ".join(group)
            if merged and len(text) < min_chunk_size:
                merged[-1] += " " + text
            else:
                merged.append(text)
        for idx, text in enumerate(merged):
            output.append(Document(page_content=text, metadata={
                **doc.metadata, "chunk_id": idx, "chunking": "semantic"
            }))
    return output, {}

def parent_document_chunking(documents, parent_size=2000, child_size=500, overlap=80):
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_size, chunk_overlap=min(overlap, parent_size // 4)
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_size, chunk_overlap=min(overlap, child_size // 4)
    )
    children, parent_store = [], {}
    parent_number = 0
    for doc in documents:
        for parent in parent_splitter.split_documents([doc]):
            parent_id = f"parent-{parent_number}"
            parent_number += 1
            parent_store[parent_id] = parent
            for child in child_splitter.split_documents([parent]):
                children.append(Document(
                    page_content=child.page_content,
                    metadata={**child.metadata, "parent_id": parent_id,
                              "chunking": "parent-child"}
                ))
    return children, parent_store

def create_chunks(documents, config, embeddings=None):
    strategy = config.chunking_strategy.lower()
    if strategy == "recursive":
        return recursive_chunking(documents, config.chunk_size, config.chunk_overlap)
    if strategy == "semantic":
        if embeddings is None:
            raise ValueError("Semantic chunking requires embeddings.")
        return semantic_chunking(
            documents, embeddings,
            config.semantic_similarity_threshold,
            config.semantic_min_chunk_size,
            config.semantic_max_chunk_size
        )
    if strategy in {"parent", "parent_document"}:
        return parent_document_chunking(
            documents, config.parent_chunk_size, config.child_chunk_size
        )
    raise ValueError(f"Unknown chunking strategy: {strategy}")
