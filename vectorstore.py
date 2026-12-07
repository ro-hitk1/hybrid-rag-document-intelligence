"""FAISS vector index creation, persistence and loading."""
from pathlib import Path
from langchain_community.vectorstores import FAISS

def create_faiss_index(chunks, embeddings):
    if not chunks:
        raise ValueError("Cannot index an empty chunk list.")
    return FAISS.from_documents(chunks, embeddings)

def save_faiss_index(vector_store, folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(folder))

def load_faiss_index(folder, embeddings, trusted_local_index=False):
    # FAISS pickle metadata can execute code during deserialization.
    # Only set trusted_local_index=True for files you created and trust.
    return FAISS.load_local(
        str(folder),
        embeddings,
        allow_dangerous_deserialization=trusted_local_index
    )
