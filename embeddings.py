
"""Gemini embedding model with persistent SQLite cache,
batch processing, and automatic rate-limit retry.
"""

import hashlib
import json
import sqlite3
import time
import random
from pathlib import Path

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import Embeddings


class SQLiteEmbeddingCache(Embeddings):

    def __init__(
        self,
        embedding_model,
        cache_path,
        model_name,
        batch_size=10,
        max_retries=5,
        retry_delay=55,
    ):
        self.embedding_model = embedding_model
        self.cache_path = str(cache_path)
        self.model_name = model_name

        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        Path(self.cache_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with sqlite3.connect(self.cache_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    vector TEXT NOT NULL
                )
            """)

    # -----------------------------------------------------
    # 1. GENERATE CACHE KEY
    # -----------------------------------------------------

    def _key(self, text):
        raw = self.model_name + "\0" + text

        return hashlib.sha256(
            raw.encode("utf-8")
        ).hexdigest()

    # -----------------------------------------------------
    # 2. CHECK SQLITE CACHE
    # -----------------------------------------------------

    def _get_cached_embeddings(self, keys):

        found = {}

        with sqlite3.connect(self.cache_path) as conn:

            for start in range(0, len(keys), 500):

                batch = keys[start:start + 500]

                placeholders = ",".join(
                    "?" for _ in batch
                )

                rows = conn.execute(
                    f"""
                    SELECT cache_key, vector
                    FROM embeddings
                    WHERE cache_key IN ({placeholders})
                    """,
                    batch
                ).fetchall()

                found.update({
                    key: json.loads(vector)
                    for key, vector in rows
                })

        return found

    # -----------------------------------------------------
    # 3. SAVE EMBEDDINGS TO SQLITE
    # -----------------------------------------------------

    def _save_embeddings(self, keys, vectors):

        if len(keys) != len(vectors):
            raise ValueError(
                "Embedding count does not match cache key count."
            )

        with sqlite3.connect(self.cache_path) as conn:

            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings
                (cache_key, vector)
                VALUES (?, ?)
                """,
                [
                    (key, json.dumps(vector))
                    for key, vector in zip(keys, vectors)
                ]
            )

    # -----------------------------------------------------
    # 4. RATE-LIMIT ERROR DETECTION
    # -----------------------------------------------------

    @staticmethod
    def _is_rate_limit_error(exc):

        message = str(exc).upper()

        return (
            "429" in message
            or "RESOURCE_EXHAUSTED" in message
            or "TOO MANY REQUESTS" in message
        )

    # -----------------------------------------------------
    # 5. EMBED WITH AUTOMATIC RETRY
    # -----------------------------------------------------

    def _embed_batch_with_retry(self, texts):

        for attempt in range(self.max_retries):

            try:

                return self.embedding_model.embed_documents(
                    texts
                )

            except Exception as exc:

                if not self._is_rate_limit_error(exc):
                    raise

                if attempt == self.max_retries - 1:

                    raise RuntimeError(
                        "Gemini embedding quota exceeded. "
                        "All retry attempts failed. "
                        "Check your Google API quota and billing."
                    ) from exc

                # Exponential backoff with jitter.
                wait_seconds = (
                    self.retry_delay * (2 ** attempt)
                    + random.uniform(0, 3)
                )

                print(
                    f"[Embedding Cache] Gemini rate limit reached. "
                    f"Retry {attempt + 1}/{self.max_retries} "
                    f"after {wait_seconds:.1f} seconds."
                )

                time.sleep(wait_seconds)

        raise RuntimeError("Embedding retry loop exited unexpectedly.")

    # -----------------------------------------------------
    # 6. EMBED DOCUMENTS
    # -----------------------------------------------------

    def embed_documents(self, texts):

        if not texts:
            return []

        keys = [
            self._key(text)
            for text in texts
        ]

        # Retrieve existing cached embeddings.
        found = self._get_cached_embeddings(keys)

        # Identify uncached documents.
        missing_positions = [
            i for i, key in enumerate(keys)
            if key not in found
        ]

        total_missing = len(missing_positions)

        if total_missing:
            print(
                f"[Embedding Cache] "
                f"{len(texts) - total_missing} cache hits, "
                f"{total_missing} embeddings to generate."
            )

        # Process uncached documents in batches.
        for start in range(
            0,
            total_missing,
            self.batch_size
        ):

            positions = missing_positions[
                start:start + self.batch_size
            ]

            batch_texts = [
                texts[position]
                for position in positions
            ]

            batch_keys = [
                keys[position]
                for position in positions
            ]

            print(
                f"[Embedding Cache] Processing batch "
                f"{start // self.batch_size + 1}/"
                f"{(total_missing + self.batch_size - 1) // self.batch_size}"
            )

            # Generate embeddings with retry.
            vectors = self._embed_batch_with_retry(
                batch_texts
            )

            if len(vectors) != len(positions):
                raise ValueError(
                    "Embedding model returned an unexpected "
                    "number of vectors."
                )

            # Save each successful batch immediately.
            self._save_embeddings(
                batch_keys,
                vectors
            )

            # Update local result.
            for key, vector in zip(batch_keys, vectors):
                found[key] = vector

        print(
            f"[Embedding Cache] Completed. "
            f"Total embeddings: {len(texts)}."
        )

        # Preserve original document order.
        return [
            found[key]
            for key in keys
        ]

    # -----------------------------------------------------
    # 7. EMBED QUERY
    # -----------------------------------------------------

    def embed_query(self, text):

        return self.embed_documents([text])[0]

    # -----------------------------------------------------
    # 8. FAISS CALLABLE COMPATIBILITY
    # -----------------------------------------------------

    def __call__(self, text):

        return self.embed_query(text)


# =========================================================
# 9. CREATE EMBEDDING MODEL
# =========================================================

def create_embedding_model(config):

    if not config.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing."
        )

    base = GoogleGenerativeAIEmbeddings(
        model=config.embedding_model,
        google_api_key=config.google_api_key
    )

    if config.enable_embedding_cache:

        return SQLiteEmbeddingCache(
            embedding_model=base,
            cache_path=config.embedding_cache_path,
            model_name=config.embedding_model,
            batch_size=10,
            max_retries=5,
            retry_delay=55,
        )

    return base
