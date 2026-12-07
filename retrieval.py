"""Vector, BM25, RRF, metadata filtering, reranking and contextual compression."""
from collections import defaultdict
import re

from langchain_community.retrievers import BM25Retriever


def create_bm25_retriever(chunks, top_k=8):
    if not chunks:
        raise ValueError("Cannot build BM25 from empty chunks.")
    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = top_k
    return retriever


def _matches_value(actual, expected):
    if isinstance(expected, dict):
        for operator, value in expected.items():
            if operator == "eq" and actual != value:
                return False
            if operator == "in" and actual not in value:
                return False
            if operator == "gte":
                try:
                    if actual is None or float(actual) < float(value):
                        return False
                except (TypeError, ValueError):
                    return False
            if operator == "lte":
                try:
                    if actual is None or float(actual) > float(value):
                        return False
                except (TypeError, ValueError):
                    return False
        return True
    if isinstance(expected, (list, tuple, set)):
        return actual in expected
    return actual == expected


def metadata_matches(document, filters):
    metadata = document.metadata or {}
    for key, expected in (filters or {}).items():
        if expected is None or expected == "":
            continue
        if not _matches_value(metadata.get(key), expected):
            return False
    return True


def reciprocal_rank_fusion(rankings, constant=60):
    scores, docs = defaultdict(float), {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = (doc.metadata.get("source"), doc.metadata.get("page"),
                   doc.metadata.get("parent_id"), doc.page_content)
            scores[key] += 1.0 / (constant + rank)
            docs[key] = doc
    return sorted(docs.values(), key=lambda d: scores[
        (d.metadata.get("source"), d.metadata.get("page"),
         d.metadata.get("parent_id"), d.page_content)
    ], reverse=True)


class CrossEncoderReranker:
    def __init__(self, model_name):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query, documents, top_k):
        if not documents:
            return []
        scores = self.model.predict([(query, d.page_content) for d in documents])
        ranked = sorted(zip(documents, scores),
                        key=lambda item: float(item[1]), reverse=True)
        return [doc for doc, _ in ranked[:top_k]]


class ContextualCompressor:
    """Extract query-relevant sentences using a cross-encoder.

    This is extractive compression: it preserves original sentence wording and
    metadata. It does not generate paraphrases.
    """
    def __init__(self, model_name, top_k_sentences=5, min_score=-2.0,
                 min_chars=80, model=None):
        if model is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(model_name)
        self.model = model
        self.top_k_sentences = max(1, int(top_k_sentences))
        self.min_score = float(min_score)
        self.min_chars = max(1, int(min_chars))

    @staticmethod
    def _sentences(text):
        pieces = re.split(r"(?<=[.!?])\\s+|\\n+", text or "")
        return [p.strip() for p in pieces if p.strip()]

    def compress(self, query, documents):
        from langchain_core.documents import Document
        compressed = []
        for doc in documents:
            sentences = self._sentences(doc.page_content)
            if len(sentences) <= 1:
                if doc.page_content.strip():
                    compressed.append(doc)
                continue

            scores = self.model.predict([(query, sentence) for sentence in sentences])
            ranked = sorted(enumerate(scores),
                            key=lambda item: float(item[1]), reverse=True)
            chosen = [i for i, score in ranked[:self.top_k_sentences]
                      if float(score) >= self.min_score]

            # Avoid dropping all evidence due to a model-specific score scale.
            if not chosen:
                chosen = [ranked[0][0]]
            chosen.sort()
            text = " ".join(sentences[i] for i in chosen)

            # Compression must not produce a tiny fragment when the source is short.
            if len(text) < self.min_chars and len(doc.page_content) <= self.min_chars * 2:
                text = doc.page_content

            if text.strip():
                compressed.append(Document(
                    page_content=text,
                    metadata=dict(doc.metadata or {})
                ))
        return compressed


class DocumentRetriever:
    def __init__(self, vector_store, bm25_retriever, config,
                 reranker=None, parent_store=None, compressor=None):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.config = config
        self.reranker = reranker
        self.parent_store = parent_store or {}
        self.compressor = compressor

    def search(self, query, metadata_filters=None):
        mode = self.config.retrieval_mode.lower()
        filters = dict(self.config.metadata_filter or {})
        filters.update(metadata_filters or {})
        rankings = []

        if mode in {"vector", "hybrid"}:
            vector_docs = self.vector_store.similarity_search(
                query, k=self.config.vector_top_k
            )
            rankings.append([d for d in vector_docs if metadata_matches(d, filters)])

        if mode in {"keyword", "hybrid"}:
            self.bm25_retriever.k = self.config.keyword_top_k
            keyword_docs = self.bm25_retriever.invoke(query)
            rankings.append([d for d in keyword_docs if metadata_matches(d, filters)])

        if not rankings:
            raise ValueError("retrieval_mode must be vector, keyword or hybrid.")

        candidates = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(
            rankings, self.config.rrf_constant
        )
        candidates = candidates[:self.config.candidate_top_k]

        if self.reranker:
            selected = self.reranker.rerank(query, candidates, self.config.final_top_k)
        else:
            selected = candidates[:self.config.final_top_k]

        if self.parent_store:
            expanded, seen = [], set()
            for child in selected:
                parent_id = child.metadata.get("parent_id")
                if parent_id in self.parent_store and parent_id not in seen:
                    parent = self.parent_store[parent_id]
                    if metadata_matches(parent, filters):
                        expanded.append(parent)
                        seen.add(parent_id)
            selected = expanded

        if self.compressor and selected:
            selected = self.compressor.compress(query, selected)

        return selected


def create_reranker(config):
    if not config.enable_reranking:
        return None
    return CrossEncoderReranker(config.reranker_model)


def create_compressor(config, model=None):
    if not getattr(config, "enable_contextual_compression", False):
        return None
    return ContextualCompressor(
        config.compression_model,
        config.compression_top_k_sentences,
        config.compression_min_score,
        config.compression_min_chars,
        model=model,
    )
