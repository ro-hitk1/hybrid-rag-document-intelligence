"""Optional cross-encoder reranking stage."""

class CrossEncoderReranker:
    def __init__(self, model_name):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query, documents, top_k):
        if not documents:
            return []
        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(documents, scores),
                        key=lambda item: float(item[1]), reverse=True)
        return [doc for doc, _ in ranked[:top_k]]


def create_reranker(config):
    if not config.enable_reranking:
        return None
    return CrossEncoderReranker(config.reranker_model)
