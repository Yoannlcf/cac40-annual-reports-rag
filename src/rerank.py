"""Re-ranking: read the question and a chunk TOGETHER to judge relevance.

BM25 and embeddings score the question and each chunk separately (fast,
so they can scan 14 000 chunks). A cross-encoder reads the pair
(question, chunk) in one pass: much better at judging "does this chunk
answer this question?", but too slow for the whole corpus. So we use it
on the best candidates of the hybrid search only, and keep its order.

Model: a multilingual MiniLM cross-encoder (reads French), chosen with
src/evaluate_context.py. Change it with RAG_RERANK_MODEL ("none" = off).
"""

from src.config import RERANK_MODEL


class Reranker:
    """Thin wrapper around a sentence-transformers CrossEncoder (imported
    lazily: slow to load, and the tests use a fake one)."""

    def __init__(self, model_name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, question: str, texts: list[str]) -> list[float]:
        """One relevance score per text, higher = more relevant."""
        scores = self.model.predict([(question, t) for t in texts], batch_size=16)
        return [float(s) for s in scores]


def load_reranker(model_name: str = RERANK_MODEL) -> "Reranker | None":
    """The configured re-ranker, or None when re-ranking is turned off."""
    return None if model_name.lower() == "none" else Reranker(model_name)
