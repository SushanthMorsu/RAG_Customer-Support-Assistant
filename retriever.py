"""
retriever.py — Semantic Retrieval Layer
Queries ChromaDB and returns ranked, relevant chunks for a user query.
"""

import logging
from typing import Optional
from ingest import get_chroma_collection
import config

logger = logging.getLogger(__name__)


# ─── Data Structures ──────────────────────────────────────────────────────────

class RetrievalResult:
    """Holds retrieved context chunks with their relevance scores."""

    def __init__(self, chunks: list[str], distances: list[float],
                 ids: list[str]):
        self.chunks    = chunks      # list of text chunks
        self.distances = distances   # cosine distances (lower = more similar)
        self.ids       = ids         # chunk IDs
        self.top_score = 1 - distances[0] if distances else 0.0  # similarity

    @property
    def context(self) -> str:
        """Concatenate retrieved chunks into a single context string."""
        return "\n\n---\n\n".join(self.chunks)

    @property
    def is_confident(self) -> bool:
        """True if the top retrieved chunk meets the confidence threshold."""
        return self.top_score >= config.CONFIDENCE_THRESHOLD

    def __repr__(self):
        return (f"RetrievalResult(chunks={len(self.chunks)}, "
                f"top_score={self.top_score:.3f}, "
                f"confident={self.is_confident})")


# ─── Retriever ────────────────────────────────────────────────────────────────

class Retriever:
    """Semantic retriever backed by ChromaDB."""

    def __init__(self, top_k: int = config.TOP_K_RESULTS):
        self.collection = get_chroma_collection()
        self.top_k      = top_k
        logger.info(f"Retriever ready — collection has "
                    f"{self.collection.count()} chunks, top_k={top_k}")

    def retrieve(self, query: str,
                 top_k: Optional[int] = None) -> RetrievalResult:
        """
        Run semantic search for `query` and return top-k chunks.

        Args:
            query:  User's natural-language question.
            top_k:  Override default top-k for this call.

        Returns:
            RetrievalResult with ranked chunks and similarity scores.
        """
        k = top_k or self.top_k

        if self.collection.count() == 0:
            logger.warning("Collection is empty — please run ingest.py first.")
            return RetrievalResult([], [], [])

        results = self.collection.query(
            query_texts=[query],
            n_results=min(k, self.collection.count())
        )

        chunks    = results["documents"][0]
        distances = results["distances"][0]
        ids       = results["ids"][0]

        result = RetrievalResult(chunks, distances, ids)
        logger.info(f"Query: '{query[:60]}...' → {result}")
        return result

    def retrieve_with_filter(self, query: str,
                             metadata_filter: dict) -> RetrievalResult:
        """
        Retrieve with a ChromaDB metadata filter (e.g. section-based).
        Useful for multi-document setups.
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=self.top_k,
            where=metadata_filter
        )
        chunks    = results["documents"][0]
        distances = results["distances"][0]
        ids       = results["ids"][0]
        return RetrievalResult(chunks, distances, ids)


if __name__ == "__main__":
    r = Retriever()
    res = r.retrieve("How do I reset my password?")
    print(res)
    print("\nTop chunk:\n", res.chunks[0])
