"""
Retrieval Module — Semantic search with metadata filtering.

Provides a high-level interface for retrieving contextually relevant
documents from the vector store, with anti-hallucination safeguards.
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone, timedelta

from src.vector_store import VectorStore, build_vector_store
from src.ingestion import load_config

logger = logging.getLogger(__name__)


class RetrievalEngine:
    """
    Enterprise retrieval engine with metadata filtering
    to prevent hallucination on stale or irrelevant data.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int = 5,
        score_threshold: float = 0.7,
        staleness_days: int = 90,
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.staleness_days = staleness_days

    def retrieve(
        self,
        query: str,
        department: Optional[str] = None,
        doc_type: Optional[str] = None,
        source: Optional[str] = None,
        max_results: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents with metadata filtering.

        Args:
            query: Natural language query
            department: Filter by department (e.g., 'engineering', 'compliance')
            doc_type: Filter by document type (e.g., 'md', 'txt')
            source: Filter by source document name
            max_results: Override default top_k

        Returns:
            List of scored, filtered results with text and metadata
        """
        # Build metadata filter
        metadata_filter = {}
        if department:
            metadata_filter["department"] = department
        if doc_type:
            metadata_filter["doc_type"] = doc_type
        if source:
            metadata_filter["source"] = source

        results = self.vector_store.search(
            query=query,
            top_k=max_results or self.top_k,
            score_threshold=self.score_threshold,
            metadata_filter=metadata_filter if metadata_filter else None,
        )

        # Apply staleness filter
        filtered_results = self._filter_stale_documents(results)

        # Add retrieval metadata
        for result in filtered_results:
            result["retrieval_metadata"] = {
                "query": query,
                "filters_applied": metadata_filter,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "total_candidates": len(results),
                "after_staleness_filter": len(filtered_results),
            }

        logger.info(
            f"Retrieved {len(filtered_results)} results for query: '{query[:50]}...'"
        )
        return filtered_results

    def _filter_stale_documents(
        self, results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Filter out documents that are older than staleness threshold."""
        if not self.staleness_days:
            return results

        cutoff = datetime.now(timezone.utc) - timedelta(days=self.staleness_days)
        filtered = []

        for result in results:
            last_updated = result.get("metadata", {}).get("last_updated")
            if last_updated:
                try:
                    doc_date = datetime.fromisoformat(last_updated)
                    if doc_date >= cutoff:
                        filtered.append(result)
                    else:
                        logger.debug(
                            f"Filtered stale document: {result['metadata'].get('source')}"
                        )
                except (ValueError, TypeError):
                    # If date parsing fails, include the document
                    filtered.append(result)
            else:
                filtered.append(result)

        return filtered

    def retrieve_with_context(
        self,
        query: str,
        **kwargs,
    ) -> str:
        """
        Retrieve documents and format them as a context string
        suitable for LLM consumption in a RAG chain.
        """
        results = self.retrieve(query, **kwargs)

        if not results:
            return "No relevant documents found."

        context_parts = []
        for i, result in enumerate(results, 1):
            source = result["metadata"].get("source", "Unknown")
            score = result.get("score", 0)
            text = result["text"]
            context_parts.append(
                f"[Source {i}: {source} (relevance: {score:.2f})]\n{text}"
            )

        return "\n\n---\n\n".join(context_parts)


def build_retrieval_engine(config_path: str = "config.yaml") -> RetrievalEngine:
    """Factory function to create a RetrievalEngine from config."""
    config = load_config(config_path)
    retrieval_cfg = config["retrieval"]

    vector_store = build_vector_store(config_path)

    return RetrievalEngine(
        vector_store=vector_store,
        top_k=retrieval_cfg["top_k"],
        score_threshold=retrieval_cfg["score_threshold"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = build_retrieval_engine()

    # Test retrieval with different filters
    print("=" * 60)
    print("Query: 'data quality requirements'")
    print("=" * 60)
    results = engine.retrieve("What are the data quality requirements?")
    for r in results:
        print(f"\n[{r['score']}] {r['metadata']['source']} ({r['metadata']['department']})")
        print(f"  {r['text'][:150]}...")

    print("\n" + "=" * 60)
    print("Query with department filter: 'engineering'")
    print("=" * 60)
    results = engine.retrieve(
        "How should we deploy ML models?",
        department="engineering",
    )
    for r in results:
        print(f"\n[{r['score']}] {r['metadata']['source']}")
        print(f"  {r['text'][:150]}...")
