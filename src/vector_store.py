"""
Vector Store — ChromaDB integration (local substitute for Pinecone).

Handles embedding generation, storage, and retrieval from ChromaDB.
"""

import logging
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from src.ingestion import Document, load_config

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper around sentence-transformers for generating embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
            logger.info(f"Loaded embedding model: {model_name}")
        else:
            self.model = None
            logger.warning(
                "sentence-transformers not installed. "
                "Using fallback hash-based embeddings for demo."
            )

    def encode(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        if self.model:
            embeddings = self.model.encode(texts, show_progress_bar=True)
            return embeddings.tolist()
        else:
            # Fallback: deterministic hash-based embeddings for demo
            import hashlib
            embeddings = []
            for text in texts:
                h = hashlib.sha256(text.encode()).hexdigest()
                embedding = [int(h[i:i+2], 16) / 255.0 for i in range(0, 128, 2)]
                embeddings.append(embedding)
            return embeddings


class VectorStore:
    """ChromaDB vector store for document embeddings."""

    def __init__(
        self,
        collection_name: str = "enterprise_docs",
        persist_directory: str = "./chroma_db",
        embedding_model_name: str = "all-MiniLM-L6-v2",
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Initialize ChromaDB client
        self.client = chromadb.Client(ChromaSettings(
            anonymized_telemetry=False,
        ))

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Initialize embedding model
        self.embedding_model = EmbeddingModel(embedding_model_name)
        logger.info(
            f"VectorStore initialized: collection='{collection_name}', "
            f"persist='{persist_directory}'"
        )

    def add_documents(self, chunks: List[Document]) -> int:
        """
        Embed and store document chunks in ChromaDB.
        Returns number of chunks stored.
        """
        if not chunks:
            logger.warning("No chunks to add.")
            return 0

        texts = [chunk.text for chunk in chunks]
        metadatas = []
        ids = []

        for i, chunk in enumerate(chunks):
            # ChromaDB requires string metadata values
            meta = {
                k: str(v) for k, v in chunk.metadata.items()
                if v is not None
            }
            metadatas.append(meta)
            ids.append(f"{meta.get('content_hash', 'doc')}_{meta.get('chunk_index', i)}")

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_model.encode(texts)

        # Upsert into ChromaDB
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(f"Stored {len(chunks)} chunks in collection '{self.collection_name}'")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search with optional metadata filtering.

        Args:
            query: Natural language query string
            top_k: Number of results to return
            score_threshold: Minimum similarity score (0-1, higher = more similar)
            metadata_filter: Dict of metadata key-value pairs to filter on

        Returns:
            List of result dicts with 'text', 'metadata', and 'score' keys
        """
        query_embedding = self.embedding_model.encode([query])[0]

        # Build ChromaDB where clause for metadata filtering
        where_clause = None
        if metadata_filter:
            if len(metadata_filter) == 1:
                key, value = list(metadata_filter.items())[0]
                where_clause = {key: {"$eq": value}}
            else:
                where_clause = {
                    "$and": [
                        {key: {"$eq": value}}
                        for key, value in metadata_filter.items()
                    ]
                }

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        # Format results
        formatted = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            # ChromaDB returns cosine distance, convert to similarity
            similarity = 1 - distance

            if similarity >= score_threshold:
                formatted.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": round(similarity, 4),
                    "id": results["ids"][0][i],
                })

        logger.info(
            f"Search returned {len(formatted)} results "
            f"(query='{query[:50]}...', top_k={top_k})"
        )
        return formatted

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector collection."""
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "total_documents": count,
            "persist_directory": self.persist_directory,
        }

    def clear_collection(self):
        """Delete all documents from the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Cleared collection '{self.collection_name}'")


def build_vector_store(config_path: str = "config.yaml") -> VectorStore:
    """Factory function to create a VectorStore from config."""
    config = load_config(config_path)
    vs_cfg = config["vector_store"]
    ing_cfg = config["ingestion"]

    return VectorStore(
        collection_name=vs_cfg["collection_name"],
        persist_directory=vs_cfg["persist_directory"],
        embedding_model_name=ing_cfg["encoding_model"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.ingestion import run_ingestion

    # Ingest and embed
    chunks = run_ingestion()
    vs = build_vector_store()
    vs.add_documents(chunks)

    # Test search
    print("\n" + "=" * 60)
    results = vs.search("What is the medallion architecture?", top_k=3)
    for r in results:
        print(f"\n[Score: {r['score']}] Source: {r['metadata']['source']}")
        print(f"  {r['text'][:150]}...")

    print(f"\nCollection stats: {vs.get_collection_stats()}")
