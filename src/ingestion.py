"""
Document Ingestion Pipeline — Loads, chunks, and embeds enterprise documents.

Supports: .txt, .md files (extensible to PDF/HTML via additional loaders)
Embedding Model: sentence-transformers/all-MiniLM-L6-v2
"""

import os
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load pipeline configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class Document:
    """Represents a loaded document with metadata."""

    def __init__(self, text: str, metadata: Dict[str, Any]):
        self.text = text
        self.metadata = metadata

    def __repr__(self):
        return f"Document(source={self.metadata.get('source', 'unknown')}, chars={len(self.text)})"


class DocumentLoader:
    """Loads documents from the source directory."""

    def __init__(self, source_dir: str, extensions: List[str]):
        self.source_dir = Path(source_dir)
        self.extensions = extensions

    def load_all(self) -> List[Document]:
        """Load all documents from the source directory."""
        documents = []
        for ext in self.extensions:
            for filepath in self.source_dir.glob(f"*{ext}"):
                doc = self._load_file(filepath)
                if doc:
                    documents.append(doc)
        logger.info(f"Loaded {len(documents)} documents from {self.source_dir}")
        return documents

    def _load_file(self, filepath: Path) -> Optional[Document]:
        """Load a single file and extract metadata."""
        try:
            text = filepath.read_text(encoding="utf-8")
            stat = filepath.stat()

            metadata = {
                "source": filepath.name,
                "file_path": str(filepath),
                "doc_type": filepath.suffix.lstrip("."),
                "department": self._infer_department(filepath.name),
                "last_updated": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
                "file_size_bytes": stat.st_size,
                "content_hash": hashlib.md5(text.encode()).hexdigest(),
            }
            return Document(text=text, metadata=metadata)
        except Exception as e:
            logger.error(f"Failed to load {filepath}: {e}")
            return None

    @staticmethod
    def _infer_department(filename: str) -> str:
        """Infer department from filename keywords."""
        name_lower = filename.lower()
        if "governance" in name_lower or "policy" in name_lower:
            return "compliance"
        elif "architecture" in name_lower or "cloud" in name_lower:
            return "engineering"
        elif "ml" in name_lower or "model" in name_lower:
            return "data-science"
        elif "etl" in name_lower or "troubleshoot" in name_lower:
            return "data-engineering"
        return "general"


class TextChunker:
    """Chunks documents into fixed-size overlapping segments."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> List[Document]:
        """Split a document into chunks with metadata preserved."""
        text = document.text
        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try splitting at a paragraph or sentence boundary
            if end < len(text):
                # Look for paragraph break
                para_break = text.rfind("\n\n", start, end)
                if para_break > start:
                    end = para_break + 2
                else:
                    # Look for sentence boundary
                    sent_break = text.rfind(". ", start, end)
                    if sent_break > start:
                        end = sent_break + 2

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_metadata = {
                    **document.metadata,
                    "chunk_index": chunk_index,
                    "chunk_start": start,
                    "chunk_end": end,
                }
                chunks.append(Document(text=chunk_text, metadata=chunk_metadata))
                chunk_index += 1

            start = end - self.chunk_overlap

        logger.info(
            f"Chunked {document.metadata['source']} into {len(chunks)} chunks "
            f"(size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        return chunks

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk multiple documents."""
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        logger.info(f"Total chunks across all documents: {len(all_chunks)}")
        return all_chunks


def run_ingestion(config_path: str = "config.yaml") -> List[Document]:
    """
    Full ingestion pipeline:
    1. Load documents from source directory
    2. Chunk into overlapping segments
    3. Return chunks ready for embedding

    Returns list of Document chunks.
    """
    config = load_config(config_path)
    ingestion_cfg = config["ingestion"]

    # Load
    loader = DocumentLoader(
        source_dir=ingestion_cfg["source_directory"],
        extensions=ingestion_cfg["supported_extensions"],
    )
    documents = loader.load_all()

    if not documents:
        logger.warning("No documents found for ingestion.")
        return []

    # Chunk
    chunker = TextChunker(
        chunk_size=ingestion_cfg["chunk_size"],
        chunk_overlap=ingestion_cfg["chunk_overlap"],
    )
    chunks = chunker.chunk_documents(documents)

    logger.info(f"Ingestion complete: {len(documents)} docs → {len(chunks)} chunks")
    return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    chunks = run_ingestion()
    for chunk in chunks[:3]:
        print(f"\n--- {chunk.metadata['source']} [chunk {chunk.metadata['chunk_index']}] ---")
        print(chunk.text[:200] + "...")
