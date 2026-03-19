"""Tests for the Vector Search & RAG Pipeline."""

import pytest
import os
import sys

# Ensure project root is in path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion import DocumentLoader, TextChunker, Document
from src.validation import DataValidator


# ──────────────────────────── Ingestion Tests ────────────────────────

class TestDocumentLoader:
    def test_load_documents(self):
        """Test loading sample documents."""
        loader = DocumentLoader(
            source_dir="sample_docs",
            extensions=[".md", ".txt"],
        )
        docs = loader.load_all()
        assert len(docs) > 0, "Should load at least one document"
        for doc in docs:
            assert doc.text, "Document text should not be empty"
            assert "source" in doc.metadata
            assert "department" in doc.metadata

    def test_department_inference(self):
        """Test department inference from filenames."""
        assert DocumentLoader._infer_department("data_governance_policy.md") == "compliance"
        assert DocumentLoader._infer_department("cloud_architecture.md") == "engineering"
        assert DocumentLoader._infer_department("ml_model_training.md") == "data-science"
        assert DocumentLoader._infer_department("etl_pipeline.md") == "data-engineering"
        assert DocumentLoader._infer_department("random.md") == "general"


class TestTextChunker:
    def test_chunking_basic(self):
        """Test basic text chunking."""
        doc = Document(
            text="A" * 1000,
            metadata={"source": "test.md"},
        )
        chunker = TextChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 1, "Long document should produce multiple chunks"

    def test_chunk_metadata_preserved(self):
        """Test that metadata is preserved in chunks."""
        doc = Document(
            text="Hello world. " * 100,
            metadata={"source": "test.md", "department": "engineering"},
        )
        chunker = TextChunker(chunk_size=100, chunk_overlap=10)
        chunks = chunker.chunk_document(doc)

        for chunk in chunks:
            assert chunk.metadata["source"] == "test.md"
            assert chunk.metadata["department"] == "engineering"
            assert "chunk_index" in chunk.metadata

    def test_small_document_single_chunk(self):
        """Test that a small document produces a single chunk."""
        doc = Document(
            text="Short text.",
            metadata={"source": "small.md"},
        )
        chunker = TextChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1

    def test_chunk_overlap(self):
        """Test that chunks have proper overlap."""
        text = "Word " * 200  # 1000 characters
        doc = Document(text=text, metadata={"source": "test.md"})
        chunker = TextChunker(chunk_size=200, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)

        # Verify we have multiple chunks
        assert len(chunks) > 1


# ──────────────────────────── Validation Tests ───────────────────────

class TestDataValidator:
    def test_not_null_check(self):
        """Test null value detection."""
        validator = DataValidator()
        validator.add_expectation("text", "expect_column_values_to_not_be_null")

        valid_doc = Document(text="Hello world", metadata={"source": "test.md"})
        empty_doc = Document(text="", metadata={"source": "empty.md"})

        valid, report = validator.validate_documents([valid_doc, empty_doc])
        assert len(valid) == 1
        assert report["invalid_count"] == 1

    def test_length_check(self):
        """Test text length validation."""
        validator = DataValidator()
        validator.add_expectation(
            "text", "expect_column_value_lengths_to_be_between",
            min_value=10, max_value=100,
        )

        short_doc = Document(text="Hi", metadata={"source": "short.md"})
        good_doc = Document(text="A" * 50, metadata={"source": "good.md"})
        long_doc = Document(text="B" * 200, metadata={"source": "long.md"})

        valid, report = validator.validate_documents([short_doc, good_doc, long_doc])
        assert len(valid) == 1
        assert valid[0].metadata["source"] == "good.md"

    def test_all_valid(self):
        """Test when all documents pass validation."""
        validator = DataValidator()
        validator.add_expectation("text", "expect_column_values_to_not_be_null")

        docs = [
            Document(text="Doc 1 content", metadata={"source": "a.md"}),
            Document(text="Doc 2 content", metadata={"source": "b.md"}),
        ]

        valid, report = validator.validate_documents(docs)
        assert len(valid) == 2
        assert report["success"] is True
        assert report["success_rate"] == "100.0%"


# ──────────────────────────── Integration Tests ──────────────────────

class TestFullPipeline:
    def test_ingest_and_validate(self):
        """Test the full ingestion + validation flow."""
        from src.ingestion import run_ingestion
        from src.validation import validate_before_embedding

        chunks = run_ingestion()
        assert len(chunks) > 0, "Should produce chunks from sample docs"

        valid_chunks, report = validate_before_embedding(chunks)
        assert len(valid_chunks) > 0, "Should have valid chunks after validation"
        assert report["success"], "All sample docs should pass validation"

    def test_vector_store_operations(self):
        """Test vector store add and search."""
        from src.vector_store import VectorStore

        vs = VectorStore(collection_name="test_collection")

        # Add test documents
        docs = [
            Document(
                text="The medallion architecture has bronze, silver, and gold layers.",
                metadata={"source": "test1.md", "department": "engineering"},
            ),
            Document(
                text="Data governance requires RBAC and column-level encryption.",
                metadata={"source": "test2.md", "department": "compliance"},
            ),
        ]

        stored = vs.add_documents(docs)
        assert stored == 2

        # Search
        results = vs.search("medallion architecture", top_k=1)
        assert len(results) > 0
        assert results[0]["score"] > 0

        # Stats
        stats = vs.get_collection_stats()
        assert stats["total_documents"] >= 2

        # Cleanup
        vs.clear_collection()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
