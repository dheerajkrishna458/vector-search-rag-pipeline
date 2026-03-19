"""
FastAPI Serving Layer — REST API for AI agent document retrieval.

Endpoints:
  POST /query           — Semantic search with optional filters
  POST /ingest          — Trigger document ingestion pipeline
  GET  /health          — Health check
  GET  /collection/stats — Vector collection statistics
"""

import logging
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.ingestion import run_ingestion
from src.vector_store import build_vector_store
from src.retrieval import build_retrieval_engine
from src.validation import validate_before_embedding
from src.rag_chain import build_rag_chain, AgentOrchestrator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ──────────────────────────── App Setup ──────────────────────────────

app = FastAPI(
    title="Vector Search & RAG Pipeline API",
    version="1.0.0",
    description=(
        "Document intelligence pipeline API — Ingest, embed, and retrieve "
        "enterprise documents via semantic search with metadata filtering. "
        "Designed for AI agent consumption with anti-hallucination safeguards."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize pipeline components
vector_store = build_vector_store()
retrieval_engine = build_retrieval_engine()
rag_chain = build_rag_chain()
agent = AgentOrchestrator(rag_chain)


# ──────────────────────────── Request/Response Models ────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., description="Natural language query", min_length=3)
    department: Optional[str] = Field(None, description="Filter by department")
    doc_type: Optional[str] = Field(None, description="Filter by document type")
    source: Optional[str] = Field(None, description="Filter by source document")
    top_k: Optional[int] = Field(5, description="Max results to return", ge=1, le=50)
    use_agent: Optional[bool] = Field(
        False, description="Route through agent orchestrator for tool selection"
    )


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[Dict[str, Any]]
    num_sources: int
    tool_used: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class IngestResponse(BaseModel):
    status: str
    documents_loaded: int
    chunks_created: int
    chunks_validated: int
    chunks_stored: int
    validation_report: Dict[str, Any]


class CollectionStats(BaseModel):
    collection_name: str
    total_documents: int
    persist_directory: str


# ──────────────────────────── Endpoints ──────────────────────────────

@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    """
    Semantic search endpoint for AI agent retrieval.

    Supports metadata filtering by department, document type, and source
    to prevent hallucination on irrelevant or stale data.
    """
    try:
        if request.use_agent:
            result = agent.route_query(request.query)
        else:
            result = rag_chain.query(
                question=request.query,
                department=request.department,
                doc_type=request.doc_type,
            )

        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sources=result.get("sources", []),
            num_sources=result.get("num_sources", 0),
            tool_used=result.get("tool_used"),
            metadata=result.get("metadata"),
        )
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents():
    """
    Trigger the document ingestion pipeline:
    1. Load documents from source directory
    2. Chunk into overlapping segments
    3. Validate with Great Expectations rules
    4. Embed and store in vector database
    """
    try:
        # Step 1 & 2: Load and chunk
        chunks = run_ingestion()
        total_chunks = len(chunks)

        if not chunks:
            return IngestResponse(
                status="no_documents",
                documents_loaded=0,
                chunks_created=0,
                chunks_validated=0,
                chunks_stored=0,
                validation_report={"message": "No documents found"},
            )

        # Step 3: Validate
        valid_chunks, validation_report = validate_before_embedding(chunks)

        # Step 4: Embed and store
        stored = vector_store.add_documents(valid_chunks)

        return IngestResponse(
            status="success",
            documents_loaded=len(set(c.metadata["source"] for c in chunks)),
            chunks_created=total_chunks,
            chunks_validated=len(valid_chunks),
            chunks_stored=stored,
            validation_report=validation_report,
        )
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collection/stats", response_model=CollectionStats)
def get_collection_stats():
    """Get statistics about the vector collection."""
    stats = vector_store.get_collection_stats()
    return CollectionStats(**stats)


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "vector-search-rag-pipeline",
        "version": "1.0.0",
    }


@app.get("/")
def root():
    return {
        "service": "Vector Search & RAG Pipeline",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "running",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=True)
