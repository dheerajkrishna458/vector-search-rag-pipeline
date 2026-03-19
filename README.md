# Vector Search & RAG Pipeline

An enterprise document intelligence pipeline that ingests, chunks, embeds, and serves enterprise documents via semantic search for AI agent consumption — with anti-hallucination safeguards and data quality validation.

## Architecture

```
┌──────────────┐    ┌──────────────┐    ┌──────────────────┐
│  Enterprise  │───▶│  Ingestion   │───▶│  Great           │
│  Documents   │    │  Pipeline    │    │  Expectations    │
│  (MD/TXT/PDF)│    │  (Load+Chunk)│    │  Validation      │
└──────────────┘    └──────────────┘    └────────┬─────────┘
                                                 │
                    ┌──────────────┐    ┌────────▼─────────┐
                    │  FastAPI     │◀───│  ChromaDB        │
                    │  Serving     │    │  Vector Store     │
                    │  Endpoint    │    │  (Embeddings)     │
                    └──────┬───────┘    └──────────────────┘
                           │
              ┌────────────▼────────────┐
              │   LangChain Agent       │
              │   Orchestrator          │
              ├─────────┬──────┬────────┤
              │ Vector  │ SQL  │ Human  │
              │ Search  │Lookup│Escalate│
              └─────────┴──────┴────────┘
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **Vector Database** | ChromaDB (local substitute for Pinecone) |
| **Embeddings** | sentence-transformers (all-MiniLM-L6-v2) |
| **RAG Framework** | LangChain |
| **API Layer** | FastAPI |
| **Data Validation** | Great Expectations |
| **Orchestration** | Apache Airflow (nightly re-ingestion DAG) |
| **Configuration** | YAML-driven pipeline config |

## Features

- **Document ingestion pipeline** — loads, chunks (with overlap), and embeds enterprise documents
- **Semantic search** with cosine similarity scoring
- **Metadata filtering** — filter by department, doc type, source to prevent hallucination
- **Staleness filtering** — exclude documents older than configurable threshold
- **Great Expectations validation** — schema checks before embedding to ensure index consistency
- **Multi-tool agent orchestrator** — routes queries to vector search, SQL lookup, or human escalation
- **Airflow DAG** for automated nightly re-ingestion with verification
- **FastAPI serving** for AI agent consumption

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the ingestion pipeline (loads sample_docs → ChromaDB)
python -c "from src.ingestion import run_ingestion; from src.vector_store import build_vector_store; vs = build_vector_store(); vs.add_documents(run_ingestion())"

# Start the API server
python src/api.py

# Query the API
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the medallion architecture?", "top_k": 3}'
```

**API Docs**: http://localhost:8001/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/query` | Semantic search with optional metadata filters |
| POST | `/ingest` | Trigger document ingestion pipeline |
| GET | `/collection/stats` | Vector collection statistics |
| GET | `/health` | Health check |

### Query Example

```json
{
  "query": "What are the data governance requirements?",
  "department": "compliance",
  "top_k": 5,
  "use_agent": true
}
```

## Airflow DAG

The `document_reingestion` DAG runs nightly and executes:
1. **load_documents** — Load and chunk documents from source
2. **validate_data** — Run Great Expectations validation suite
3. **embed_and_store** — Generate embeddings and upsert to ChromaDB
4. **verify_index** — Smoke test queries to verify index health

Run locally: `python dags/reingestion_dag.py`

## Running Tests

```bash
pytest tests/ -v
```

## Project Structure

```
├── config.yaml              # Pipeline configuration
├── sample_docs/             # Enterprise documents for demo
├── src/
│   ├── ingestion.py         # Document loading + chunking
│   ├── vector_store.py      # ChromaDB embeddings + search
│   ├── retrieval.py         # Metadata filtering + staleness checks
│   ├── rag_chain.py         # LangChain RAG chain + agent orchestrator
│   ├── validation.py        # Great Expectations data quality
│   └── api.py               # FastAPI serving layer
├── dags/
│   └── reingestion_dag.py   # Airflow nightly DAG
└── tests/
    └── test_pipeline.py     # Full test suite
```

## License

MIT
