"""
Airflow DAG — Nightly document re-ingestion pipeline.

Orchestrates:
1. Document loading from source directory
2. Schema validation via Great Expectations
3. Embedding generation
4. Vector store upsert
5. Stale document cleanup

Schedule: Daily at 2:00 AM UTC
"""

from datetime import datetime, timedelta

# ──────────────────────────── DAG Configuration ──────────────────────
# Note: This DAG is designed to run in an Apache Airflow environment.
# For local testing, you can run the individual tasks directly via
# the src/ modules. The DAG definition below follows Airflow best
# practices for production deployment.

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    from airflow.operators.dummy import DummyOperator
    from airflow.utils.dates import days_ago
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False
    # Provide stub classes for local testing
    class DAG:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass

    class PythonOperator:
        def __init__(self, *args, **kwargs): pass

    class DummyOperator:
        def __init__(self, *args, **kwargs): pass


# ──────────────────────────── Task Functions ─────────────────────────

def task_load_documents(**context):
    """Task 1: Load documents from source directory."""
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from src.ingestion import run_ingestion

    chunks = run_ingestion()
    # Push to XCom for downstream tasks
    context["ti"].xcom_push(key="chunk_count", value=len(chunks))
    print(f"✅ Loaded and chunked {len(chunks)} document segments")
    return len(chunks)


def task_validate_data(**context):
    """Task 2: Validate document chunks using Great Expectations rules."""
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from src.ingestion import run_ingestion
    from src.validation import validate_before_embedding

    chunks = run_ingestion()
    valid_chunks, report = validate_before_embedding(chunks)

    context["ti"].xcom_push(key="valid_count", value=len(valid_chunks))
    context["ti"].xcom_push(key="validation_success", value=report["success"])

    print(f"✅ Validation: {len(valid_chunks)}/{len(chunks)} chunks passed")
    print(f"   Success rate: {report['success_rate']}")

    if not report["success"]:
        print(f"⚠️ Validation failures: {len(report['failures'])}")
        for failure in report["failures"][:5]:
            print(f"   - {failure['document']}: {failure['message']}")

    return report


def task_embed_and_store(**context):
    """Task 3: Generate embeddings and store in vector database."""
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from src.ingestion import run_ingestion
    from src.validation import validate_before_embedding
    from src.vector_store import build_vector_store

    # Re-run ingestion and validation (idempotent)
    chunks = run_ingestion()
    valid_chunks, _ = validate_before_embedding(chunks)

    # Clear and re-index
    vs = build_vector_store()
    vs.clear_collection()
    stored = vs.add_documents(valid_chunks)

    context["ti"].xcom_push(key="stored_count", value=stored)
    print(f"✅ Stored {stored} chunks in vector database")
    return stored


def task_verify_index(**context):
    """Task 4: Verify the vector index is healthy with test queries."""
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from src.vector_store import build_vector_store

    vs = build_vector_store()
    stats = vs.get_collection_stats()

    if stats["total_documents"] == 0:
        raise ValueError("Vector index is empty after re-ingestion!")

    # Run smoke test queries
    test_queries = [
        "data governance policy",
        "medallion architecture",
        "ML model deployment",
    ]
    for query in test_queries:
        results = vs.search(query, top_k=1)
        if not results:
            print(f"⚠️ No results for test query: '{query}'")

    print(f"✅ Index verification passed: {stats['total_documents']} documents")
    return stats


# ──────────────────────────── DAG Definition ─────────────────────────

default_args = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "email": ["mekaladheeraj2000@gmail.com"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=1),
}

with DAG(
    dag_id="document_reingestion",
    default_args=default_args,
    description="Nightly document re-ingestion into vector store with validation",
    schedule_interval="0 2 * * *",  # Daily at 2 AM UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["rag", "vector-store", "data-quality"],
) as dag:

    start = DummyOperator(task_id="start")

    load_docs = PythonOperator(
        task_id="load_documents",
        python_callable=task_load_documents,
        provide_context=True,
    )

    validate = PythonOperator(
        task_id="validate_data",
        python_callable=task_validate_data,
        provide_context=True,
    )

    embed_store = PythonOperator(
        task_id="embed_and_store",
        python_callable=task_embed_and_store,
        provide_context=True,
    )

    verify = PythonOperator(
        task_id="verify_index",
        python_callable=task_verify_index,
        provide_context=True,
    )

    end = DummyOperator(task_id="end")

    # DAG flow: start → load → validate → embed → verify → end
    start >> load_docs >> validate >> embed_store >> verify >> end


if __name__ == "__main__":
    # Local testing — run tasks sequentially
    print("Running document re-ingestion pipeline locally...\n")

    class MockTI:
        """Mock TaskInstance for local testing."""
        _xcom = {}
        def xcom_push(self, key, value):
            self._xcom[key] = value
        def xcom_pull(self, key):
            return self._xcom.get(key)

    mock_context = {"ti": MockTI()}

    task_load_documents(**mock_context)
    task_validate_data(**mock_context)
    task_embed_and_store(**mock_context)
    task_verify_index(**mock_context)

    print("\n✅ Pipeline completed successfully!")
