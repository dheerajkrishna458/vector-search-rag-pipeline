"""
RAG Chain — LangChain-based Retrieval-Augmented Generation with agent orchestration.

Integrates vector retrieval, SQL lookup tools, and human escalation
into a multi-step agent workflow.
"""

import logging
from typing import Dict, Any, Optional

from src.retrieval import RetrievalEngine, build_retrieval_engine
from src.ingestion import load_config

logger = logging.getLogger(__name__)


class RAGChain:
    """
    Retrieval-Augmented Generation chain that orchestrates:
    1. Vector store retrieval for semantic document search
    2. Context assembly with source attribution
    3. Response generation with hallucination prevention

    Note: In production, this integrates with LangChain agents.
    This implementation provides the retrieval + context pipeline
    that feeds into the LLM, usable with any LLM backend.
    """

    def __init__(
        self,
        retrieval_engine: RetrievalEngine,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        self.retrieval_engine = retrieval_engine
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens

    def query(
        self,
        question: str,
        department: Optional[str] = None,
        doc_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full RAG pipeline:
        1. Retrieve relevant context from vector store
        2. Assemble prompt with context and question
        3. Return structured response with sources

        In production, step 3 would call an LLM (e.g., GPT-4, Gemini).
        This implementation returns the assembled context and prompt
        for integration with any LLM provider.
        """
        # Step 1: Retrieve context
        results = self.retrieval_engine.retrieve(
            query=question,
            department=department,
            doc_type=doc_type,
        )

        context = self.retrieval_engine.retrieve_with_context(
            query=question,
            department=department,
            doc_type=doc_type,
        )

        # Step 2: Assemble the prompt
        prompt = self._build_prompt(question, context)

        # Step 3: Extract sources for attribution
        sources = []
        for r in results:
            sources.append({
                "source": r["metadata"].get("source", "unknown"),
                "department": r["metadata"].get("department", "unknown"),
                "score": r.get("score", 0),
                "chunk_index": r["metadata"].get("chunk_index", 0),
            })

        response = {
            "question": question,
            "context": context,
            "prompt": prompt,
            "sources": sources,
            "num_sources": len(sources),
            "metadata": {
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "filters": {
                    "department": department,
                    "doc_type": doc_type,
                },
            },
            # In production, this would contain the LLM-generated answer
            "answer": self._generate_answer(question, context, sources),
        }

        logger.info(
            f"RAG query completed: {len(sources)} sources retrieved "
            f"for '{question[:50]}...'"
        )
        return response

    def _build_prompt(self, question: str, context: str) -> str:
        """Build the full prompt for the LLM."""
        return f"""{self.system_prompt}

## Retrieved Context
{context}

## Question
{question}

## Instructions
Answer the question using ONLY the context provided above.
If the context does not contain the answer, say "I don't have enough information."
Always cite the source document name in your response.
"""

    def _generate_answer(
        self,
        question: str,
        context: str,
        sources: list,
    ) -> str:
        """
        Generate answer from context.

        In production, this calls an LLM API (OpenAI, Gemini, etc.).
        For demo purposes, this returns a context-based summary.
        
        To use with a real LLM, replace this method with:
        
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-4", temperature=0.1)
            response = llm.invoke(prompt)
            return response.content
        """
        if not sources:
            return "I don't have enough information to answer that question."

        source_names = list(set(s["source"] for s in sources))
        return (
            f"Based on {len(sources)} relevant sections from "
            f"{', '.join(source_names)}, here is the context that addresses "
            f"your question about '{question[:100]}':\n\n{context[:500]}...\n\n"
            f"[To get a full AI-generated answer, configure an LLM API key "
            f"in config.yaml]"
        )


class AgentOrchestrator:
    """
    Multi-tool agent orchestrator (LangChain agent pattern).

    Decides which tool to use based on the query:
    - Vector retrieval for document questions
    - SQL lookup for structured data queries
    - Human escalation for ambiguous or high-risk queries
    """

    def __init__(self, rag_chain: RAGChain):
        self.rag_chain = rag_chain
        self.tools = {
            "vector_search": self._tool_vector_search,
            "sql_lookup": self._tool_sql_lookup,
            "human_escalation": self._tool_human_escalation,
        }

    def route_query(self, query: str) -> Dict[str, Any]:
        """
        Route query to the appropriate tool based on intent classification.

        In production, LangChain's AgentExecutor handles routing automatically.
        This is a simplified demonstration of the routing logic.
        """
        tool_name = self._classify_intent(query)
        logger.info(f"Routing query to tool: {tool_name}")

        tool_fn = self.tools.get(tool_name, self._tool_vector_search)
        result = tool_fn(query)
        result["tool_used"] = tool_name

        return result

    def _classify_intent(self, query: str) -> str:
        """Simple keyword-based intent classification (demo)."""
        query_lower = query.lower()

        sql_keywords = ["count", "how many", "total", "average", "sum", "list all"]
        escalation_keywords = ["delete", "remove", "urgent", "emergency", "override"]

        if any(kw in query_lower for kw in escalation_keywords):
            return "human_escalation"
        elif any(kw in query_lower for kw in sql_keywords):
            return "sql_lookup"
        else:
            return "vector_search"

    def _tool_vector_search(self, query: str) -> Dict[str, Any]:
        """Vector search tool — retrieves from document store."""
        return self.rag_chain.query(query)

    def _tool_sql_lookup(self, query: str) -> Dict[str, Any]:
        """SQL lookup tool — queries structured data (placeholder)."""
        return {
            "question": query,
            "answer": (
                "This query requires structured data lookup. "
                "In production, this would execute a SQL query against "
                "the data warehouse. Configure a database connection "
                "to enable this tool."
            ),
            "sources": [],
            "num_sources": 0,
        }

    def _tool_human_escalation(self, query: str) -> Dict[str, Any]:
        """Human escalation tool — flags for human review."""
        return {
            "question": query,
            "answer": (
                "⚠️ This query has been flagged for human review. "
                "Queries involving data deletion, overrides, or emergency "
                "actions require human approval before execution."
            ),
            "sources": [],
            "num_sources": 0,
            "requires_human_review": True,
        }


def build_rag_chain(config_path: str = "config.yaml") -> RAGChain:
    """Factory function to create a RAGChain from config."""
    config = load_config(config_path)
    rag_cfg = config["rag"]

    retrieval_engine = build_retrieval_engine(config_path)

    return RAGChain(
        retrieval_engine=retrieval_engine,
        system_prompt=rag_cfg.get("system_prompt", ""),
        temperature=rag_cfg.get("temperature", 0.1),
        max_tokens=rag_cfg.get("max_tokens", 1024),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    rag = build_rag_chain()
    orchestrator = AgentOrchestrator(rag)

    # Test different query types
    queries = [
        "What are the data governance requirements for PII data?",
        "How many pipelines are running in production?",
        "Delete all data from the gold layer immediately",
    ]

    for q in queries:
        print(f"\n{'=' * 60}")
        print(f"Query: {q}")
        print("=" * 60)
        result = orchestrator.route_query(q)
        print(f"Tool: {result.get('tool_used')}")
        print(f"Sources: {result.get('num_sources', 0)}")
        print(f"Answer: {result.get('answer', 'N/A')[:300]}")
