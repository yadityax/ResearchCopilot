"""
RAG Service — full pipeline from query to LLM-grounded answer.
The query flow runs as a LangGraph StateGraph (backend/services/rag_graph.py):
  1. Load session memory (SessionChatHistory, a BaseChatMessageHistory over DynamoDB)
  2. Rewrite the query with the history (LCEL: prompt | ChatOllama | QueryPlanParser)
  3. If a specific paper is named and missing, auto-ingest it from arXiv (conditional edge)
  4. Embed the retrieval query → hybrid ChromaDB retrieval (paper-scoped + general)
  5. Multi-pass generation (continues while Ollama reports done_reason == "length")
  6. Store the Q&A turn in memory
This class owns the components, metrics and the hybrid retrieval the graph's nodes call.
"""
import time
import uuid
from typing import List, Tuple, Optional

from loguru import logger

from backend.config import Settings
from backend.models.schemas import (
    RAGQueryRequest, RAGQueryResponse,
    ReportRequest, RetrievedChunk,
)
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_db import VectorDBService
from backend.services.memory_service import MemoryService
from backend.services.llm_service import LLMService
from backend.services.mlflow_service import MLflowService
from backend.services.dynamo_db import DynamoDBService
from backend.services.rag_graph import build_rag_graph


class RAGService:

    def __init__(self, settings: Settings):
        self.settings = settings
        self._embedding_svc = EmbeddingService(settings)
        self._vector_db = VectorDBService(settings)
        self._memory_svc = MemoryService(settings)
        self._llm = LLMService(settings)
        self._dynamo = DynamoDBService(settings)
        self._mlflow = MLflowService(settings.mlflow_tracking_uri, settings.mlflow_experiment_name)
        self._graph = None

    # ── RAG Query ──────────────────────────────────────────────────────────

    @property
    def graph(self):
        """The compiled LangGraph for the query flow (built on first use)."""
        if self._graph is None:
            self._graph = build_rag_graph(self)
        return self._graph

    async def query(self, request: RAGQueryRequest) -> RAGQueryResponse:
        t_total = time.perf_counter()
        session_id = request.session_id or str(uuid.uuid4())

        state = await self.graph.ainvoke({
            "query": request.query,
            "session_id": session_id,
            "load_history": bool(request.use_memory and request.session_id),
            "user_id": request.user_id,
            "top_k": request.top_k,
            "paper_ids": request.paper_ids,
        })
        chunks, answer = state["chunks"], state["answer"]
        retrieval_ms, generation_ms = state["retrieval_ms"], state["generation_ms"]
        total_ms = (time.perf_counter() - t_total) * 1000
        logger.debug(f"[RAGService] retrieved {len(chunks)} chunks in {retrieval_ms:.1f}ms")
        self._mlflow.log_rag_query(request.query, len(chunks), retrieval_ms, generation_ms, total_ms)

        # Prometheus metrics
        try:
            from backend.services.prom_metrics import (
                RAG_REQUESTS, RAG_TOTAL_DURATION, RAG_RETRIEVAL_DURATION,
                RAG_GENERATION_DURATION, RAG_SOURCES,
            )
            RAG_REQUESTS.labels(status="success").inc()
            RAG_TOTAL_DURATION.observe(total_ms / 1000)
            RAG_RETRIEVAL_DURATION.observe(retrieval_ms / 1000)
            RAG_GENERATION_DURATION.observe(generation_ms / 1000)
            RAG_SOURCES.observe(len(chunks))
        except Exception:
            pass

        return RAGQueryResponse(
            query=request.query,
            answer=answer,
            session_id=session_id,
            sources=chunks,
            model_used=self.settings.ollama_model,
        )

    # ── Hybrid Retrieval ───────────────────────────────────────────────────

    async def _hybrid_retrieve(
        self,
        query_embedding: List[float],
        paper_name: Optional[str],
        top_k: int,
        filter_paper_ids: Optional[List[str]],
        paper_title: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        If a specific paper is detected in the query, do TWO searches:
          1. Paper-specific: filtered ChromaDB search within that paper's chunks (top 6)
          2. General: unfiltered semantic search (top 5)
        Paper-specific chunks come first so the LLM has guaranteed access to the right content.
        Falls back to general-only if no paper detected or no match found in DynamoDB.
        """
        # General retrieval always runs
        general = await self._vector_db.query_similar(
            collection_name=self.settings.chroma_collection_papers,
            query_embedding=query_embedding,
            top_k=top_k,
            filter_paper_ids=filter_paper_ids,
        )

        if not paper_name:
            return general

        # Look up the paper in DynamoDB by official title, falling back to the short name
        matched = await self._dynamo.find_papers(paper_name, paper_title)
        if not matched:
            logger.debug(f"[RAGService] no paper found for name='{paper_name}', using general only")
            return general

        matched_ids = [m["paper_id"] for m in matched]
        logger.info(f"[RAGService] paper '{paper_name}' matched IDs: {matched_ids}")

        # Paper-specific retrieval — guaranteed chunks from the target paper
        specific = await self._vector_db.query_similar(
            collection_name=self.settings.chroma_collection_papers,
            query_embedding=query_embedding,
            top_k=8,
            filter_paper_ids=matched_ids,
        )

        if not specific:
            return general

        # Merge: specific first, then general chunks not already included
        seen = {c.chunk_id for c in specific}
        merged = specific + [c for c in general if c.chunk_id not in seen]
        logger.info(f"[RAGService] hybrid: {len(specific)} specific + {len(general)} general = {len(merged)} total")
        return merged[:12]

    # ── Report Generation ──────────────────────────────────────────────────

    async def generate_report(self, request: ReportRequest) -> Tuple[str, List[str]]:
        rewritten = await self._llm.rewrite_query(request.topic)
        query_embedding = await self._embedding_svc.embed_single(rewritten["retrieval_query"])

        chunks = await self._vector_db.query_similar(
            collection_name=self.settings.chroma_collection_papers,
            query_embedding=query_embedding,
            top_k=15,
            filter_paper_ids=request.paper_ids,
        )

        # Multi-pass generation — each pass ~700 words, up to 50 passes = ~35k words
        target_words = min(request.max_length, 50000)
        passes_needed = max(3, min(50, target_words // 700 + 2))

        report = await self._llm.generate_long_report(
            topic=request.topic,
            context_chunks=chunks,
            max_length=target_words,
            max_passes=passes_needed,
        )

        sources = list({c.paper_id for c in chunks if c.paper_id})
        return report, sources
