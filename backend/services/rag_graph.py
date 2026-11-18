"""
The RAG query flow as a LangGraph StateGraph.

    START -> load_memory -> rewrite -+-> ensure_paper -+-> retrieve -> generate -> save_memory -> END
                                     |                 |
                                     +-----------------+   (ensure_paper only when a paper is named)

Each node is one step of the pipeline and returns only the state keys it changes. The branch is a
conditional edge: when the rewrite names a specific paper, ensure_paper checks the papers table and
auto-ingests it from arXiv if it is missing; otherwise the flow goes straight to retrieval.

Nodes call the RAGService's components (LLM, embeddings, vector DB, DynamoDB, memory) through the service
object at run time, so components swapped on the service (e.g. stubs in tests) are what the graph uses.
"""
import time
from typing import List, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from loguru import logger

from backend.models.schemas import RetrievedChunk
from backend.services.chat_history import SessionChatHistory


class RAGState(TypedDict, total=False):
    # input
    query: str
    session_id: str
    load_history: bool          # use_memory and the client sent an existing session_id
    user_id: Optional[str]
    top_k: int
    paper_ids: Optional[List[str]]
    # produced by the nodes
    history: List[BaseMessage]
    memory_context: str
    plan: dict
    chunks: List[RetrievedChunk]
    answer: str
    retrieval_ms: float
    generation_ms: float


def build_rag_graph(svc):
    """Compile the query graph for a RAGService instance."""

    def history_for(state: RAGState) -> SessionChatHistory:
        return SessionChatHistory(svc._memory_svc, state["session_id"], window=6)

    async def load_memory(state: RAGState) -> dict:
        # Loaded before the rewrite so short follow-ups ("give equation") can be resolved
        if not state.get("load_history"):
            return {"history": [], "memory_context": ""}
        history = await history_for(state).aget_messages()
        return {"history": history, "memory_context": SessionChatHistory.to_text(history)}

    async def rewrite(state: RAGState) -> dict:
        plan = await svc._llm.rewrite_query(state["query"], memory_context=state.get("memory_context", ""))
        return {"plan": plan}

    def route_after_rewrite(state: RAGState) -> str:
        return "ensure_paper" if state["plan"].get("paper_name") else "retrieve"

    async def ensure_paper(state: RAGState) -> dict:
        plan = state["plan"]
        if await svc._dynamo.find_papers(plan["paper_name"], plan.get("paper_title")):
            return {}
        logger.info(f"[RAGGraph] '{plan['paper_name']}' not in DB — auto-ingesting...")
        try:
            from backend.services.ingest_pipeline import IngestPipeline
            await IngestPipeline(svc.settings).search_and_ingest(
                query=plan.get("paper_title") or plan["search_query"], max_papers=3,
            )
        except Exception as e:
            logger.warning(f"[RAGGraph] auto-ingest failed (non-fatal): {e}")
        return {}

    async def retrieve(state: RAGState) -> dict:
        plan = state["plan"]
        query_embedding = await svc._embedding_svc.embed_single(plan["retrieval_query"])
        t0 = time.perf_counter()
        chunks = await svc._hybrid_retrieve(
            query_embedding=query_embedding,
            paper_name=plan.get("paper_name"),
            paper_title=plan.get("paper_title"),
            top_k=max(state["top_k"], 8),
            filter_paper_ids=state.get("paper_ids"),
        )
        return {"chunks": chunks, "retrieval_ms": (time.perf_counter() - t0) * 1000}

    async def generate(state: RAGState) -> dict:
        t0 = time.perf_counter()
        answer = await svc._llm.generate_long_answer(
            query=state["plan"]["answer_question"],
            context_chunks=state["chunks"],
            memory_context=state.get("memory_context", ""),
            max_passes=3,
        )
        return {"answer": answer, "generation_ms": (time.perf_counter() - t0) * 1000}

    async def save_memory(state: RAGState) -> dict:
        # The user's original wording is stored, not the rewrite, so the history reads naturally
        try:
            await history_for(state).aadd_messages(
                [HumanMessage(state["query"]), AIMessage(state["answer"])]
            )
            if state.get("user_id"):
                await svc._dynamo.update_session_activity(state["user_id"], state["session_id"])
        except Exception as e:
            logger.warning(f"[RAGGraph] memory store failed (non-fatal): {e}")
        return {}

    graph = StateGraph(RAGState)
    graph.add_node("load_memory", load_memory)
    graph.add_node("rewrite", rewrite)
    graph.add_node("ensure_paper", ensure_paper)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("save_memory", save_memory)

    graph.add_edge(START, "load_memory")
    graph.add_edge("load_memory", "rewrite")
    graph.add_conditional_edges("rewrite", route_after_rewrite, ["ensure_paper", "retrieve"])
    graph.add_edge("ensure_paper", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "save_memory")
    graph.add_edge("save_memory", END)
    return graph.compile()
