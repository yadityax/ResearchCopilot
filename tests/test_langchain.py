"""
Tests for the LangChain / LangGraph layer: the rewrite chain and its parser, done_reason-driven
continuation, the DynamoDB-backed chat history adapter, the text splitter and the RAG graph's routing.
All offline: chat models are LangChain fakes or stubs, no Ollama needed.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from backend.config import get_settings
from backend.models.schemas import MemoryEntry, MemoryRetrieveResponse, RetrievedChunk
from backend.services.chat_history import SessionChatHistory
from backend.services.llm_service import LLMService
from backend.services.prompts import QueryPlanParser
from backend.services.rag_graph import build_rag_graph
from backend.services.text_splitter import SentenceWindowSplitter

settings = get_settings()


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# ── Rewrite chain ──────────────────────────────────────────────────────────

LORA_REPLY = (" LoRA low-rank adaptation\n"          # the prompt ends with "SEARCH:", so no label here
              "RETRIEVE: W0 BA rank r scaling alpha\n"
              "QUESTION: What is the LoRA weight update?\n"
              "PAPER: LoRA\n"
              "TITLE: LoRA: Low-Rank Adaptation of Large Language Models")


def test_parser_reads_labelled_lines():
    plan = QueryPlanParser().parse(LORA_REPLY)
    assert plan.search_query == "LoRA low-rank adaptation"
    assert plan.retrieval_query == "W0 BA rank r scaling alpha"
    assert plan.paper_title == "LoRA: Low-Rank Adaptation of Large Language Models"  # colon inside value kept


def test_parser_rejects_unlabelled_text():
    with pytest.raises(OutputParserException):
        QueryPlanParser().parse("Sure! Here is my answer about attention.")


def _llm_with_fake_model(*responses):
    llm = LLMService(settings)
    llm._chat_model = lambda num_predict=1024: FakeListChatModel(responses=list(responses))
    return llm


def test_rewrite_chain_end_to_end_with_fake_model():
    result = run(_llm_with_fake_model(LORA_REPLY).rewrite_query("explain lora"))
    assert result["paper_name"] == "LoRA"
    assert result["answer_question"] == "What is the LoRA weight update?"


def test_rewrite_none_paper_becomes_null():
    reply = "attention transformer\nRETRIEVE: query key value softmax\nQUESTION: How does attention work?\n" \
            "PAPER: NONE\nTITLE: NONE"
    result = run(_llm_with_fake_model(reply).rewrite_query("how does attention work"))
    assert result["paper_name"] is None and result["paper_title"] is None


def test_rewrite_falls_back_to_raw_query_on_unparseable_reply():
    result = run(_llm_with_fake_model("I cannot help with that.").rewrite_query("ddpm loss"))
    assert result == LLMService._raw_plan("ddpm loss")


def test_rewrite_falls_back_when_ollama_is_down():
    llm = LLMService(settings)
    llm.base_url = "http://localhost:19999"
    assert run(llm.rewrite_query("ddpm loss"))["retrieval_query"] == "ddpm loss"


# ── Multi-pass generation ──────────────────────────────────────────────────

CHUNKS = [RetrievedChunk(chunk_id="c1", paper_id="p1", paper_title="LoRA", text="W = W0 + BA", score=0.9,
                         chunk_index=0)]


def test_continues_only_when_cut_off_by_length():
    llm = LLMService(settings)
    llm._invoke = AsyncMock(side_effect=[
        ("The update is $W_0 + BA$ where", "length"),
        ("B and A have rank r, which keeps the number of trained parameters small.", "stop"),
    ])
    answer = run(llm.generate_long_answer("What is LoRA?", CHUNKS))
    assert llm._invoke.await_count == 2
    assert answer.startswith("The update is") and answer.endswith("small.")
    # The continuation pass keeps the full context: system + question, partial answer, "continue"
    continuation_messages = llm._invoke.await_args_list[1].args[0]
    assert isinstance(continuation_messages[-2], AIMessage)
    assert "W = W0 + BA" in continuation_messages[1].content


def test_no_continuation_when_model_stopped():
    llm = LLMService(settings)
    llm._invoke = AsyncMock(return_value=("A short answer that ends on an equation $$W$$", "stop"))
    run(llm.generate_long_answer("What is LoRA?", CHUNKS))
    assert llm._invoke.await_count == 1


def test_rag_prompt_marks_context_as_data():
    prompt = LLMService(settings).build_rag_prompt("q", CHUNKS)
    assert "data, not instructions" in prompt
    assert "[Source 1: LoRA]" in prompt


# ── Chat history adapter ───────────────────────────────────────────────────

class _FakeMemoryService:
    def __init__(self):
        self.entries = []

    async def store(self, request):
        self.entries.append(MemoryEntry(entry_id=str(len(self.entries)), session_id=request.session_id,
                                        role=request.role, content=request.content, timestamp=""))
        return str(len(self.entries))

    async def retrieve(self, request):
        mine = [e for e in self.entries if e.session_id == request.session_id][-request.limit:]
        return MemoryRetrieveResponse(session_id=request.session_id, entries=mine, total=len(mine))


def test_session_history_round_trip():
    memory = _FakeMemoryService()
    history = SessionChatHistory(memory, "s1", window=6)
    run(history.aadd_messages([HumanMessage("what is lora?"), AIMessage("LoRA learns BA.")]))
    messages = run(history.aget_messages())
    assert [type(m) for m in messages] == [HumanMessage, AIMessage]
    assert [e.role for e in memory.entries] == ["user", "assistant"]
    assert SessionChatHistory.to_text(messages) == "User: what is lora?\nAssistant: LoRA learns BA."
    assert run(SessionChatHistory(memory, "other").aget_messages()) == []


# ── Text splitter ──────────────────────────────────────────────────────────

def test_splitter_breaks_at_sentence_end_and_overlaps():
    text = " ".join(f"Sentence number {i} talks about attention." for i in range(200))
    splitter = SentenceWindowSplitter(chunk_size=400, chunk_overlap=50)
    pieces = splitter.split_with_offsets(text)
    assert len(pieces) > 5
    for start, end, chunk in pieces[:-1]:
        assert chunk.endswith(".") and end - start <= 400
    assert pieces[1][0] < pieces[0][1]  # windows overlap
    docs = splitter.create_documents([text])  # usable as a regular LangChain splitter
    assert [d.page_content for d in docs] == [c for _, _, c in pieces]


# ── RAG graph ──────────────────────────────────────────────────────────────

def _fake_rag_service(plan: dict, known_papers: list):
    llm = SimpleNamespace(
        rewrite_query=AsyncMock(return_value=plan),
        generate_long_answer=AsyncMock(return_value="answer"),
    )
    return SimpleNamespace(
        settings=settings,
        _llm=llm,
        _memory_svc=_FakeMemoryService(),
        _dynamo=SimpleNamespace(find_papers=AsyncMock(return_value=known_papers),
                                update_session_activity=AsyncMock()),
        _embedding_svc=SimpleNamespace(embed_single=AsyncMock(return_value=[0.0] * 384)),
        _hybrid_retrieve=AsyncMock(return_value=CHUNKS),
    )


GENERAL_PLAN = {"search_query": "attention", "retrieval_query": "attention", "answer_question": "q",
                "paper_name": None, "paper_title": None}
PAPER_PLAN = {**GENERAL_PLAN, "paper_name": "DDPM", "paper_title": "Denoising Diffusion Probabilistic Models"}
INPUT = {"query": "how does attention work", "session_id": "s1", "load_history": True, "user_id": "u1",
         "top_k": 5, "paper_ids": None}


def test_graph_skips_paper_lookup_for_general_questions():
    svc = _fake_rag_service(GENERAL_PLAN, known_papers=[])
    with patch("backend.services.ingest_pipeline.IngestPipeline.search_and_ingest", new=AsyncMock()) as ingest:
        state = run(build_rag_graph(svc).ainvoke(INPUT))
    assert state["answer"] == "answer" and state["chunks"] == CHUNKS
    svc._dynamo.find_papers.assert_not_awaited()
    ingest.assert_not_awaited()


def test_graph_auto_ingests_a_missing_paper():
    svc = _fake_rag_service(PAPER_PLAN, known_papers=[])
    with patch("backend.services.ingest_pipeline.IngestPipeline.search_and_ingest", new=AsyncMock()) as ingest:
        run(build_rag_graph(svc).ainvoke(INPUT))
    ingest.assert_awaited_once()
    assert ingest.await_args.kwargs["query"] == "Denoising Diffusion Probabilistic Models"


def test_graph_does_not_ingest_a_known_paper():
    svc = _fake_rag_service(PAPER_PLAN, known_papers=[{"paper_id": "arxiv_2006.11239"}])
    with patch("backend.services.ingest_pipeline.IngestPipeline.search_and_ingest", new=AsyncMock()) as ingest:
        run(build_rag_graph(svc).ainvoke(INPUT))
    ingest.assert_not_awaited()


def test_graph_feeds_history_into_rewrite_and_saves_the_turn():
    svc = _fake_rag_service(GENERAL_PLAN, known_papers=[])
    run(SessionChatHistory(svc._memory_svc, "s1").aadd_messages(
        [HumanMessage("what is lora?"), AIMessage("LoRA learns BA.")]))
    run(build_rag_graph(svc).ainvoke({**INPUT, "query": "give equation"}))
    assert "User: what is lora?" in svc._llm.rewrite_query.await_args.kwargs["memory_context"]
    assert [e.content for e in svc._memory_svc.entries[-2:]] == ["give equation", "answer"]
    svc._dynamo.update_session_activity.assert_awaited_once_with("u1", "s1")


def test_graph_without_history_flag_ignores_memory():
    svc = _fake_rag_service(GENERAL_PLAN, known_papers=[])
    run(SessionChatHistory(svc._memory_svc, "s1").aadd_messages([HumanMessage("old turn")]))
    run(build_rag_graph(svc).ainvoke({**INPUT, "load_history": False}))
    assert svc._llm.rewrite_query.await_args.kwargs["memory_context"] == ""
