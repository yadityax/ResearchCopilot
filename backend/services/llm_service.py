"""
LLM Service — qwen3.8:latest (Qwen 3.8, 27B) via Ollama (local GPU), through LangChain's ChatOllama.

Features:
  - rewrite_query: LCEL chain REWRITE_PROMPT | ChatOllama | QueryPlanParser -> validated QueryPlan.
    Falls back to the raw query if the model is down or the reply cannot be parsed.
  - generate_long_answer: multi-pass generation. A pass continues only when Ollama reports
    done_reason == "length" (the answer was really cut off), keeping the full conversation as context.
  - Falls back to a notice if Ollama is unavailable, so the API never returns a 500 for it.
"""
import re
from typing import Optional

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from loguru import logger

from backend.config import Settings
from backend.services.prompts import (
    CONTINUE_MESSAGE, RAG_PROMPT, REPORT_CONTINUE_PROMPT, REPORT_PROMPT, REWRITE_PROMPT,
    QueryPlan, QueryPlanParser, format_context,
)


class LLMService:

    TEMPERATURE = 0.3
    TOP_P = 0.9
    NUM_CTX = 8192

    def __init__(self, settings: Settings):
        self.settings = settings
        self.base_url = settings.ollama_base_url
        self.model = settings.ollama_model

    # ── LangChain model factory ─────────────────────────────────────────────

    def _chat_model(self, num_predict: int = 1024) -> ChatOllama:
        """A ChatOllama client with this service's settings. Built per call so base_url changes apply."""
        return ChatOllama(
            model=self.model,
            base_url=self.base_url,
            temperature=self.TEMPERATURE,
            top_p=self.TOP_P,
            num_predict=num_predict,
            num_ctx=self.NUM_CTX,
            reasoning=False,          # Qwen thinking mode off: no <think> block, lower latency
            client_kwargs={"timeout": 120.0},
        )

    async def _invoke(self, messages: list[BaseMessage], num_predict: int = 1024) -> tuple[str, Optional[str]]:
        """Run one chat completion. Returns (text, done_reason); done_reason is "stop" or "length"."""
        reply = await self._chat_model(num_predict).ainvoke(messages)
        text = re.sub(r"<think>.*?</think>", "", reply.content or "", flags=re.DOTALL).strip()
        return text, (reply.response_metadata or {}).get("done_reason")

    # ── Low-level generate ──────────────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        num_predict: int = 1024,
    ) -> str:
        messages: list[BaseMessage] = [SystemMessage(system)] if system else []
        messages.append(HumanMessage(prompt))
        try:
            text, _ = await self._invoke(messages, num_predict)
            return text
        except Exception as e:
            logger.warning(f"[LLMService] Ollama call failed ({type(e).__name__}: {e}), using fallback")
            return self._fallback_response(prompt)

    # ── Query Rewriting ─────────────────────────────────────────────────────

    def _rewrite_chain(self):
        """LCEL: prompt | model | parser -> QueryPlan."""
        return REWRITE_PROMPT | self._chat_model(num_predict=300) | QueryPlanParser()

    async def rewrite_query(self, raw_query: str, memory_context: str = "") -> dict:
        """
        Takes the user's raw query and returns:
          - search_query:    broad keywords for arXiv paper discovery
          - retrieval_query: content-specific terms to hit the right ChromaDB chunks
                             (describes WHAT the answer looks like, not just the topic)
          - answer_question: a well-formed question for the LLM RAG prompt
          - paper_name:      short name of a specific paper the user refers to (or None)
          - paper_title:     that paper's official title, used to look it up in the DB (or None)
        """
        try:
            plan: QueryPlan = await self._rewrite_chain().ainvoke(
                {"query": raw_query, "history": memory_context or "(none)"}
            )
            result = self._clean_plan(plan, raw_query)
        except Exception as e:
            logger.warning(f"[LLMService] rewrite_query failed: {type(e).__name__}: {e} — using raw query")
            result = self._raw_plan(raw_query)

        logger.info(
            f"[LLMService] rewrite_query: '{raw_query}'\n"
            f"  search='{result['search_query']}'\n"
            f"  retrieve='{result['retrieval_query']}'\n"
            f"  question='{result['answer_question']}'\n"
            f"  paper='{result['paper_name']}' title='{result['paper_title']}'"
        )
        return result

    @staticmethod
    def _raw_plan(raw_query: str) -> dict:
        return {
            "search_query": raw_query,
            "retrieval_query": raw_query,
            "answer_question": raw_query,
            "paper_name": None,
            "paper_title": None,
        }

    @staticmethod
    def _clean_plan(plan: QueryPlan, raw_query: str) -> dict:
        """Empty fields fall back to the raw query; "NONE"/"null" strings become None."""
        def text(value: Optional[str]) -> Optional[str]:
            value = (value or "").strip()
            return None if value.upper() in ("", "NONE", "NULL", "N/A") else value

        search = text(plan.search_query) or raw_query
        paper_name = text(plan.paper_name)
        return {
            "search_query": search,
            "retrieval_query": text(plan.retrieval_query) or search,
            "answer_question": text(plan.answer_question) or raw_query,
            "paper_name": paper_name,
            "paper_title": text(plan.paper_title) if paper_name else None,
        }

    # ── Multi-pass Long Answer ──────────────────────────────────────────────

    async def generate_long_answer(
        self,
        query: str,
        context_chunks: list,
        memory_context: str = "",
        max_passes: int = 3,
    ) -> str:
        """
        Pass 1 generates the answer. If Ollama stopped because it hit num_predict (done_reason "length"),
        the partial answer goes back as an AIMessage with a "continue" turn, so later passes keep the full
        retrieved context instead of only the tail of the answer.
        """
        messages = RAG_PROMPT.format_messages(**self._rag_inputs(query, context_chunks, memory_context))
        try:
            answer, done_reason = await self._invoke(messages)
        except Exception as e:
            logger.warning(f"[LLMService] Ollama call failed ({type(e).__name__}: {e}), using fallback")
            return self._fallback_response(query)

        for pass_num in range(2, max_passes + 1):
            if not self._was_truncated(answer, done_reason):
                logger.debug(f"[LLMService] answer complete after pass {pass_num - 1}")
                break
            logger.info(f"[LLMService] answer truncated — starting pass {pass_num}")
            messages = messages + [AIMessage(answer), HumanMessage(CONTINUE_MESSAGE)]
            try:
                continuation, done_reason = await self._invoke(messages)
            except Exception as e:
                logger.warning(f"[LLMService] continuation pass failed: {e}")
                break
            if len(continuation.strip()) < 30:
                break
            answer = answer.rstrip() + " " + continuation.strip()

        return answer

    def _was_truncated(self, text: str, done_reason: Optional[str]) -> bool:
        """Ollama's done_reason is authoritative; the punctuation heuristic is only used without it."""
        if done_reason is not None:
            return done_reason == "length"
        return not self._is_complete(text)

    # ── Prompt Builders ─────────────────────────────────────────────────────

    @staticmethod
    def _rag_inputs(query: str, context_chunks: list, memory_context: str = "") -> dict:
        return {
            "memory_section": f"Conversation history:\n{memory_context}\n\n" if memory_context else "",
            "context": format_context(context_chunks),
            "question": query,
        }

    def build_rag_prompt(self, query: str, context_chunks: list, memory_context: str = "") -> str:
        """The rendered RAG prompt as text (system + human turn), e.g. for logging and tests."""
        return RAG_PROMPT.format(**self._rag_inputs(query, context_chunks, memory_context))

    def build_report_prompt(self, topic: str, context_chunks: list, max_length: int = 800) -> str:
        return REPORT_PROMPT.format(topic=topic, context=format_context(context_chunks), max_length=max_length)

    async def generate_long_report(
        self,
        topic: str,
        context_chunks: list,
        max_length: int = 2000,
        max_passes: int = 50,
    ) -> str:
        """
        Multi-pass report generation. Continues until the report is complete or max_passes is reached.
        Reports can run to many passes, so later passes send only the tail of the report, not the whole
        history, to stay inside the 8K context window.
        """
        messages = REPORT_PROMPT.format_messages(
            topic=topic, context=format_context(context_chunks), max_length=max_length)
        try:
            report, done_reason = await self._invoke(messages)
        except Exception as e:
            logger.warning(f"[LLMService] Ollama call failed ({type(e).__name__}: {e}), using fallback")
            return self._fallback_response(topic)

        passes_used = 1
        for pass_num in range(2, max_passes + 1):
            word_count = len(report.split())
            if word_count >= max_length:
                logger.debug(f"[LLMService] report reached target {word_count} words")
                break
            if self._is_complete(report) and done_reason != "length":
                logger.debug(f"[LLMService] report complete after pass {pass_num - 1}")
                break

            logger.info(f"[LLMService] report pass {pass_num} — {word_count} words so far")
            try:
                continuation, done_reason = await self._invoke(
                    REPORT_CONTINUE_PROMPT.format_messages(topic=topic, tail=report[-800:].strip()))
            except Exception as e:
                logger.warning(f"[LLMService] report continuation failed: {e}")
                break
            if len(continuation.strip()) < 30:
                break
            report = report.rstrip() + "\n\n" + continuation.strip()
            passes_used = pass_num

        logger.info(f"[LLMService] final report: {len(report.split())} words over {passes_used} passes")
        return report

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _is_complete(self, text: str) -> bool:
        """Heuristic: answer is complete if it ends with a sentence-ending token."""
        stripped = text.strip()
        if len(stripped) < 100:
            return False
        return stripped[-1] in ".!?)" or stripped.endswith(("```", "**", "---"))

    async def check_health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.base_url}/api/tags")
                return r.status_code == 200
        except Exception:
            return False

    def _fallback_response(self, prompt: str) -> str:
        return (
            f"Ollama LLM service is currently unavailable. "
            f"Please ensure Ollama is running and the '{self.model}' model is pulled "
            f"(`ollama pull {self.model}`). Your question was received but could not be answered."
        )
