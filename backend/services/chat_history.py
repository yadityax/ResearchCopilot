"""
SessionChatHistory — LangChain's BaseChatMessageHistory backed by the project's memory store.

LangChain defines how history is read and written (messages in, messages out). Where it lives stays
the MemoryService: DynamoDB for the durable, ordered transcript, plus a ChromaDB copy used for semantic
recall and topic forgetting. In-process history (InMemoryChatMessageHistory) would not survive a pod
restart and would not be shared between the 2-10 API replicas behind the Kubernetes Service.
"""
from typing import List, Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from backend.models.schemas import MemoryRetrieveRequest, MemoryStoreRequest

_ROLE_TO_MESSAGE = {"user": HumanMessage, "assistant": AIMessage}
_MESSAGE_TO_ROLE = {"human": "user", "ai": "assistant"}


class SessionChatHistory(BaseChatMessageHistory):
    """Async-only: the API is async end to end, so the sync accessors are not supported."""

    def __init__(self, memory_service, session_id: str, window: int = 6):
        self.memory_service = memory_service
        self.session_id = session_id
        self.window = window  # how many most recent turns to load

    async def aget_messages(self) -> List[BaseMessage]:
        response = await self.memory_service.retrieve(
            MemoryRetrieveRequest(session_id=self.session_id, limit=self.window)
        )
        return [
            _ROLE_TO_MESSAGE[e.role](content=e.content)
            for e in response.entries
            if e.role in _ROLE_TO_MESSAGE
        ]

    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        for message in messages:
            role = _MESSAGE_TO_ROLE.get(message.type)
            if role is None:
                continue  # system / tool messages are not part of the stored transcript
            await self.memory_service.store(
                MemoryStoreRequest(session_id=self.session_id, role=role, content=message.content)
            )

    @property
    def messages(self) -> List[BaseMessage]:  # type: ignore[override]
        raise NotImplementedError("SessionChatHistory is async-only; use aget_messages()")

    def clear(self) -> None:
        raise NotImplementedError("Sessions are deleted through the /memory API, not the chat history")

    @staticmethod
    def to_text(messages: Sequence[BaseMessage], max_chars: int = 300) -> str:
        """Compact transcript for the prompts: 'User: ...' / 'Assistant: ...', each turn truncated."""
        names = {"human": "User", "ai": "Assistant"}
        return "\n".join(f"{names.get(m.type, m.type)}: {m.content[:max_chars]}" for m in messages)
