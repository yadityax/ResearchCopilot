# ResearchCopilot in LangChain + LangGraph

The core RAG pipeline of the backend, rebuilt with LangChain (LCEL), plus a LangGraph tool-calling
agent over the same capabilities. Same LLM (Qwen 3.8 27B via Ollama), embedder (all-MiniLM-L6-v2),
chunk size (~1,024 chars) and top-k (12) as the backend. The FastAPI service, Docker, Kubernetes, CI/CD
and monitoring are unchanged and not duplicated here.

It has its own virtual environment and its own Chroma store (`chroma_store/`), so it does not touch the
backend's pinned dependencies or data.

## Run

```bash
python3 -m venv --system-site-packages langchain_version/.venv
langchain_version/.venv/bin/pip install -r langchain_version/requirements.txt

# from the project root, with Ollama running and qwen3.8:latest pulled
export CUDA_VISIBLE_DEVICES=""                                 # embed on CPU
langchain_version/.venv/bin/python -m langchain_version.ingest # index the 12 eval papers
langchain_version/.venv/bin/python -m langchain_version.demo   # chain + agent demo
langchain_version/.venv/bin/python -m langchain_version.chain  # interactive chat
langchain_version/.venv/bin/python -m langchain_version.agent "your task"
langchain_version/.venv/bin/python -m langchain_version.eval_retrieval
```

## Files

| File | What it is |
|---|---|
| `components.py` | `ChatOllama`, `HuggingFaceEmbeddings`, `Chroma` vector store, `RecursiveCharacterTextSplitter`, arXiv ingestion |
| `chain.py` | The LCEL chain: few-shot rewrite with structured output → hybrid retrieval → answer, plus chat memory |
| `agent.py` | LangGraph agent: `StateGraph` with an agent node, a `ToolNode` and a loop between them |
| `ingest.py` | Builds the index from `eval/data/text/` (and any arXiv ids given) |
| `eval_retrieval.py` | Recall@5 / Recall@10 / MRR on the 32 eval questions |
| `demo.py` | Runs the chain (question + follow-up) and the agent (fetches QLoRA from arXiv) |

## Backend → LangChain mapping

| Step | Backend (`backend/services/`) | Here |
|---|---|---|
| LLM call | `httpx` POST to `/api/generate` | `ChatOllama` (`reasoning=False` replaces `/no_think`) |
| Prompts | f-strings | `ChatPromptTemplate` |
| Few-shot examples | written into the prompt string | `FewShotChatMessagePromptTemplate` |
| Rewrite output | own parser for 5 `KEY: value` lines | `with_structured_output(QueryPlan)`: Pydantic schema, JSON-constrained decoding |
| Rewrite failure | try/except → raw query | `.with_fallbacks([...])` → raw query |
| Chunking | own sliding window, breaks at sentence ends | `RecursiveCharacterTextSplitter` (paragraph → line → sentence → word) |
| Vector search | `chromadb` client | `Chroma.similarity_search(..., filter=...)` |
| Hybrid retrieval, auto-ingest | `RAGService._hybrid_retrieve` | `hybrid_retrieve()` inside the chain |
| Pipeline | `RAGService.query()`, steps in order | `RunnablePassthrough.assign(...)` chain |
| Truncated answers | heuristic on the text, up to 3 passes | Ollama's `done_reason == "length"`, up to 3 passes |
| Memory | Chroma + DynamoDB, similarity × recency decay | `InMemoryChatMessageHistory`, last 3 turns (not persisted) |
| Agent | none: fixed order of steps | LangGraph loop, the LLM chooses tools; `recursion_limit` caps it |

## Results

Retrieval on the 32 eval questions (one run; the rewrite is an LLM call, so it varies a little):

| | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| LangChain, raw question | 0.406 | 0.531 | 0.217 |
| LangChain, rewrite + hybrid | 0.688 | 0.781 | 0.482 |
| Backend, raw question (eval report) | 0.312 | 0.562 | 0.190 |
| Backend, rewrite + hybrid (eval report) | 0.781 | 0.875 | 0.477 |

The recursive splitter does better on raw questions; the backend's line-based rewrite prompt does better
after rewriting. Same eval, two implementations: this is the comparison the harness exists for.

Agent run (QLoRA not indexed): `list_indexed_papers` → `search_arxiv_papers('ti:"QLoRA"')` →
`ingest_arxiv_paper('2305.14314')` → `retrieve_chunks(..., paper='QLoRA')` → cited answer, about 50 s.
