"""
Shared LangChain components: the LLM, the embedder, the vector store and ingestion.

Backend equivalents:
  get_llm()         → LLMService.generate()        (httpx POST to Ollama)
  get_embeddings()  → EmbeddingService             (sentence-transformers)
  get_vectorstore() → VectorDBService              (chromadb client)
  ingest_text()     → PDFIngestionService._process (own sliding-window chunker)
"""
import re
import tempfile
from functools import lru_cache
from typing import List, Optional

import arxiv
import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_version import config


# ── Models ──────────────────────────────────────────────────────────────────

def get_llm(**overrides) -> ChatOllama:
    """Qwen 3.8 27B via Ollama, with the same sampling settings as the backend."""
    params = dict(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.3,
        top_p=0.9,
        num_ctx=8192,
        num_predict=1024,
        reasoning=False,  # backend appends "/no_think"; this is the LangChain switch for it
    )
    params.update(overrides)
    return ChatOllama(**params)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": config.EMBED_DEVICE, "token": False},  # public model; skip any stale HF token
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


# ── Ingestion ───────────────────────────────────────────────────────────────

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_CHARS,
    chunk_overlap=config.CHUNK_OVERLAP_CHARS,
    separators=["\n\n", "\n", ". ", " ", ""],  # paragraph, line, sentence, word
)


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def ingest_text(paper_id: str, title: str, text: str) -> int:
    """Chunk, embed and store one paper. Re-ingesting the same paper overwrites its chunks."""
    docs = _splitter.create_documents(
        [clean_text(text)],
        metadatas=[{"paper_id": paper_id, "paper_title": title}],
    )
    for i, d in enumerate(docs):
        d.metadata["chunk_index"] = i
    ids = [f"{paper_id}_{i}" for i in range(len(docs))]
    get_vectorstore().add_documents(docs, ids=ids)
    return len(docs)


def remove_paper(paper_id: str) -> None:
    get_vectorstore().delete(where={"paper_id": paper_id})


def search_arxiv(query: str, max_results: int = 5) -> List[arxiv.Result]:
    search = arxiv.Search(query=query, max_results=max_results)
    return list(arxiv.Client().results(search))


def ingest_arxiv(arxiv_id: str) -> dict:
    """Download one arXiv paper's PDF, extract its text and ingest it."""
    result = next(arxiv.Client().results(arxiv.Search(id_list=[arxiv_id])), None)
    if result is None:
        raise ValueError(f"arXiv id {arxiv_id} not found")
    short_id = result.get_short_id().split("v")[0]
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = result.download_pdf(dirpath=tmp, filename="paper.pdf")
        with pymupdf.open(pdf_path) as pdf:
            text = "\n\n".join(page.get_text() for page in pdf)
    paper_id = f"arxiv_{short_id}"
    n = ingest_text(paper_id, result.title, text)
    return {"paper_id": paper_id, "title": result.title, "chunks": n}


# ── Lookup ──────────────────────────────────────────────────────────────────

def list_papers() -> dict:
    """paper_id → title for everything in the index."""
    metas = get_vectorstore().get(include=["metadatas"])["metadatas"]
    return {m["paper_id"]: m["paper_title"] for m in metas}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def find_paper(name: Optional[str], title: Optional[str]) -> Optional[str]:
    """
    Resolve a paper the user named to its paper_id: by official title first,
    then by the short name appearing in a title (e.g. "LoRA" → "LoRA: Low-Rank ...").
    """
    papers = list_papers()
    if title:
        for pid, t in papers.items():
            if _norm(title) == _norm(t) or _norm(title) in _norm(t):
                return pid
    if name:
        for pid, t in papers.items():
            head = t.split(":")[0]
            if _norm(name) == _norm(head) or re.search(rf"\b{re.escape(name.lower())}\b", t.lower()):
                return pid
    return None


def format_docs(docs: List[Document]) -> str:
    """Number the chunks so the LLM can cite them as [Source N]."""
    return "\n\n---\n\n".join(
        f"[Source {i + 1}: {d.metadata.get('paper_title', 'Paper')}]\n{d.page_content}"
        for i, d in enumerate(docs)
    )
