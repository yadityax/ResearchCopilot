"""
Settings for the LangChain version.
Same LLM, embedder, chunk size and top-k as the original backend (backend/config.py),
so the two implementations can be compared like for like.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

# ── LLM (Ollama) ────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.8:latest")

# ── Embeddings ──────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cpu")  # MiniLM is fast enough on CPU

# ── Chunking & retrieval ────────────────────────────────────────────────────
# backend uses chunk_size=256 tokens, overlap=32 tokens, at ~4 chars per token
CHUNK_CHARS = 1024
CHUNK_OVERLAP_CHARS = 128
TOP_K = 12            # chunks handed to the LLM
PAPER_TOP_K = 8       # chunks from the named paper, placed first

# ── Storage (separate from the backend's ChromaDB) ──────────────────────────
CHROMA_DIR = ROOT / "chroma_store"
COLLECTION = "research_papers_lc"

# ── Eval corpus reused for the demo index ───────────────────────────────────
EVAL_TEXT_DIR = PROJECT_ROOT / "eval" / "data" / "text"
EVAL_QUESTIONS = PROJECT_ROOT / "eval" / "questions.json"
