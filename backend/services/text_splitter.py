"""
SentenceWindowSplitter — the production chunking algorithm as a LangChain TextSplitter.

A fixed-size character window with overlap. Each window's end is moved back to the last sentence end,
blank line or newline found in its final 20%, so chunks rarely cut a sentence in half.

Why not RecursiveCharacterTextSplitter: on the eval set (32 questions, eval/run_eval.py) this algorithm
gave the best Recall@5 of the variants measured during the LangChain migration:
  this splitter, 1,024 chars / 128 overlap ......... rewritten 0.750, paper-scoped 0.781
  Recursive, MiniLM-token length, 256 / 32 ......... 0.719, 0.719
  Recursive, MiniLM-token length, 192 / 32 ......... 0.688, 0.688
  Recursive, 1,024 chars / 128 ...................... 0.625, 0.656
As a TextSplitter subclass it still plugs into anything LangChain-shaped (split_documents,
create_documents with add_start_index, transform_documents).
"""
import re
from typing import Any, List, Tuple

from langchain_text_splitters import TextSplitter


class SentenceWindowSplitter(TextSplitter):

    _BOUNDARIES = (r"\.\s+", r"\n\n", r"\n")

    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 128, min_chunk_chars: int = 50,
                 **kwargs: Any):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
        self._min_chunk_chars = min_chunk_chars

    def split_with_offsets(self, text: str) -> List[Tuple[int, int, str]]:
        """(window start, window end, stripped chunk text) for every chunk kept."""
        size, overlap = self._chunk_size, self._chunk_overlap
        chunks = []
        start = 0
        while start < len(text):
            end = start + size
            if end < len(text):
                # Break at the first sentence end / paragraph / line break in the last 20% of the window
                search_start = end - size // 5
                for pattern in self._BOUNDARIES:
                    m = re.search(pattern, text[search_start:end])
                    if m:
                        end = search_start + m.end()
                        break

            chunk_text = text[start:end].strip()
            if len(chunk_text) > self._min_chunk_chars:  # skip tiny trailing chunks
                chunks.append((start, end, chunk_text))

            start = end - overlap
            if start >= len(text):
                break
        return chunks

    def split_text(self, text: str) -> List[str]:
        return [chunk for _, _, chunk in self.split_with_offsets(text)]
