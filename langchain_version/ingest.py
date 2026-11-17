"""
Build the demo index from the 12 papers of the eval corpus (eval/data/text/).

  python -m langchain_version.ingest              # eval corpus
  python -m langchain_version.ingest 2305.14314   # plus any arXiv ids
"""
import json
import sys

from langchain_version import config
from langchain_version.components import ingest_arxiv, ingest_text, list_papers


def ingest_eval_corpus() -> None:
    papers = json.loads(config.EVAL_QUESTIONS.read_text())["papers"]
    for paper_id, title in papers.items():
        path = config.EVAL_TEXT_DIR / f"{paper_id.removeprefix('arxiv_')}.txt"
        n = ingest_text(paper_id, title, path.read_text())
        print(f"  {paper_id:<20} {n:>4} chunks  {title}")


if __name__ == "__main__":
    ingest_eval_corpus()
    for arxiv_id in sys.argv[1:]:
        print(" ", ingest_arxiv(arxiv_id))
    print(f"Index holds {len(list_papers())} papers in {config.CHROMA_DIR}")
