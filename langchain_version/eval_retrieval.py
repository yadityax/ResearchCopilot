"""
Retrieval check for the LangChain version on the 32 eval questions (eval/questions.json),
scored the same way as eval/run_eval.py: a hit is a chunk from the right paper that contains
the labelled evidence text.

  raw          embed the question as typed (no LLM)
  rewritten    rewrite_chain → hybrid_retrieve, the path rag_chain uses

  python -m langchain_version.eval_retrieval
"""
import json
import re
import unicodedata

from langchain_version import config
from langchain_version.chain import hybrid_retrieve, rewrite_chain
from langchain_version.components import get_vectorstore


def norm(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s).lower())


def evidence_rank(docs, q) -> int | None:
    for i, d in enumerate(docs[:10]):
        if d.metadata["paper_id"] == q["paper_id"] and any(norm(e) in norm(d.page_content) for e in q["evidence"]):
            return i + 1
    return None


def main() -> None:
    questions = json.loads(config.EVAL_QUESTIONS.read_text())["questions"]
    vs = get_vectorstore()
    ranks = {"raw": [], "rewritten": []}
    for q in questions:
        ranks["raw"].append(evidence_rank(vs.similarity_search(q["query"], k=10), q))
        plan = rewrite_chain.invoke({"input": q["query"], "history": "(none)"})
        docs = hybrid_retrieve({"plan": plan, "auto_ingest": False})
        ranks["rewritten"].append(evidence_rank(docs, q))
        print(f"  {q['id']}  raw={ranks['raw'][-1]}  rewritten={ranks['rewritten'][-1]}  {q['query']}")

    n = len(questions)
    print(f"\n{'mode':<10} recall@5  recall@10  mrr@10   (n={n})")
    for mode, rs in ranks.items():
        r5 = sum(r is not None and r <= 5 for r in rs) / n
        r10 = sum(r is not None for r in rs) / n
        mrr = sum(1 / r for r in rs if r) / n
        print(f"{mode:<10} {r5:>8.3f}  {r10:>9.3f}  {mrr:>6.3f}")


if __name__ == "__main__":
    main()
