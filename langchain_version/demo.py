"""
End-to-end demo: the LCEL chain (with a follow-up that needs memory), then the LangGraph agent
fetching a paper that is not in the index.

  python -m langchain_version.demo
"""
import time

from langchain_version.agent import run_agent
from langchain_version.chain import ChatSession, print_result
from langchain_version.components import list_papers, remove_paper
from langchain_version.ingest import ingest_eval_corpus

QLORA_ID = "arxiv_2305.14314"


def main() -> None:
    if not list_papers():
        print("Building the index from the eval corpus...")
        ingest_eval_corpus()
    remove_paper(QLORA_ID)  # so the agent has to fetch it again

    print("\n=== 1. LCEL RAG chain ===")
    session = ChatSession()
    for q in ["lora weight update equation", "how are those matrices initialized?"]:
        print(f"\nYou: {q}")
        t0 = time.perf_counter()
        print_result(session.ask(q), time.perf_counter() - t0)

    print("\n=== 2. LangGraph agent ===")
    task = ("Is the QLoRA paper in the index? If not, find it on arXiv and add it, "
            "then explain what 4-bit NormalFloat (NF4) is.")
    print(f"\nTask: {task}")
    t0 = time.perf_counter()
    print(f"\n{run_agent(task)}\n\n({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
