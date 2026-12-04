"""Interactive graph demo using the existing knowledge base and HF generation."""
import argparse
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from rag import build_vector_store
from dialogue_graph import build_dialogue_graph, run_turn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["hybrid", "dense", "lexical"], default="hybrid")
    parser.add_argument("--offline", action="store_true", help="No LLM, display route and source cards.")
    args = parser.parse_args()
    if args.offline:
        def reply(question, chunks, history, context, today, guidance=None):
            return "Тестовая заглушка. " + guidance
    else:
        from llm import generate_rag_answer as reply, get_secret
        if not get_secret("HF_TOKEN"):
            parser.error("Задайте HF_TOKEN в .env или окружении")
    store = build_vector_store(ROOT / "data" / "raw_docs", dense=args.mode != "lexical")
    graph = build_dialogue_graph(store, reply, mode=args.mode)
    thread_id = str(uuid.uuid4())
    print("БВ Помощник. Пишите /exit для завершения. Не вводите персональные данные.")
    while True:
        try:
            question = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question == "/exit":
            break
        if not question:
            continue
        state = run_turn(graph, thread_id, question)
        print("Помощник:", state["answer"])
        print("Маршрут:", " -> ".join(state["trace"]))
        if state["results"]:
            print("Карточки:", ", ".join(c["id"] for c in state["results"]))
        if args.offline:
            print("Профиль:", state["profile"])


if __name__ == "__main__":
    main()
