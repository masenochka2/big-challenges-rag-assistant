"""Controlled, offline comparison of dialogue routing, not language-model quality."""
from datetime import date
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from conversation import build_query_context, GREETING
from dialogue_graph import build_dialogue_graph, run_turn
from rag import build_vector_store, retrieve_relevant_chunks

TODAY = date(2026, 12, 4)
TURNS = [
    ("Хочу участвовать, но не знаю с чего начать", "В каком ты классе?"),
    ("В пятом", "Что тебе интересно?"),
    ("Мне нравятся роботы", "Давай подберём направление."),
]


def main():
    store = build_vector_store(ROOT / "data" / "raw_docs", dense=False)
    answers = dict(TURNS)
    def fixed_answer(question, chunks, history, context, today, guidance=None):
        return answers[question]
    graph = build_dialogue_graph(store, fixed_answer, mode="lexical")
    baseline_history = []
    baseline_calls = graph_calls = 0

    print("Fixed assistant replies; TF-IDF; date", TODAY)
    for question, reply in TURNS:
        baseline = build_query_context(question, baseline_history)
        baseline_chunks = retrieve_relevant_chunks(
            baseline.query, store, mode="lexical", scope=baseline.scope,
            today=TODAY, required_ids=baseline.required_ids,
        )
        baseline_calls += int(not bool(GREETING.fullmatch(question)))
        graph_state = run_turn(graph, "synthetic-beginner", question, TODAY)
        graph_calls += graph_state["llm_calls"]
        print("\nUSER:", question)
        print("V2  grade:", baseline.grade, "scope:", baseline.scope,
              "cards:", ", ".join(c["id"] for c in baseline_chunks))
        print("Graph grade:", graph_state["profile"].get("grade"),
              "scope:", graph_state["context"]["scope"], "route:", graph_state["route"],
              "cards:", ", ".join(c["id"] for c in graph_state["results"]))
        print("Graph trace:", " -> ".join(graph_state["trace"]))
        baseline_history += [{"role": "user", "content": question},
                             {"role": "assistant", "content": reply}]
    print("\nGeneration-node invocations: V2", baseline_calls, "| Graph", graph_calls)
    print("Not model invocations: responses were scripted anonymously.")


if __name__ == "__main__":
    main()
