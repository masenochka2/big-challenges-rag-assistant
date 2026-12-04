"""Small manual end-to-end check of the real model. Requires HF_TOKEN."""
import argparse
from datetime import date
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from conversation import build_query_context
from rag import build_vector_store, retrieve_relevant_chunks

CASES = {
    "beginner": ["Хочу участвовать, но не знаю с чего начать", "Я в 5 классе", "Мне интересны роботы"],
    "seventh": ["Я в 7 классе, какой конкурс выбрать?", "Раньше я в БВ не участвовал"],
    "session": ["Хочу на дистанционную проектную сессию БВ", "Как записаться?", "Это уже заявка на конкурс?"],
    "parent": ["Я мама, дочка в 3 классе. Можно ли нам в семейный трек?", "А когда следующая регистрация?"],
    "mentor": ["Я педагог. Где провести эксперимент с учениками?", "Какие материалы нужны наставнику?"],
    "switch": ["Какие направления БВ?", "Сроки регистрации", "А какая погода в Новосибирске?"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="session")
    parser.add_argument("--mode", choices=["hybrid", "dense", "lexical"], default="hybrid")
    parser.add_argument("--today", type=date.fromisoformat, default=date(2026, 12, 4))
    args = parser.parse_args()
    from llm import generate_rag_answer, get_secret
    if not get_secret("HF_TOKEN"):
        parser.error("Задайте HF_TOKEN в окружении или .env")
    store = build_vector_store(ROOT / "data" / "raw_docs", dense=args.mode != "lexical")
    history = []
    for question in CASES[args.case]:
        started = time.monotonic()
        context = build_query_context(question, history)
        chunks = retrieve_relevant_chunks(context.query, store, mode=args.mode,
                         scope=context.scope, today=args.today, required_ids=context.required_ids)
        answer = generate_rag_answer(question, chunks, history, context, args.today)
        print(f"\nUSER: {question}\nQUERY: {context.query}\nCARDS: "
              + ", ".join(c["id"] for c in chunks)
              + f"\nASSISTANT: {answer}\nTIME: {time.monotonic()-started:.2f}s")
        history += [{"role":"user","content":question},{"role":"assistant","content":answer}]


if __name__ == "__main__":
    main()
