from pathlib import Path
import os

import streamlit as st

from conversation import GREETING, build_query_context
from config import EXAMPLE_QUESTIONS, WELCOME
from llm import generate_rag_answer
from rag import build_vector_store, local_today, retrieve_relevant_chunks

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "raw_docs"
TOP_K = 4

st.set_page_config(page_title="БВ Помощник", layout="centered")


@st.cache_resource(show_spinner=False)
def load_vector_store():
    return build_vector_store(DOCS_DIR)


@st.cache_resource(show_spinner=False)
def load_lexical_store():
    return build_vector_store(DOCS_DIR, dense=False)


def render_sources(results: list[dict]) -> None:
    if not results:
        return
    with st.expander("Материалы и официальные источники"):
        st.caption("Фрагменты, найденные для ответа. Номер соответствует ссылке в тексте.")
        for i, result in enumerate(results, 1):
            st.markdown(f"**[{i}] {result['title']}**")
            season = result["season"] if result["season"] != "common" else "Общая информация"
            st.caption(f"Сезон: {season} · проверено {result['checked_at']}")
            if result.get("event_status"):
                st.caption(result["event_status"])
            st.markdown(result["text"])
            st.markdown(f"[Официальный источник]({result['source_url']})")
            if result.get("related_source_url"):
                st.markdown(f"[Дополнительный материал]({result['related_source_url']})")
            if i < len(results):
                st.divider()


def process_question(question: str) -> None:
    history = st.session_state.messages.copy()
    st.session_state.messages.append({"role":"user","content":question})
    today = local_today()
    context = build_query_context(question, history)
    results = []
    fallback = False
    if GREETING.fullmatch(question.strip()):
        answer = WELCOME
    else:
        with st.spinner("Подбираю информацию..."):
            try:
                vector_store = load_vector_store()
                mode = "hybrid"
            except Exception:
                vector_store = load_lexical_store()
                mode = "lexical"
                fallback = True
            results = retrieve_relevant_chunks(
                context.query, vector_store, top_k=TOP_K, mode=mode,
                scope=context.scope, today=today, required_ids=context.required_ids,
            )
        # The threshold is optional until the new retrieval is calibrated
        # on held-out labels. It is not a probability.
        threshold = os.getenv("RAG_MIN_SCORE")
        if threshold and results and mode == "hybrid" and not any(r["routed"] for r in results) and max(r["score"] for r in results) < float(threshold):
            results = []
        with st.spinner("Готовлю ответ..."):
            answer = generate_rag_answer(question, results, history, context, today)
    st.session_state.messages.append({
        "role":"assistant","content":answer,"results":results,"fallback":fallback,
    })


if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("БВ Помощник")
st.caption("Твой маршрут в мир научно-технологических проектов · Новосибирская область")
tab_chat, tab_about = st.tabs(["Чат", "О проекте"])

with tab_chat:
    st.markdown(WELCOME)
    st.caption("Справочный помощник, не официальный источник. Точные правила и сроки проверяй по ссылкам.")
    selected_question = None
    if not st.session_state.messages:
        st.markdown("**С чего начнём?**")
        for i, question in enumerate(EXAMPLE_QUESTIONS):
            if st.button(question, key=f"example_{i}", use_container_width=True):
                selected_question = question
    elif st.button("Начать новый диалог"):
        st.session_state.messages = []
        st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                if message.get("fallback"):
                    st.caption("Семантический поиск временно недоступен, использован лексический поиск.")
                render_sources(message.get("results", []))
    typed = st.chat_input("Расскажи о себе или задай вопрос о конкурсе", max_chars=1500)
    question = typed or selected_question
    if question:
        process_question(question)
        st.rerun()

with tab_about:
    st.markdown("""
**БВ Помощник** — справочный RAG-ассистент для школьников, родителей и
наставников Новосибирской области. Помогает выбрать конкурс, начать проект,
разобраться в подготовке и найти официальные материалы.

Ассистент использует карточки базы знаний с источниками, сезонами и датами
проверки. Поиск комбинирует эмбеддинги Sentence Transformers и символьный TF-IDF,
а языковая модель формулирует ответ с учётом недавних сообщений.

Он не принимает конкурсные заявки, не оценивает их от лица жюри и не заменяет
координатора. Не вводите личные данные: сообщения используются для генерации
ответа через внешний API.
""")
